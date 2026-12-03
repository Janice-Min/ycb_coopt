"""설계 하나를 물체 전체로 평가 (병렬).

물체마다:
  1) 후보(자세) × 깊이마다: 깊이 탐색 → 책상 검사 → 기구학 닫힘으로 접촉점·파지 형태·epsilon 예측
  2) 예측 순위(env > tip > fail, 같으면 epsilon 큰 순) 상위부터 동역학 시뮬레이션
     (닫기 → 그 자세로 책상에서 들 때의 중력 방향 하나로 유지 시험), env 성공이 나오면 중단, 최대 k_max개
  s_o = 시뮬레이션으로 확인된 최고 점수 (env 1, tip w_tip, 실패 0)
  f_o = 예측 점수 평균 (자세 관용도, 동점 정렬용)
J = mean(s_o) + lambda_f * mean(f_o)
"""
import os
import time
import traceback

import numpy as np

from . import geometry as geo
from .config import design_to_K, pad_params
from .gripper import GripperTemplate
from .objects import load_pickle, object_snippet
from .pads import build_pad_geoms
from .sim import Scene

_W = {}   # 작업 프로세스 전역 상태


def init_worker(cfg, layout, cand_set):
    _W.clear()
    _W["cfg"] = cfg
    _W["tmpl"] = GripperTemplate(cfg["templates"][layout], layout)
    objs = load_pickle(os.path.join(cfg["cache_dir"], "objects.pkl"))
    cands = load_pickle(os.path.join(cfg["cache_dir"], "candidates.pkl"))[cand_set]
    _W["objs"] = objs
    _W["cands"] = cands
    _W["snip"] = {n: object_snippet(o, cfg["object"]["mass"], cfg["object"]["friction"])
                  for n, o in objs.items()}
    _W["k_max"] = cfg["plan"]["k_max_test" if cand_set == "test" else "k_max_train"]


def gripper_xml(design, cfg, keep_object=False, tmpl=None):
    """설계(기구학 + 있으면 패드) → 그리퍼 XML (keep_object=False면 물체 자리는 비워 둠)."""
    t = tmpl or _W["tmpl"]
    K = design_to_K(design)
    pp = pad_params(design, cfg)
    pg = build_pad_geoms(pp[0], pp[1], K, t.r_link, t.q2_max, cfg["pad"]) if pp else None
    return t.build_xml(K, cfg["sim"], keep_object=keep_object, pad_geoms=pg)


def eval_object(task):
    """task = (design_id, design dict, 물체 이름, 상세 기록 여부)"""
    did, design, name, detail = task
    cfg = _W["cfg"]
    t0 = time.time()
    try:
        K = design_to_K(design)
        xml = _W["tmpl"].insert_object(gripper_xml(design, cfg), *_W["snip"][name])
        sc = Scene(xml, _W["objs"][name], cfg, K["L_p"] + K["L_d"])
        path = sc.free_path()
        rows = []
        w_tip = cfg["score"]["w_tip"]
        for ci, c in enumerate(_W["cands"][name]):
            R_pb = geo.frame_R_pb(c["a"], c["n"])
            r0 = sc.depth_search(R_pb, c["q_b"])
            for off in depth_offsets(cfg["sim"], r0, sc.x_tip):
                row = dict(cand=ci, label=c["label"], depth_off_mm=off)
                rows.append(row)
                if r0 is None:
                    row.update(pred="no_entry", pred_q=0.0)
                    continue
                dep = r0 + off / 1000
                row["depth_mm"] = round(dep * 1000, 1)
                p_pb = geo.body_origin_in_palm(R_pb, c["q_b"], dep)
                tables = sc.table_check(R_pb, p_pb)
                if not tables:
                    row.update(pred="table", pred_q=0.0)
                    continue
                pr = sc.predict(R_pb, p_pb, path)
                row.update(pred=pr["kind"], eps=round(pr["eps"], 5),
                           pred_q={"env": 1.0, "tip": w_tip, "fail": 0.0}[pr["kind"]],
                           pred_touched="".join(pr["touched"]), n_tables=len(tables),
                           _R=R_pb, _p=p_pb, _tables=tables)
                if detail:
                    row.update(pred_contacts=pr["contacts"], pred_q_joint=pr["q"], pred_end=pr["ends"])
        f_o = float(np.mean([r["pred_q"] for r in rows])) if rows else 0.0
        order = sorted([r for r in rows if "_R" in r], key=lambda r: (-r["pred_q"], -r.get("eps", 0)))
        best, best_row, n_sim = 0.0, None, 0
        for r in order[:_W["k_max"]]:
            # 안정적으로 들 수 있는 방향 찾기: 선호 순으로 책상 방향(=중력 방향)을 바꿔 가며
            for tb in r["_tables"]:
                res = sc.simulate(r["_R"], r["_p"], tb)
                n_sim += 1
                if "sim" not in r or res["q"] > r["sim"]["q"]:
                    r["sim"] = res
                if res["q"] > 0 or res["kind"] == "fail":   # 형태가 실패면 방향을 바꿔도 비슷 → 다음 후보로
                    break
            if r["sim"]["q"] > best or best_row is None:
                best, best_row = r["sim"]["q"], r
            if best >= 1.0:
                break
        for r in rows:
            for k in ("_R", "_p", "_tables"):
                r.pop(k, None)
        reasons = {}
        for r in rows:
            k = r["sim"]["reason"] if "sim" in r and r["sim"]["reason"] else (
                r["pred"] if r["pred"] in ("no_entry", "table") else None)
            if k:
                reasons[k] = reasons.get(k, 0) + 1
        out = dict(design_id=did, object=name, s_o=best, f_o=round(f_o, 4), n_sim=n_sim,
                   n_rows=len(rows), n_pred_env=sum(r["pred"] == "env" for r in rows),
                   n_feasible=len(order),
                   best_label=best_row["label"] if best_row else "",
                   best_depth_mm=best_row.get("depth_mm") if best_row else None,
                   best_kind=best_row["sim"]["kind"] if best_row else "",
                   best_reason=best_row["sim"]["reason"] if best_row else "no_feasible",
                   best_roll_deg=best_row["sim"]["roll_close_deg"] if best_row else None,
                   overshoot_deg=max([r["sim"]["overshoot_deg"] for r in rows if "sim" in r], default=0.0),
                   reasons=reasons, t=round(time.time() - t0, 2), error="")
        if detail:
            out["rows"] = rows
        return out
    except Exception as e:  # 한 물체 오류가 전체를 멈추지 않게
        return dict(design_id=did, object=name, s_o=0.0, f_o=0.0, n_sim=0, n_rows=0,
                    n_pred_env=0, n_feasible=0, best_label="", best_depth_mm=None, best_kind="",
                    best_reason="error", best_roll_deg=None, overshoot_deg=0.0, reasons={},
                    t=round(time.time() - t0, 2), error=f"{e}\n{traceback.format_exc(limit=3)}")


def depth_offsets(sim_cfg, r0, x_tip):
    """r0(가장 깊은 파지)에서 손끝 쪽으로 몇 단계 (mm)."""
    v = sim_cfg["depth_offsets_mm"]
    if v != "auto":
        return list(v)
    if r0 is None:
        return [0.0]
    step = sim_cfg["depth_auto_step_mm"]
    span = max(0.0, (x_tip - r0) * 1000)
    offs = list(np.arange(0.0, span + 1e-6, step))[: int(sim_cfg["depth_max_n"])]
    return offs or [0.0]


def summarize(per_obj, cfg, n_objects):
    s = np.array([r["s_o"] for r in per_obj])
    f = np.array([r["f_o"] for r in per_obj])
    J = float(s.sum() / n_objects + cfg["score"]["lambda_f"] * f.sum() / n_objects)
    return dict(J=J, C_env=int(np.sum(s >= 1.0)), C_any=int(np.sum(s > 0)),
                coverage=float(s.sum() / n_objects), f_mean=float(f.sum() / n_objects),
                n_sim=int(sum(r["n_sim"] for r in per_obj)),
                n_error=int(sum(1 for r in per_obj if r["error"])),
                cpu_s=round(float(sum(r["t"] for r in per_obj)), 1))


def evaluate_designs(pool, designs, names, cfg, detail=False):
    """designs: [(design_id, design dict)] → {design_id: (summary, [per-object rows])}"""
    tasks = [(did, des, n, detail) for did, des in designs for n in names]
    # 오래 걸리는 물체부터 넣으면 끝부분 대기가 줄어듦 → 후보 많은 물체 먼저
    tasks.sort(key=lambda t: -len(_W.get("cands", {}).get(t[2], [])) if _W else 0)
    results = {did: [] for did, _ in designs}
    for r in (pool.imap_unordered(eval_object, tasks, chunksize=1) if pool else map(eval_object, tasks)):
        results[r["design_id"]].append(r)
    out = {}
    for did, rows in results.items():
        rows.sort(key=lambda r: r["object"])
        out[did] = (summarize(rows, cfg, len(names)), rows)
    return out
