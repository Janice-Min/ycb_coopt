"""v2 평가: 설계 하나를 물체 78종으로 채점 (병렬 작업자에서 실행).

물체 하나 (자연 놓임 자세 p마다):
  1) 후보 × 깊이: 깊이 탐색 → 그 자세의 책상 검사 → 기구학 닫힘 예측 (v1과 같음)
  2) 예측 순위(env > tip > fail, 같으면 epsilon) 상위 n_grasps개 파지를 시뮬레이션
     파지 하나 = 섭동 시행 R회. 시행 점수 q: env 유지 1, tip 유지 w_tip, 실패 0. r_g = 평균 q
     - 섭동: 그리퍼-물체 상대 위치 ±pos_mm, 회전 ±rot_deg, 물체 마찰 mu, 질량 mass_kg
     - 공통 난수: 섭동값은 (seed, 물체, 자세, 후보 이름, 깊이 단계, 시행 번호)로 정해짐
       → 모든 설계·방법이 같은 섭동을 받음, J가 결정적
     - 섭동 뒤 깊이를 다시 찾아 손가락이 처음부터 물체를 뚫지 않게 함 (계획 깊이보다 얕으면 그 깊이)
     - 섭동 때문에 열린 손이 책상을 뚫으면 그 시행은 실패 (reason table_hit)
     - 조기 종료: 처음 2회가 모두 실패면 나머지 생략 (r_g = 0)
     - 학습: r_g = 1인 파지가 k개 나오면 그 자세는 그만
  3) s_op = r_g 상위 k개 평균 (모자라면 0), s_o = Σ π_p s_op
J = mean(s_o) + lambda_f · mean(f_o)   (f_o = 예측 점수 평균, 동점 정렬용)
검증·시험(store_trials)에서는 시행 결과 문자열(E/T/F)을 저장 → w_tip, k, R을 바꿔 다시 계산(rescore).
"""
import os
import time
import traceback
import zlib

import mujoco
import numpy as np

from coopt import geometry as geo
from coopt.config import design_to_K
from coopt.evaluate import depth_offsets
from coopt.gripper import GripperTemplate
from coopt.objects import load_pickle, object_snippet
from coopt.sim import Scene
from .config2 import pad_params2
from .pads2 import build_pad_geoms2

_W = {}   # 작업 프로세스 전역 상태
Q_OF = {"E": 1.0, "F": 0.0}


def q_of(k, w_tip):
    return w_tip if k == "T" else Q_OF[k]


def eval_mode(cfg, cand_set, overrides=None):
    sc, tc = cfg["score"], cfg["trials"]
    train = cand_set == "train"
    m = dict(set=cand_set, R=int(tc["R"][cand_set]), early_stop=bool(tc["early_stop"]), k=int(sc["k"]),
             n_grasps=int(sc["k"] + sc["extra_grasps"]) if train else int(sc["eval_grasps"]),
             stop_when_k_perfect=train, pos_mm=float(tc["pos_mm"]), rot_deg=float(tc["rot_deg"]),
             mu=list(tc["mu"]), mass_kg=list(tc["mass_kg"]), seed=int(tc["seed"][cand_set]),
             store_trials=not train, w_tip=float(sc["w_tip"]))
    if overrides:
        m.update(overrides)
    return m


def load_cache(cfg, cand_set):
    objs = load_pickle(os.path.join(cfg["v1_cache_dir"], "objects.pkl"))
    nat = load_pickle(os.path.join(cfg["cache_dir"], "natural.pkl"))
    cands = load_pickle(os.path.join(cfg["cache_dir"], "candidates_v2.pkl"))[cand_set]
    return objs, {n: v["poses"] for n, v in nat.items()}, cands


def init_worker2(cfg, layout, cand_set, overrides=None):
    _W.clear()
    _W.update(cfg=cfg, layout=layout)
    _W["tmpl"] = GripperTemplate(cfg["templates"][layout], layout)
    _W["objs"], _W["poses"], _W["cands"] = load_cache(cfg, cand_set)
    _W["snip"] = {n: object_snippet(o, cfg["object"]["mass"], cfg["object"]["friction"])
                  for n, o in _W["objs"].items()}
    _W["mode"] = eval_mode(cfg, cand_set, overrides)


def gripper_xml2(design, cfg, layout, keep_object=False, tmpl=None):
    t = tmpl or _W["tmpl"]
    K = design_to_K(design)
    pp = pad_params2(design, cfg, layout)
    pg = build_pad_geoms2(cfg["pad"]["generator"], pp, K, t.r_link, t.q2_max, cfg["pad"]) if pp else None
    return t.build_xml(K, cfg["sim"], keep_object=keep_object, pad_geoms=pg)


def make_scene(design, name, cfg=None, layout=None, extra_xml=None):
    """(설계, 물체) 장면. extra_xml: 문자열 → 문자열 함수 (보기용 카메라 추가 등)."""
    cfg = cfg or _W["cfg"]
    layout = layout or _W["layout"]
    K = design_to_K(design)
    xml = _W["tmpl"].insert_object(gripper_xml2(design, cfg, layout), *_W["snip"][name])
    if extra_xml:
        xml = extra_xml(xml)
    return Scene(xml, _W["objs"][name], cfg, K["L_p"] + K["L_d"])


# ---------------------------------------------------------------- 책상·섭동
def table_for_pose(sc, R_pb, p_pb, pose):
    """물체가 자세 pose로 책상에 놓여 있을 때의 책상 (u, h) — 열린 손이 책상을 뚫으면 None."""
    U = -(R_pb @ np.asarray(pose["d"], float))
    h = -float(pose["sigma"]) + float(U @ p_pb)
    if U[0] < -0.1:
        return None
    if sc._grip_min_support(U[None, :])[0] < h + sc.cfg["sim"]["table_clearance_mm"] / 1000:
        return None
    return U, h


def trial_delta(mode, name, pose_i, label, off, i):
    key = f"{mode['seed']}|{name}|{pose_i}|{label}|{off:.1f}|{i}"
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    pos = rng.uniform(-1, 1, 3) * mode["pos_mm"] / 1000
    ang = np.radians(rng.uniform(-1, 1, 3) * mode["rot_deg"])
    return pos, ang, float(rng.uniform(*mode["mu"])), float(rng.uniform(*mode["mass_kg"]))


def _rotvec(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    return geo._rot(v / th, th)


def perturbed_placement(sc, cand, row, pose, delta):
    """섭동 시행의 (R, p, table) 또는 (None, 이유)."""
    pos, ang, _, _ = delta
    R1 = _rotvec(ang) @ row["_R"]
    q1 = cand["q_b"] + R1.T @ np.array([0.0, pos[1], pos[2]])
    r0 = sc.depth_search(R1, q1)
    if r0 is None:
        return None, "no_entry"
    dep = max(row["_dep"] + pos[0], r0)
    p1 = geo.body_origin_in_palm(R1, q1, dep)
    tb = table_for_pose(sc, R1, p1, pose)
    if tb is None:
        return None, "table_hit"
    return (R1, p1, tb), ""


class physics:
    """시행 동안만 물체 마찰·질량을 바꾸고 되돌림."""

    def __init__(self, sc, mu, mass):
        self.sc, self.mu, self.mass = sc, mu, mass

    def __enter__(self):
        m, b, g = self.sc.m, self.sc.obj_body, self.sc.obj_geoms
        self.save = (float(m.body_mass[b]), m.body_inertia[b].copy(), m.geom_friction[g, 0].copy())
        s = self.mass / self.save[0]
        m.body_mass[b] = self.mass
        m.body_inertia[b] = self.save[1] * s
        m.geom_friction[g, 0] = self.mu
        mujoco.mj_setConst(m, self.sc.d)    # 질량에 따라 바뀌는 상수(body_invweight0 등) 다시 계산
        return self

    def __exit__(self, *a):
        m, b, g = self.sc.m, self.sc.obj_body, self.sc.obj_geoms
        m.body_mass[b], m.body_inertia[b], m.geom_friction[g, 0] = self.save
        mujoco.mj_setConst(m, self.sc.d)


def run_trial(sc, cand, row, pose, delta, viewer=None):
    place, why = perturbed_placement(sc, cand, row, pose, delta)
    if place is None:
        return dict(k="F", reason=why, sim=False)
    R1, p1, tb = place
    with physics(sc, delta[2], delta[3]):
        res = sc.simulate(R1, p1, tb, viewer=viewer)
    k = "E" if res["q"] >= 1.0 else ("T" if res["q"] > 0 else "F")
    return dict(k=k, reason=res["reason"], sim=True, kind=res["kind"], touched=res["touched"],
                disp=res.get("hold_disp_mm"), rot=res.get("hold_rot_deg"))


# ---------------------------------------------------------------- 물체 하나
def plan_rows(sc, name, path):
    """후보 × 깊이 → 예측 행 (가능한 것은 _R, _p, _dep, _tb 포함)."""
    cfg, mode = _W["cfg"], _W["mode"]
    poses, cands = _W["poses"][name], _W["cands"][name]
    rows = []
    for ci, c in enumerate(cands):
        pose = poses[c["pose"]]
        R = geo.frame_R_pb(c["a"], c["n"])
        r0 = sc.depth_search(R, c["q_b"])
        for off in depth_offsets(cfg["sim"], r0, sc.x_tip):
            row = dict(cand=ci, pose=int(c["pose"]), label=c["label"], off=float(off))
            rows.append(row)
            if r0 is None:
                row.update(pred="no_entry", pred_q=0.0)
                continue
            dep = r0 + off / 1000
            p = geo.body_origin_in_palm(R, c["q_b"], dep)
            tb = table_for_pose(sc, R, p, pose)
            if tb is None:
                row.update(pred="table", pred_q=0.0)
                continue
            pr = sc.predict(R, p, path)
            row.update(pred=pr["kind"], eps=round(pr["eps"], 5),
                       pred_q={"env": 1.0, "tip": mode["w_tip"], "fail": 0.0}[pr["kind"]],
                       _R=R, _p=p, _dep=dep, _tb=tb)
    return rows


def ranked(rows, pose_i):
    return sorted([r for r in rows if "_R" in r and r["pose"] == pose_i],
                  key=lambda r: (-r["pred_q"], -r.get("eps", 0.0)))


def topk_mean(rs, k):
    top = sorted(rs, reverse=True)[:k]
    return float(sum(top) / k) if k > 0 else 0.0


def grade_object(sc, name, rows, keep_rows=False):
    """예측 행 → 자세마다 파지 채점. 반환 (s_o, 자세 목록, 시뮬레이션 수, 실패 이유 집계).
    keep_rows=True면 파지마다 '_row'(배치 정보)를 남김 (재생용)."""
    mode = _W["mode"]
    poses, cands = _W["poses"][name], _W["cands"][name]
    R, k, w = mode["R"], mode["k"], mode["w_tip"]
    out_poses, n_sim, reasons, s_o = [], 0, {}, 0.0
    for pi, pose in enumerate(poses):
        order = ranked(rows, pi)
        graded = []
        for r in order[: mode["n_grasps"]]:
            ks, rs_ = "", []
            for i in range(R):
                t = run_trial(sc, cands[r["cand"]], r, pose, trial_delta(mode, name, pi, r["label"], r["off"], i))
                n_sim += int(t["sim"])
                ks += t["k"]
                if t["k"] == "F":
                    rs_.append(t["reason"] or "fail")
                if mode["early_stop"] and i == 1 and ks == "FF":
                    break
            for x in rs_:
                reasons[x] = reasons.get(x, 0) + 1
            g = dict(label=r["label"], off=r["off"], pred=r["pred"], ks=ks, r=sum(q_of(c, w) for c in ks) / R)
            if keep_rows:
                g["_row"] = r
            graded.append(g)
            if mode["stop_when_k_perfect"] and sum(x["r"] >= 1.0 for x in graded) >= k:
                break
        s_op = topk_mean([g["r"] for g in graded], k)
        s_o += pose["pi"] * s_op
        out_poses.append(dict(pi=round(float(pose["pi"]), 5), s=round(s_op, 5), n_feasible=len(order),
                              grasps=graded))
    return s_o, out_poses, n_sim, reasons


def eval_object2(task):
    """task = (design_id, design dict, 물체 이름)."""
    did, design, name = task[:3]
    mode = _W["mode"]
    t0 = time.time()
    try:
        sc = make_scene(design, name)
        rows = plan_rows(sc, name, sc.free_path())
        s_o, out_poses, n_sim, reasons = grade_object(sc, name, rows)
        f_o = float(np.mean([r["pred_q"] for r in rows])) if rows else 0.0
        allg = [(g["r"], p["pi"], g) for p in out_poses for g in p["grasps"]]
        best = max(allg, key=lambda x: (x[0], x[1]))[2] if allg else None
        n_feas = sum(p["n_feasible"] for p in out_poses)
        main_reason = "no_feasible" if n_feas == 0 else (max(reasons, key=reasons.get) if reasons else "")
        out = dict(design_id=did, object=name, s_o=round(s_o, 5), f_o=round(f_o, 4), n_sim=n_sim,
                   n_rows=len(rows), n_feasible=n_feas,
                   s_pose="|".join(f"{p['s']:.3f}" for p in out_poses),
                   best_label=best["label"] if best else "", best_r=round(best["r"], 3) if best else 0.0,
                   best_ks=best["ks"] if best else "", main_reason=main_reason, reasons=reasons,
                   t=round(time.time() - t0, 2), error="")
        if mode["store_trials"]:
            out["poses"] = [dict(pi=p["pi"], grasps=[dict(label=g["label"], off=g["off"], ks=g["ks"])
                                                     for g in p["grasps"]]) for p in out_poses]
        return out
    except Exception as e:  # 한 물체 오류가 전체를 멈추지 않게
        return dict(design_id=did, object=name, s_o=0.0, f_o=0.0, n_sim=0, n_rows=0, n_feasible=0,
                    s_pose="", best_label="", best_r=0.0, best_ks="", main_reason="error", reasons={},
                    t=round(time.time() - t0, 2), error=f"{e}\n{traceback.format_exc(limit=3)}")


# ---------------------------------------------------------------- 묶음 평가
def summarize2(per_obj, cfg, n_objects):
    s = np.array([r["s_o"] for r in per_obj])
    f = np.array([r["f_o"] for r in per_obj])
    return dict(J=float(s.sum() / n_objects + cfg["score"]["lambda_f"] * f.sum() / n_objects),
                coverage=float(s.sum() / n_objects), C_any=int(np.sum(s > 0)), C_half=int(np.sum(s >= 0.5)),
                C_full=int(np.sum(s >= 0.999)), f_mean=float(f.sum() / n_objects),
                n_sim=int(sum(r["n_sim"] for r in per_obj)),
                n_error=int(sum(1 for r in per_obj if r["error"])),
                cpu_s=round(float(sum(r["t"] for r in per_obj)), 1))


def evaluate_designs2(pool, designs, names, cfg):
    """designs: [(design_id, design dict)] → {design_id: (요약, [물체별 결과])}"""
    tasks = [(did, des, n) for did, des in designs for n in names]
    if _W:
        tasks.sort(key=lambda t: -len(_W["cands"].get(t[2], [])))
    else:   # 작업자 풀만 있고 이 프로세스엔 캐시가 없을 때: 순서 그대로
        pass
    results = {did: [] for did, _ in designs}
    it = pool.imap_unordered(eval_object2, tasks, chunksize=1) if pool else map(eval_object2, tasks)
    for r in it:
        results[r["design_id"]].append(r)
    out = {}
    for did, rows in results.items():
        rows.sort(key=lambda r: r["object"])
        out[did] = (summarize2(rows, cfg, len(names)), rows)
    return out


# ---------------------------------------------------------------- 다시 계산 (저장된 시행 기록)
def rescore_object(rec, k, w_tip, R, R_use=None, n_consider=None, early_stop=False):
    """rec['poses'] = [{pi, grasps: [{ks}...]}] (예측 순위 순). R = 저장할 때의 시행 수.
    R_use: 앞의 R_use회만 쓴 것처럼, n_consider: 앞의 몇 파지만, early_stop: 처음 2회 FF면 0."""
    s = 0.0
    for p in rec.get("poses", []):
        rs = []
        for g in p["grasps"][:n_consider]:
            ks = g["ks"]
            Rn = R
            if R_use:
                ks, Rn = ks[:R_use], R_use
            if early_stop and ks[:2] == "FF":
                ks = "FF"
            rs.append(sum(q_of(c, w_tip) for c in ks) / Rn)
        s += p["pi"] * topk_mean(rs, k)
    return s


def rescore_J(recs, cfg, n_objects, **kw):
    s = sum(rescore_object(r, **kw) for r in recs)
    f = sum(r["f_o"] for r in recs)
    return (s + cfg["score"]["lambda_f"] * f) / n_objects
