"""3손가락 그리퍼 — YCB 여러 물체로 설계 하나를 채점 (v2 평가 방식을 3손가락에 맞춤).

물체 하나 (자연 놓임 자세 p마다, natural.pkl):
  1) 후보: 파지 기준점 x 접근 방향 x 손목 회전. 방향은 책상 기준이고, 방위·손목은 그 자세에서 물체의 수평 장축 h1 기준.
       위(top)       손목 0/90/180/270° (손목 0 = 엄지가 h1 쪽)
       45° 비스듬히   방위 4개(±h1, ±h2) x 손목 0(엄지 위)/180(엄지 아래)
       옆(side)      방위 4개 x 손목 90 (엄지·한 쌍이 수평으로 마주봄) — 낮은 물체는 책상 검사로 빠짐
     파지 기준점 = 그 위치 단면(장축 방향 ±slab_half) 점들의 경계 상자 가운데. h1 방향 길이가 long_object_mm보다
     긴 물체는 ±s_frac x 길이 위치도 (offset_kinds의 접근만).
     검증·시험: 학습 후보를 ±perturb_deg 회전, ±perturb_mm 이동한 것 n_perturb개씩 (+ 다른 섭동 seed, 더 많은 시행).
  2) 깊이 탐색 (열린 손이 물체·책상을 처음 뚫기 직전). 못 들어가면 그 후보 0점.
  3) screen: true면 들어갈 수 있는 후보마다 섭동 없는 시뮬레이션 1회(외란 없음)로 순위
     (v2의 기구학 예측 순위 자리 — 3손가락은 기구학 예측기가 없어 시뮬레이션 1회로 대신)
  4) 순위 상위 n_grasps개만 섭동 시행 R회 (외란 포함) → 파지 점수 s_g
     (screen: false면 모든 후보를 R회 — 물체 하나짜리 사과 실험과 같은 방식)
  5) 자세 점수 = (상위 k개 s_g 평균 + w_cov x 후보 중 섭동 없이 잡힌 비율) / (1 + w_cov)
     물체 점수 s_o = Σ_p π_p 자세 점수
J = mean_o s_o (또는 balance: category면 범주별 평균의 평균) - w_size x (손가락 길이 합 / 초기 - 1)
보고: C_any / C_half / C_full = 자세마다 가장 좋은 파지의 유지 성공률(π 가중)이 > 0 / >= 0.5 / = 1인 물체 수
"""
import csv
import hashlib
import os
import time
import traceback
import zlib

import numpy as np
import yaml

from .apple import ObjectData
from .eval3 import _align, _rot, _rotvec, _unit, prepare, size_ratio
from .sim3 import HandScene

Z = np.array([0.0, 0.0, 1.0])
PATH_KEYS = ("template", "objects_pkl", "natural_pkl", "objects_csv", "categories_csv", "runs_dir")


# ------------------------------------------------------------------ 설정·물체
def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(path))
    for k in PATH_KEYS:
        if cfg.get(k) and not os.path.isabs(cfg[k]):
            cfg[k] = os.path.normpath(os.path.join(base, cfg[k]))
    cfg["_path"] = os.path.abspath(path)
    return cfg


def config_hash(cfg, names):
    keep = {k: v for k, v in cfg.items() if not k.startswith("_") and k not in ("runs_dir", "budget", "select")}
    keep["_names"] = list(names)
    return hashlib.sha1(yaml.safe_dump(keep, sort_keys=True).encode()).hexdigest()[:10]


def object_names(cfg, override=None):
    sel = override if override else cfg.get("objects", "all")
    if sel in (None, "all", ["all"]):
        with open(cfg["objects_csv"], encoding="utf-8-sig", newline="") as f:
            names = [r["name"].strip() for r in csv.DictReader(f) if r.get("name", "").strip()]
    else:
        names = list(sel)
    excl = set(cfg.get("exclude") or [])
    return [n for n in names if n not in excl]


def load_categories(cfg):
    p = cfg.get("categories_csv")
    if not p or not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        return {r["object"].strip(): r["category"].strip() for r in csv.DictReader(f)}


def load_objects(cfg, names):
    return {n: ObjectData(n, cfg["objects_pkl"], cfg.get("natural_pkl")) for n in names}


# ------------------------------------------------------------------ 후보
def pose_frame(obj, down):
    """자세 하나: (물체 -> 책상 회전, 책상 좌표 표면 점, 수평 장축 h1, h1 방향 길이)."""
    R_wo = _align(down, -Z)
    S = obj.surface @ R_wo.T
    xy = S[:, :2] - S[:, :2].mean(axis=0)
    w, V = np.linalg.eigh(np.cov(xy.T) + 1e-12 * np.eye(2))
    h = V[:, int(np.argmax(w))]
    if h[0] < -1e-9 or (abs(h[0]) <= 1e-9 and h[1] < 0):   # 부호를 정해 결정적으로
        h = -h
    h1 = np.array([h[0], h[1], 0.0])
    return R_wo, S, h1, float(np.ptp(S @ h1))


def slab_center(S, h1, s, half):
    """장축 위치 s 근처(±half) 단면 점들의 경계 상자 가운데 (책상 좌표). 점이 모자라면 전체."""
    c = 0.5 * (S.min(axis=0) + S.max(axis=0))
    t = (S - c) @ h1
    sel = S[np.abs(t - s) <= half]
    if len(sel) < 8:
        sel = S
    q = 0.5 * (sel.min(axis=0) + sel.max(axis=0))
    return q + (s - (q - c) @ h1) * h1


def approach_frame(kind, hdir, elev_deg, wrist_deg, h1):
    """책상 좌표 손 축 [x y z]: z = 손이 물체로 가는 방향, x = 엄지 쪽."""
    if kind == "top":
        a, x_ref = -Z, h1
    elif kind == "oblique":
        el = np.radians(elev_deg)
        a = np.cos(el) * hdir - np.sin(el) * Z
        x_ref = _unit(Z - (Z @ a) * a)
    elif kind == "side":
        a, x_ref = hdir, Z
    else:
        raise ValueError(kind)
    x = _rot(a, np.radians(wrist_deg)) @ x_ref
    return np.c_[x, np.cross(a, x), a]


def make_candidates(obj, cc, center_x, cand_set="train"):
    """물체 하나의 후보 목록. 후보 = dict(pose, label, R(물체 -> 손), down, q_b, xy, off)."""
    out = []
    pert = cc.get(cand_set) if cand_set != "train" else None
    for pi, pose in enumerate(obj.poses):
        down = _unit(pose["d"])
        R_wo, S, h1, L = pose_frame(obj, down)
        h2 = np.cross(Z, h1)
        s_list = [0.0]
        if L * 1000 > float(cc["long_object_mm"]):
            s_list += [cc["s_frac"] * L, -cc["s_frac"] * L]
        for s in s_list:
            q_b = R_wo.T @ slab_center(S, h1, s, cc["slab_half_mm"] / 1000)
            for ap in cc["approaches"]:
                kind = ap["kind"]
                if s != 0.0 and kind not in cc.get("offset_kinds", ["top"]):
                    continue
                for az in ([0.0] if kind == "top" else ap.get("azimuth_deg", [0.0])):
                    hdir = np.cos(np.radians(az)) * h1 + np.sin(np.radians(az)) * h2
                    for w in ap.get("wrist_deg", [0.0]):
                        R_wh = approach_frame(kind, hdir, ap.get("elev_deg", 45.0), w, h1)
                        lab = (f"P{pi}_s{s * 1000:+.0f}_{kind}" + ("" if kind == "top" else f"{az:.0f}") + f"_w{w:.0f}")
                        base = dict(pose=pi, label=lab, R=R_wh.T @ R_wo, down=down, q_b=q_b,
                                    xy=np.array([center_x, 0.0]), off=0.0)
                        if pert is None:
                            out.append(base)
                            continue
                        for k in range(int(pert["n_perturb"])):
                            rng = np.random.default_rng(zlib.crc32(f"{pert['seed']}|{obj.name}|{lab}|{k}".encode()))
                            dR = _rotvec(np.radians(rng.uniform(-1, 1, 3) * pert["perturb_deg"]))
                            dxy = rng.uniform(-1, 1, 2) * pert["perturb_mm"] / 1000
                            out.append(dict(base, label=f"{lab}_p{k}", R=(R_wh @ dR).T @ R_wo, xy=base["xy"] + dxy))
    return out


# ------------------------------------------------------------------ 평가 모드
def eval_mode(cfg, cand_set):
    sc, tc = cfg["score"], cfg["trials"]
    train = cand_set == "train"
    return dict(set=cand_set, R=int(tc["R"][cand_set]), seed=int(tc["seed"][cand_set]),
                early_stop=bool(tc.get("early_stop", True)), screen=bool(cfg.get("screen", True)),
                k=int(sc["k"]), n_grasps=int(sc["k"] + sc["extra_grasps"]) if train else int(sc["eval_grasps"]),
                w_robust=float(sc["w_robust"]), w_shape=float(sc.get("w_shape", 0.0)), w_cov=float(sc["w_cov"]),
                disturb=bool(cfg["disturb"]["enabled"]))


def trial_delta(tc, seed, name, label, i):
    """공통 난수: (seed, 물체, 후보 이름, 시행 번호) -> 섭동. 모든 설계가 같은 섭동을 받음."""
    rng = np.random.default_rng(zlib.crc32(f"{seed}|{name}|{label}|{i}".encode()))
    pos = rng.uniform(-1, 1, 3) * tc["pos_mm"] / 1000
    ang = np.radians(rng.uniform(-1, 1, 3) * tc["rot_deg"])
    return pos, ang, float(rng.uniform(*tc["mu"])), float(rng.uniform(*tc["mass_kg"]))


def place_nominal(sc, cand, t0):
    p = np.array([cand["xy"][0], cand["xy"][1], t0 + cand["off"]]) - cand["R"] @ cand["q_b"]
    return p, sc.table_for(cand["R"], p, cand["down"])


def run_trials(sc, cand, t0, name, cfg, mode, keep=False):
    """후보 하나를 섭동 시행 R회 -> dict(s, succ, n_tr, n_sim, trials?)."""
    tc = cfg["trials"]
    w, ws = mode["w_robust"], mode["w_shape"]
    scores, succ, trials, n_sim, reasons = [], [], [], 0, []
    t_nom = t0 + cand["off"]
    for i in range(mode["R"]):
        pos, ang, mu, mass = trial_delta(tc, mode["seed"], name, cand["label"], i)
        R1 = _rotvec(ang) @ cand["R"]
        xy1 = cand["xy"] + pos[:2]
        t1, _ = sc.depth_search(R1, cand["q_b"], xy1, cand["down"])
        if t1 is None:
            r = dict(success=0, robust=0.0, reason="no_entry")
            q = 0.0
        else:
            t = max(t1, t_nom + pos[2])
            p = np.array([xy1[0], xy1[1], t]) - R1 @ cand["q_b"]
            r = sc.simulate(R1, p, sc.table_for(R1, p, cand["down"]), mu, mass, disturb=mode["disturb"])
            n_sim += 1
            q = (1 - w) + w * r["robust"] if r["success"] else ws * r.get("shape", 0.0)
        scores.append(q)
        succ.append(bool(r["success"]))
        if not r["success"]:
            reasons.append(r.get("reason") or "fail")
        if keep:
            trials.append(dict(i=i, q=round(q, 4), mu=round(mu, 3), mass=round(mass, 3),
                               **{k: v for k, v in r.items() if k in ("success", "robust", "reason", "touched")}))
        if mode["early_stop"] and i == 1 and not any(succ):
            break
    out = dict(label=cand["label"], s=round(float(np.mean(scores)), 5), succ=int(sum(succ)), n_tr=len(scores),
               hold=round(sum(succ) / mode["R"], 4), n_sim=n_sim, reasons=reasons)
    if keep:
        out["trials"] = trials
    return out


def topk_mean(vals, k):
    v = sorted(vals, reverse=True)
    return float(np.mean((v + [0.0] * k)[:k])) if k > 0 else 0.0


def grade_object(sc, name, obj, cands, cfg, mode, keep=False):
    """물체 하나 -> dict(s_o, hold, poses, n_sim, ...)."""
    on = cfg["object"]
    mu0, mass0 = float(on["friction"][0]), float(on["mass"])
    ws = mode["w_shape"]
    poses, s_o, hold_o, n_sim, n_feas, reasons, blocked = [], 0.0, 0.0, 0, 0, {}, {}
    for pi, pose in enumerate(obj.poses):
        pc = [c for c in cands if c["pose"] == pi]
        rows = []
        for c in pc:
            t0, why = sc.depth_search(c["R"], c["q_b"], c["xy"], c["down"])
            if t0 is None:
                blocked[why] = blocked.get(why, 0) + 1
                continue
            row = dict(c=c, t0=t0, screen=0.0, nominal=0)
            if mode["screen"]:
                p, tb = place_nominal(sc, c, t0)
                r = sc.simulate(c["R"], p, tb, mu0, mass0, disturb=False)
                n_sim += 1
                row["nominal"] = int(r["success"])
                row["screen"] = (1.0 - 0.01 * min(r.get("hold_disp_mm", 10.0), 10.0) / 10.0 if r["success"]
                                 else ws * r.get("shape", 0.0))
            rows.append(row)
        n_feas += len(rows)
        if mode["screen"]:
            rows.sort(key=lambda r: -r["screen"])
            todo = rows[: mode["n_grasps"]]
        else:
            todo = rows
        graded = []
        for row in todo:
            g = run_trials(sc, row["c"], row["t0"], name, cfg, mode, keep)
            n_sim += g["n_sim"]
            for x in g.pop("reasons"):
                reasons[x] = reasons.get(x, 0) + 1
            g["nominal"] = row["nominal"]
            graded.append(g)
        topk = topk_mean([g["s"] for g in graded], mode["k"])
        if mode["screen"]:
            cov = sum(r["nominal"] for r in rows) / max(1, len(pc))
        else:
            cov = sum(g["s"] for g in graded) / max(1, len(pc))
        val = (topk + mode["w_cov"] * cov) / (1 + mode["w_cov"])
        best = max(graded, key=lambda g: (g["s"], g["hold"])) if graded else None
        hold_p = best["hold"] if best else 0.0
        s_o += pose["pi"] * val
        hold_o += pose["pi"] * hold_p
        poses.append(dict(pose=pi, pi=round(float(pose["pi"]), 4), s=round(val, 5), topk=round(topk, 5),
                          cov=round(cov, 4), hold=round(hold_p, 4), n_cand=len(pc), n_feasible=len(rows),
                          grasps=sorted(graded, key=lambda g: -g["s"])))
    main = max(reasons, key=reasons.get) if reasons else ""
    return dict(object=name, s_o=round(s_o, 5), hold=round(hold_o, 4), n_sim=n_sim, n_cand=len(cands),
                n_feasible=n_feas, main_reason=main if n_feas else "no_feasible", reasons=reasons,
                blocked=blocked, poses=poses)


# ------------------------------------------------------------------ 작업자
_W = {}


def init_worker(cfg_path, cand_set="train", names=None):
    _W.clear()
    from .design import HandTemplate
    cfg = load_config(cfg_path)
    names = names or object_names(cfg)
    tmpl = HandTemplate(cfg["template"])
    objs = load_objects(cfg, names)
    _W.update(cfg=cfg, names=names, objs=objs, mode=eval_mode(cfg, cand_set), scenes={},
              cands={n: make_candidates(o, cfg["candidates"], tmpl.center_x, cand_set) for n, o in objs.items()})


def _scene(xkey, xml, name):
    sc = _W["scenes"]
    key = (xkey, name)
    if key not in sc:
        while len(sc) >= 4:
            sc.pop(next(iter(sc)))
        sc[key] = HandScene(xml, _W["objs"][name], _W["cfg"])
    return sc[key]


def work(task):
    """task = (설계 번호, XML 해시, 손 XML, 물체 이름, keep) -> (설계 번호, 물체 결과)."""
    i, xkey, xml, name, keep = task
    t0 = time.time()
    try:
        sc = _scene(xkey, xml, name)
        r = grade_object(sc, name, _W["objs"][name], _W["cands"][name], _W["cfg"], _W["mode"], keep)
        r.update(t=round(time.time() - t0, 2), error="")
    except Exception as e:   # 물체 하나 오류가 전체를 멈추지 않게 (그 물체 0점, error에 기록)
        r = dict(object=name, s_o=0.0, hold=0.0, n_sim=0, n_cand=len(_W["cands"].get(name, [])), n_feasible=0,
                 main_reason="error", poses=[], t=round(time.time() - t0, 2),
                 error=f"{e!r}\n{traceback.format_exc(limit=4)}")
    return i, r


# ------------------------------------------------------------------ 묶음 평가
def summarize(rows, names, cats, cfg, design, tmpl):
    by = {r["object"]: r for r in rows}
    s = np.array([by[n]["s_o"] if n in by else 0.0 for n in names])
    h = np.array([by[n]["hold"] if n in by else 0.0 for n in names])
    table = {}
    for n, v in zip(names, s):
        table.setdefault(cats.get(n, "-"), []).append(float(v))
    cat = {c: dict(mean=round(float(np.mean(v)), 4), n=len(v)) for c, v in sorted(table.items())}
    J_obj = float(s.mean()) if len(s) else 0.0
    J_cat = float(np.mean([v["mean"] for v in cat.values()])) if cat else 0.0
    size = size_ratio(design, tmpl)
    J = (J_cat if cfg["score"].get("balance", "object") == "category" else J_obj)
    J -= float(cfg["score"].get("w_size", 0.0)) * (size - 1.0)
    return dict(J=round(J, 5), J_obj=round(J_obj, 5), J_cat=round(J_cat, 5), size=round(size, 4),
                C_any=int(np.sum(h > 0)), C_half=int(np.sum(h >= 0.5)), C_full=int(np.sum(h >= 0.999)),
                n_obj=len(names), category=cat, n_sim=int(sum(r["n_sim"] for r in rows)),
                n_error=int(sum(1 for r in rows if r.get("error"))),
                cpu_s=round(float(sum(r.get("t", 0.0) for r in rows)), 1))


def evaluate_designs(designs, pool, tmpl, names, cats, cfg, n_cands, keep=False):
    """설계 목록 -> [dict(J, ..., valid, reason, rows)]. 물체 x 설계를 작업 하나로, 후보 많은 물체부터."""
    out = [None] * len(designs)
    tasks = []
    for i, d in enumerate(designs):
        xml, viol = prepare(d, tmpl, cfg)
        if xml is None:
            mag = sum(v for _, v in viol) * 1000
            out[i] = dict(J=round(cfg["invalid_J"] - 0.01 * mag, 5), J_obj=0.0, J_cat=0.0, size=size_ratio(d, tmpl),
                          C_any=0, C_half=0, C_full=0, n_obj=len(names), category={}, n_sim=0, n_error=0, cpu_s=0.0,
                          valid=False, reason=";".join(n for n, _ in viol), rows=[])
            continue
        xkey = hashlib.sha1(xml.encode()).hexdigest()
        tasks += [(i, xkey, xml, n, keep) for n in names]
    tasks.sort(key=lambda t: -n_cands.get(t[3], 0))
    rows = {i: [] for i in range(len(designs))}
    it = pool.imap_unordered(work, tasks, chunksize=1) if pool is not None else map(work, tasks)
    for i, r in it:
        rows[i].append(r)
    for i, d in enumerate(designs):
        if out[i] is None:
            rs = sorted(rows[i], key=lambda r: r["object"])
            out[i] = dict(summarize(rs, names, cats, cfg, d, tmpl), valid=True, reason="", rows=rs)
    return out
