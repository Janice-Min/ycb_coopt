"""설계 하나를 사과(또는 다른 YCB 물체 하나)로 채점.

후보 = (자연 놓임 자세 p, 접근 방향, 손목 회전, 깊이 오프셋, xy 오프셋).
  파지 하나 = 섭동 시행 R회. 시행 점수 q = 성공 x ((1 - w_robust) + w_robust x 외란 견딤 비율)
  섭동은 (seed, 후보 이름, 시행 번호)로 정해짐 → 모든 설계가 같은 섭동을 받음 (공통 난수, J 결정적)
  s_g = 시행 점수 평균 (조기 종료로 건너뛴 시행은 0)
자세 점수 = 상위 k개 s_g 평균 (+ w_cov x 모든 후보 평균) / (1 + w_cov)
J = Σ_p π_p · 자세 점수 - w_size · (손가락 길이 합 / 초기 설계 - 1)
"""
import hashlib
import os
import zlib

import numpy as np
import yaml

from .apple import ObjectData
from .design import FINGERS, NAMES, HandTemplate
from .sim3 import HandScene


# ------------------------------------------------------------------ 설정
def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(path))
    for k in ("template", "objects_pkl", "natural_pkl", "runs_dir"):
        if cfg.get(k) and not os.path.isabs(cfg[k]):
            cfg[k] = os.path.normpath(os.path.join(base, cfg[k]))
    cfg["_path"] = os.path.abspath(path)
    return cfg


def config_hash(cfg):
    keep = {k: v for k, v in cfg.items() if not k.startswith("_") and k not in ("runs_dir", "budget")}
    return hashlib.sha1(yaml.safe_dump(keep, sort_keys=True).encode()).hexdigest()[:10]


# ------------------------------------------------------------------ 후보
def _unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def _rot(axis, ang):
    a = _unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def _align(a, b):
    """a를 b로 보내는 최소 회전."""
    a, b = _unit(a), _unit(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        perp = _unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]))
        return _rot(perp, np.pi)
    return _rot(v, np.arctan2(np.linalg.norm(v), c))


def hand_frame(kind, az_deg=0.0, elev_deg=45.0, wrist_deg=0.0):
    """책상 좌표(Z 위)에서 손 좌표축 [x y z]. z = 손이 물체로 가는 방향(손가락 방향), x = 엄지 쪽."""
    Z = np.array([0.0, 0, 1])
    az, el = np.radians(az_deg), np.radians(elev_deg)
    if kind == "top":
        a, x_ref = -Z, np.array([1.0, 0, 0])
    elif kind == "oblique":
        a = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), -np.sin(el)])
        x_ref = _unit(Z - (Z @ a) * a)
    elif kind == "side":
        a = np.array([np.cos(az), np.sin(az), 0.0])
        x_ref = Z.copy()
    else:
        raise ValueError(kind)
    x = _rot(a, np.radians(wrist_deg)) @ x_ref
    return np.c_[x, np.cross(a, x), a]


def make_candidates(obj, cc, center_x):
    out = []
    for pi, pose in enumerate(obj.poses):
        down = _unit(pose["d"])
        R_wo = _align(down, [0.0, 0, -1])            # 물체 -> 책상 좌표 (아래 방향이 -Z)
        for ap in cc["approaches"]:
            kind = ap["kind"]
            azs = ap.get("azimuth_deg", [0.0]) if kind != "top" else [0.0]
            for az in azs:
                for w in ap.get("wrist_deg", [0.0]):
                    R_wh = hand_frame(kind, az, ap.get("elev_deg", 45.0), w)
                    R_hb = R_wh.T @ R_wo
                    for off in cc.get("depth_offsets_mm", [0]):
                        for dx, dy in cc.get("xy_offsets_mm", [[0, 0]]):
                            lab = f"P{pi}_{kind}" + (f"_az{az:.0f}" if kind != "top" else "") + f"_w{w:.0f}"
                            if len(cc.get("depth_offsets_mm", [0])) > 1:
                                lab += f"_d{off:+.0f}"
                            if len(cc.get("xy_offsets_mm", [[0, 0]])) > 1:
                                lab += f"_x{dx:+.0f}y{dy:+.0f}"
                            out.append(dict(pose=pi, label=lab, R=R_hb, down=down, q_b=obj.center.copy(),
                                            xy=np.array([center_x + dx / 1000, dy / 1000]), off=off / 1000))
    return out


# ------------------------------------------------------------------ 시행
def trial_delta(tc, seed, label, i):
    rng = np.random.default_rng(zlib.crc32(f"{seed}|{label}|{i}".encode()))
    pos = rng.uniform(-1, 1, 3) * tc["pos_mm"] / 1000
    ang = np.radians(rng.uniform(-1, 1, 3) * tc["rot_deg"])
    return pos, ang, float(rng.uniform(*tc["mu"])), float(rng.uniform(*tc["mass_kg"]))


def _rotvec(v):
    th = float(np.linalg.norm(v))
    return np.eye(3) if th < 1e-12 else _rot(v / th, th)


def eval_candidate(scene, cand, cfg, cand_set="train", keep_trials=False):
    """후보 하나 -> dict(s, trials...)."""
    tc, scc = cfg["trials"], cfg["score"]
    R_n = int(tc["R"][cand_set])
    seed = int(tc["seed"][cand_set])
    t0, why = scene.depth_search(cand["R"], cand["q_b"], cand["xy"], cand["down"])
    if t0 is None:
        return dict(label=cand["label"], pose=cand["pose"], s=0.0, feasible=False, reason=why, n_sim=0)
    t_nom = t0 + cand["off"]
    scores, succ, trials, n_sim = [], [], [], 0
    w = float(scc["w_robust"])
    ws = float(scc.get("w_shape", 0.0))
    for i in range(R_n):
        pos, ang, mu, mass = trial_delta(tc, seed, cand["label"], i)
        R1 = _rotvec(ang) @ cand["R"]
        xy1 = cand["xy"] + pos[:2]
        t1, _ = scene.depth_search(R1, cand["q_b"], xy1, cand["down"])
        if t1 is None:
            q, r = 0.0, dict(success=0, robust=0.0, reason="no_entry")
        else:
            t = max(t1, t_nom + pos[2])
            p = np.array([xy1[0], xy1[1], t]) - R1 @ cand["q_b"]
            tb = scene.table_for(R1, p, cand["down"])
            r = scene.simulate(R1, p, tb, mu, mass, disturb=bool(cfg["disturb"]["enabled"]))
            n_sim += 1
            q = (1 - w) + w * r["robust"] if r["success"] else ws * r.get("shape", 0.0)
        scores.append(q)
        succ.append(bool(r["success"]))
        if keep_trials:
            trials.append(dict(i=i, q=round(q, 4), mu=round(mu, 3), mass=round(mass, 3), **r))
        if tc.get("early_stop", True) and i == 1 and not any(succ):
            break     # 처음 2회 모두 실패: 나머지 생략 (s = 실행한 시행의 부분 점수 평균)
    s = float(np.mean(scores))
    out = dict(label=cand["label"], pose=cand["pose"], s=round(s, 5), feasible=True, depth_mm=round(t_nom * 1000, 1),
               blocked_by=why, n_sim=n_sim, succ=int(sum(succ)), n_tr=len(scores))
    if keep_trials:
        out["trials"] = trials
    return out


def aggregate(rows, obj, cfg, design, tmpl):
    sc = cfg["score"]
    k, wc = int(sc["k"]), float(sc["w_cov"])
    per_pose, J = [], 0.0
    for pi, pose in enumerate(obj.poses):
        s = sorted([r["s"] for r in rows if r["pose"] == pi], reverse=True)
        topk = float(np.mean((s + [0.0] * k)[:k])) if s else 0.0
        cov = float(np.mean(s)) if s else 0.0
        val = (topk + wc * cov) / (1 + wc)
        per_pose.append(dict(pose=pi, pi=round(pose["pi"], 4), topk=round(topk, 4), cov=round(cov, 4)))
        J += pose["pi"] * val
    size = size_ratio(design, tmpl)
    J_grasp = J
    J -= float(sc.get("w_size", 0.0)) * (size - 1.0)
    return dict(J=round(J, 5), J_grasp=round(J_grasp, 5), size=round(size, 4), per_pose=per_pose,
                n_sim=int(sum(r.get("n_sim", 0) for r in rows)),
                n_feasible=int(sum(r["feasible"] for r in rows)), n_cand=len(rows))


def size_ratio(design, tmpl):
    tot = lambda d: 2 * (d["pair_L1_mm"] + d["pair_L2_mm"]) + d["thumb_L1_mm"] + d["thumb_L2_mm"]
    return tot(design) / tot(tmpl.x0)


# ------------------------------------------------------------------ 작업자 (multiprocessing)
_W = {}


def init_worker(cfg_path, cand_set="train", overrides=None):
    _W.clear()
    cfg = load_config(cfg_path)
    if overrides:
        for k, v in overrides.items():
            cfg[k].update(v) if isinstance(v, dict) else cfg.__setitem__(k, v)
    tmpl = HandTemplate(cfg["template"])
    obj = ObjectData(cfg["object_name"], cfg["objects_pkl"], cfg.get("natural_pkl"))
    _W.update(cfg=cfg, tmpl=tmpl, obj=obj, cand_set=cand_set,
              cands=make_candidates(obj, cfg["candidates"], tmpl.center_x), scenes={})


def _scene(key, xml):
    sc = _W["scenes"]
    if key not in sc:
        if len(sc) >= 2:
            sc.pop(next(iter(sc)))
        sc[key] = HandScene(xml, _W["obj"], _W["cfg"])
    return sc[key]


def work(task):
    """task = (설계 번호, XML 해시, 손 XML, 후보 번호, keep_trials) -> (설계 번호, 후보 결과)."""
    key, xkey, xml, ci, keep = task
    try:
        return key, eval_candidate(_scene(xkey, xml), _W["cands"][ci], _W["cfg"], _W["cand_set"], keep)
    except Exception as e:   # 시뮬레이션 오류(불안정 등)는 그 후보 0점
        c = _W["cands"][ci]
        return key, dict(label=c["label"], pose=c["pose"], s=0.0, feasible=False, reason=f"error: {e!r}"[:200], n_sim=0)


def prepare(design, tmpl, cfg):
    """설계 -> (손 XML 또는 None, 위반 목록)."""
    viol = tmpl.check(design)
    if viol:
        return None, viol
    try:
        xml = tmpl.build(design)
    except Exception as e:
        return None, [(f"build_error: {e!r}"[:120], 0.01)]
    pen = tmpl.self_collision(xml)
    if pen > 0:
        return None, [("open_pose_finger_overlap", pen)]
    return xml, []


def evaluate_designs(designs, pool, tmpl, obj, cands, cfg, keep_trials=False):
    """설계 목록을 함께 채점 (모든 후보를 작업자에 고르게 나눔). 반환 [dict(J, rows, ...)]."""
    out = [None] * len(designs)
    tasks = []
    for i, d in enumerate(designs):
        xml, viol = prepare(d, tmpl, cfg)
        if xml is None:
            mag = sum(v for _, v in viol) * 1000
            out[i] = dict(J=round(cfg["invalid_J"] - 0.01 * mag, 5), J_grasp=0.0, valid=False,
                          reason=";".join(n for n, _ in viol), rows=[], per_pose=[], size=size_ratio(d, tmpl),
                          n_sim=0, n_feasible=0, n_cand=len(cands))
            continue
        xkey = hashlib.sha1(xml.encode()).hexdigest()
        tasks += [(i, xkey, xml, ci, keep_trials) for ci in range(len(cands))]
    rows = {i: [] for i in range(len(designs))}
    it = pool.imap_unordered(work, tasks, chunksize=1) if pool is not None else map(work, tasks)
    for key, r in it:
        rows[key].append(r)
    for i, d in enumerate(designs):
        if out[i] is None:
            rs = sorted(rows[i], key=lambda r: r["label"])
            out[i] = dict(aggregate(rs, obj, cfg, d, tmpl), valid=True, reason="", rows=rs)
    return out
