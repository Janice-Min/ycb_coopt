"""자연 놓임 자세 기준 파지 후보 (학습·검증·시험)와 물체 범주.

후보 하나 = dict(a: 접근 방향, n: 관절축, q_b: 손가락 가운데에 올 물체 점, label, pose: 자세 번호) — 물체 좌표계.
자세 p의 '아래' 방향 d(책상 쪽), 위쪽 up = -d. 방향은 모두 책상 기준 (물체가 어떻게 놓였든 위는 위).
  h1 = OBB 축 중 수평 성분이 가장 큰 축을 수평면에 투영, h2 = up × h1.  방위 4개 = ±h1, ±h2
  위 (top):        a = d.                                       손목 2개: n = h1, h2
  비스듬히 (obl):  a = 수평 방위에서 45° 아래로 (4방위).          손목 2개: n = 수평 ⊥ a ('nh'), n = a와 수직인 위아래 평면 방향 ('nv')
  옆 (side):       a = 수평 방위 (4방위).                        손목 2개: n = up ('nv', 손가락이 수평으로 닫힘), n = a × up ('nh')
  approach: all      = 위 + 비스듬히 + 옆 (자세당 18방향) — RB5가 갈 수 있는 방향을 고르게
            top_side = 위 + 옆 (자세당 10방향)
            obb      = v1식: 물체 OBB 6방향 × 관절축 (물체에 고정된 방향이라 구르는 물체는 책상 기준으로 비스듬해짐)
  palm이 책상 아래쪽을 향하거나 열린 손이 책상을 뚫는 후보는 평가 때 책상 검사로 빠진다.
  관절축 방향으로 긴 물체(long_object_mm 초과)는 s = ±s_frac × 길이 위치도 후보 (v1과 같음).
검증·시험: 학습 후보를 ±perturb_mm, ±perturb_deg 섭동한 것 n_perturb개 + 자세마다 무작위 n_random개
  (top_side: 위·옆 범위 안에서, all·obb: 모든 방향에서 — 책상 검사는 평가 때).
"""
import numpy as np
from scipy.spatial import ConvexHull

from coopt import geometry as geo


def _unit(v):
    return v / np.linalg.norm(v)


def _horizontal_axes(V, up):
    proj = [V[:, i] - up * (V[:, i] @ up) for i in range(3)]
    h1 = _unit(max(proj, key=np.linalg.norm))
    return h1, np.cross(up, h1)


def _s_list(surface, n, cc):
    ext = float(np.ptp(surface @ n))
    ss = [0.0]
    if ext > cc["long_object_mm"] / 1000:
        ss += [cc["s_frac"] * ext, -cc["s_frac"] * ext]
    return ss


def train_candidates(surface, poses, cc):
    c, V, _ = geo.obb(surface)
    slab = cc["slab_half_mm"] / 1000
    out = []
    mode = cc.get("approach", "all")
    if mode == "obb":
        base, _ = geo.make_train_candidates(surface, cc)
        for pi in range(len(poses)):
            out += [dict(b, pose=pi, label=f"P{pi}_{b['label']}") for b in base]
        return out
    for pi, pose in enumerate(poses):
        dn = _unit(np.asarray(pose["d"], float))
        up = -dn
        h1, h2 = _horizontal_axes(V, up)
        specs = [("top", dn, f"n{j}", n) for j, n in enumerate((h1, h2))]
        for ai, a in enumerate((h1, -h1, h2, -h2)):
            specs += [(f"side{ai}", a, "nv", up), (f"side{ai}", a, "nh", _unit(np.cross(a, up)))]
            if mode == "all":
                ao = _unit(a + dn)                      # 수평에서 45° 아래로
                nh = _unit(np.cross(ao, up))
                specs += [(f"obl{ai}", ao, "nh", nh), (f"obl{ai}", ao, "nv", _unit(np.cross(nh, ao)))]
        for kind, a, nn, n in specs:
            for s in _s_list(surface, n, cc):
                q = geo._slab_center(surface, c, a, n, s, slab)
                if q is not None:
                    out.append(dict(a=a.copy(), n=n.copy(), q_b=q, pose=pi,
                                    label=f"P{pi}_{kind}_{nn}_s{s*1000:+.0f}"))
    return out


def _random_in_cone(rng, dn, up, cc):
    """접근 범위 안 무작위 (a, n)."""
    if cc.get("approach", "all") in ("all", "obb"):  # 모든 방향 (책상 검사로 거름)
        a = _unit(rng.normal(size=3))
        n = np.cross(a, rng.normal(size=3))
        return a, _unit(n), "rand"
    if rng.random() < 0.5:     # 위: d에서 top_cone_deg 안 (입체각 균일)
        tilt = np.arccos(rng.uniform(np.cos(np.radians(cc["top_cone_deg"])), 1.0))
        az = rng.uniform(0, 2 * np.pi)
        h1, h2 = _horizontal_axes(np.eye(3), up)
        a = np.cos(tilt) * dn + np.sin(tilt) * (np.cos(az) * h1 + np.sin(az) * h2)
        kind = "rtop"
    else:                      # 옆: 수평에서 ±side_band_deg
        az = rng.uniform(0, 2 * np.pi)
        el = np.radians(rng.uniform(-cc["side_band_deg"], cc["side_band_deg"]))
        h1, h2 = _horizontal_axes(np.eye(3), up)
        a = np.cos(el) * (np.cos(az) * h1 + np.sin(az) * h2) + np.sin(el) * dn
        kind = "rside"
    a = _unit(a)
    n = np.cross(a, rng.normal(size=3))
    return a, _unit(n), kind


def eval_candidates(surface, poses, train, sc, cc, rng):
    """검증·시험 후보. sc = cc['val'] 또는 cc['test']."""
    c, _, _ = geo.obb(surface)
    slab = cc["slab_half_mm"] / 1000
    dmm, ddeg = sc["perturb_mm"] / 1000, np.radians(sc["perturb_deg"])
    out = []
    for t in train:
        for k in range(int(sc["n_perturb"])):
            a, n = t["a"], t["n"]
            ey = np.cross(a, n)
            R = geo._rot(n, rng.uniform(-ddeg, ddeg)) @ geo._rot(ey, rng.uniform(-ddeg, ddeg))
            a2, n2 = R @ a, R @ n
            q = t["q_b"] + rng.uniform(-dmm, dmm) * np.cross(a2, n2) + rng.uniform(-dmm, dmm) * n2
            out.append(dict(a=a2, n=n2, q_b=q, pose=t["pose"], label=f"{t['label']}_p{k}"))
    for pi, pose in enumerate(poses):
        dn = _unit(np.asarray(pose["d"], float))
        for k in range(int(sc["n_random"])):
            for _ in range(30):
                a, n, kind = _random_in_cone(rng, dn, -dn, cc)
                q = geo._slab_center(surface, c, a, n, 0.0, slab)
                if q is not None:
                    out.append(dict(a=a, n=n, q_b=q, pose=pi, label=f"P{pi}_{kind}{k}"))
                    break
    return out


def categorize(name, obj, cat):
    """형상 규칙 → 범주 (위에서부터 처음 맞는 규칙). 반환 (범주, 근거 문자열)."""
    a, b, c = np.sort(np.asarray(obj["obb_ext"], float))[::-1] * 1000
    try:
        fill = ConvexHull(obj["hull_pts"]).volume * 1e9 / max(a * b * c, 1e-9)
    except Exception:
        fill = float("nan")
    why = f"a {a:.0f} b {b:.0f} c {c:.0f} mm, fill {fill:.2f}"
    if a < cat["small_a_mm"]:
        return "small", why
    if (c < cat["flat_c_mm"] and c < cat["flat_c_over_b"] * b) or c < cat.get("flat_ratio_only", 0) * b:
        return "flat", why
    if a > cat["long_a_over_b"] * b:
        return "long_tool", why
    if fill >= cat["box_fill"]:
        return "box", why
    if a < cat["sphere_a_over_c"] * c and fill <= cat.get("sphere_fill_max", 1.0):
        return "sphere", why
    eq = cat["cyl_equal"]
    lo, hi = cat["cyl_fill"]
    if (abs(a - b) <= eq * a or abs(b - c) <= eq * b) and lo <= fill <= hi:
        return "cylinder", why
    return "irregular", why
