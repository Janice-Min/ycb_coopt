"""파지 후보 생성, 자세 변환, 파지 품질(epsilon).

palm 좌표계: 손가락은 -x 방향(물체 쪽), 관절축 z, 닫힘 방향 y.
후보 하나 = (a: 접근 방향, n: 관절축 방향, q_b: 손가락 가운데 평면·축 위에 올 물체 점) — 모두 물체 좌표계.
배치: R_pb · a = -x̂, R_pb · n = ẑ, q_b가 palm 점 (-depth, 0, 0)에 오도록.
"""
import numpy as np
from scipy.spatial import ConvexHull

# palm 쪽 기준 축: [접근(-x), 관절축(z), 닫힘(y)]
_MP = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]]).T


def frame_R_pb(a, n):
    a = a / np.linalg.norm(a)
    n = n - a * np.dot(a, n)
    n /= np.linalg.norm(n)
    Mb = np.c_[a, n, np.cross(a, n)]
    return _MP @ Mb.T


def body_origin_in_palm(R_pb, q_b, depth):
    return np.array([-depth, 0.0, 0.0]) - R_pb @ q_b


def _min_rect_2d(uv):
    """2D 최소 면적 사각형 (볼록 껍질 변 방향 시도). 반환 (면적, 각도)."""
    try:
        h = ConvexHull(uv)
        P = uv[h.vertices]
    except Exception:
        P = uv
    best = (np.inf, 0.0)
    E = np.roll(P, -1, axis=0) - P
    for e in E:
        n = np.linalg.norm(e)
        if n < 1e-12:
            continue
        c, s_ = e / n
        R = np.array([[c, s_], [-s_, c]])
        Q = P @ R.T
        area = np.ptp(Q[:, 0]) * np.ptp(Q[:, 1])
        if area < best[0]:
            best = (area, np.arctan2(s_, c))
    return best


def obb(points, n_axes=40):
    """근사 최소 부피 OBB. 시도 축 = PCA 축 + 볼록 껍질 큰 면 법선.
    반환 (중심, 축 3×3 (열, 긴 축부터), 길이 3)."""
    c0 = points.mean(axis=0)
    _, V = np.linalg.eigh(np.cov((points - c0).T))
    trial = [V[:, k] for k in range(3)]
    try:
        h = ConvexHull(points)
        tri = points[h.simplices]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        nrm = h.equations[:, :3]
        seen = []
        for k in np.argsort(area)[::-1]:
            if all(abs(nrm[k] @ q) < 0.999 for q in seen):
                seen.append(nrm[k])
                if len(seen) >= n_axes:
                    break
        trial += seen
    except Exception:
        pass
    best = None
    for z in trial:
        z = z / np.linalg.norm(z)
        x = np.cross(z, [1.0, 0, 0])
        if np.linalg.norm(x) < 1e-6:
            x = np.cross(z, [0, 1.0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        uv = np.c_[points @ x, points @ y]
        area, ang = _min_rect_2d(uv)
        vol = area * np.ptp(points @ z)
        if best is None or vol < best[0] - 1e-12:
            c, s_ = np.cos(ang), np.sin(ang)
            x2, y2 = c * x + s_ * y, -s_ * x + c * y
            best = (vol, np.c_[x2, y2, z])
    V = best[1]
    proj = points @ V
    lo, hi = proj.min(axis=0), proj.max(axis=0)
    ext = hi - lo
    order = np.argsort(ext)[::-1]
    V, lo, hi, ext = V[:, order], lo[order], hi[order], ext[order]
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1
        lo[2], hi[2] = -hi[2], -lo[2]
    center = V @ ((lo + hi) / 2)
    return center, V, ext


def _slab_center(points, c, a, n, s, slab_half):
    ey = np.cross(a, n)
    rel = points - c
    sel = np.abs(rel @ n - s) <= slab_half
    if sel.sum() < 10:
        return None
    py = rel[sel] @ ey
    return c + s * n + 0.5 * (py.min() + py.max()) * ey


def make_train_candidates(surface, ccfg):
    c, V, ext = obb(surface)
    slab = ccfg["slab_half_mm"] / 1000
    cands = []
    for ia in range(3):
        for sa in (+1, -1):
            a = sa * V[:, ia]
            for inn in range(3):
                if inn == ia:
                    continue
                n = V[:, inn]
                ss = [0.0]
                if ext[inn] > ccfg["long_object_mm"] / 1000:
                    ss += [ccfg["s_frac"] * ext[inn], -ccfg["s_frac"] * ext[inn]]
                for s in ss:
                    q = _slab_center(surface, c, a, n, s, slab)
                    if q is None:
                        continue
                    cands.append(dict(a=a.copy(), n=n.copy(), q_b=q,
                                      label=f"a{'+-'[sa < 0]}{ia}_n{inn}_s{s*1000:+.0f}"))
    return cands, dict(center=c, axes=V, ext=ext)


def _rot(axis, ang):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def make_test_candidates(surface, train, ccfg, rng):
    c, V, ext = obb(surface)
    slab = ccfg["slab_half_mm"] / 1000
    dmm, ddeg = ccfg["perturb_mm"] / 1000, np.radians(ccfg["perturb_deg"])
    out = []
    for t in train:
        for k in range(ccfg["n_test_perturb"]):
            a, n = t["a"], t["n"]
            ey = np.cross(a, n)
            R = _rot(n, rng.uniform(-ddeg, ddeg)) @ _rot(ey, rng.uniform(-ddeg, ddeg))
            a2, n2 = R @ a, R @ n
            q = t["q_b"] + rng.uniform(-dmm, dmm) * np.cross(a2, n2) + rng.uniform(-dmm, dmm) * n2
            out.append(dict(a=a2, n=n2, q_b=q, label=f"{t['label']}_p{k}"))
    for k in range(ccfg["n_test_random"]):
        for _ in range(20):
            a = rng.normal(size=3)
            a /= np.linalg.norm(a)
            n = np.cross(a, rng.normal(size=3))
            n /= np.linalg.norm(n)
            q = _slab_center(surface, c, a, n, 0.0, slab)
            if q is not None:
                out.append(dict(a=a, n=n, q_b=q, label=f"rand{k}"))
                break
    return out


def epsilon_quality(contacts, com, mu, rho, n_edges=8):
    """Ferrari–Canny epsilon (L1). contacts: [(점, 물체를 미는 방향 단위벡터)] (palm 좌표).

    원점이 wrench 볼록 껍질 밖이면(force closure 아님) 0.
    """
    if len(contacts) < 2:
        return 0.0
    W = []
    for p, nrm in contacts:
        nrm = nrm / np.linalg.norm(nrm)
        t1 = np.cross(nrm, [1.0, 0, 0])
        if np.linalg.norm(t1) < 1e-6:
            t1 = np.cross(nrm, [0, 1.0, 0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(nrm, t1)
        r = (np.asarray(p) - com) / rho
        for k in range(n_edges):
            th = 2 * np.pi * k / n_edges
            f = nrm + mu * (np.cos(th) * t1 + np.sin(th) * t2)
            W.append(np.r_[f, np.cross(r, f)])
    W = np.array(W)
    try:
        h = ConvexHull(W, qhull_options="QJ")
    except Exception:
        return 0.0
    off = h.equations[:, -1]
    if np.any(off >= -1e-9):
        return 0.0
    return float(np.min(-off))
