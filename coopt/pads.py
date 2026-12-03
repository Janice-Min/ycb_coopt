"""링크 안쪽 패드: 높이맵 → 관절 규칙으로 깎기 → 볼록 타일 (MuJoCo mesh).

좌표 (링크 body 좌표계, 단위 m)
  - 링크 축은 -x 방향 (proximal: 관절 1 → 관절 2, distal: 관절 2 → 손끝)
  - 안쪽(물체 쪽): upper 손가락 -y, lower 손가락 +y
  - s: 링크를 따라 잰 거리, t: 링크 축에서 안쪽으로 잰 거리 (capsule 표면 t = r), z: 폭 방향
높이맵 H(u, v) [mm]: capsule 표면 위 높이. u ∈ [0,1] = palm 쪽 끝 → 손끝 쪽 끝, v ∈ [-1,1] = 폭.

관절 2 규칙 (같은 손가락 proximal·distal 패드가 굽혀도 겹치지 않게):
    관절 2에서 거리 s2인 곳의 패드 재료는 t ≤ (s2 - c / cos(φ/2)) / tan(φ/2)
    (φ = 관절 2 최대 굽힘). 최대로 굽혔을 때 두 링크 사이 이등분면을 넘지 않으므로
    패드끼리, 패드와 옆 링크 capsule이 관절 범위 전체에서 c 이상 떨어진다.
관절 1 쪽: proximal 패드는 관절 1에서 r + joint1_clear부터 시작.
"""
import importlib.util

import numpy as np

from .objects import hull_mesh

_SHAPE_E = {}


def _quad(u, h0, h1, h2):
    """(0,h0), (0.5,h1), (1,h2)를 지나는 2차 곡선."""
    return h0 * 2 * (u - 0.5) * (u - 1) - h1 * 4 * u * (u - 1) + h2 * 2 * u * (u - 0.5)


def heightmap(gen, params, U, V, pad_cfg):
    """생성기별 높이맵 [mm]."""
    if gen == "simple":
        return _quad(U, params["h0"], params["h1"], params["h2"]) + params["groove"] * V ** 2
    if gen == "shape_e":
        path = pad_cfg["shape_e_module"]
        if path not in _SHAPE_E:
            spec = importlib.util.spec_from_file_location("shape_e_pad", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _SHAPE_E[path] = mod
        return np.asarray(_SHAPE_E[path].heightmap(params, U, V, pad_cfg), float)
    raise ValueError(f"알 수 없는 패드 생성기: {gen}")


def pad_span(link, L, r, phi, pc):
    """패드가 놓일 수 있는 s 범위와, s에서 허용되는 최대 높이 함수 (m)."""
    c = pc["chamfer_c_mm"] / 1000
    tan, cosh = np.tan(phi / 2), np.cos(phi / 2)
    s_base = r * tan + c / cosh          # 관절 2에서 이 거리부터 표면(t = r)에 재료를 둘 수 있음
    if link == "prox":
        a, b = r + pc["joint1_clear_mm"] / 1000, L - s_base

        def hmax(s):
            return ((L - s) - c / cosh) / tan - r
    else:
        a, b = s_base, L - pc["tip_clear_mm"] / 1000

        def hmax(s):
            return (s - c / cosh) / tan - r
    return a, b, hmax


def pad_tiles(gen, params, link, L, r, phi, side_sign, pc):
    """패드 하나 → [(꼭짓점 (n,3) body 좌표, 면 (m,3))]. side_sign: upper +1 (안쪽 -y), lower -1."""
    a, b, hmax = pad_span(link, L, r, phi, pc)
    if b - a < 0.002:
        return []
    nu, nv = int(pc["n_u"]), int(pc["n_v"])
    W = pc["width_mm"] / 1000
    min_h = pc["min_h_mm"] / 1000
    embed = pc["embed_mm"] / 1000
    tiles = []
    for i in range(nu):
        for j in range(nv):
            u = np.linspace(i / nu, (i + 1) / nu, 3)
            v = np.linspace(-1 + 2 * j / nv, -1 + 2 * (j + 1) / nv, 3)
            Uu, Vv = np.meshgrid(u, v, indexing="ij")
            s = a + Uu * (b - a)
            H = heightmap(gen, params, Uu, Vv, pc) / 1000
            H = np.minimum(H, hmax(s))
            H[H < min_h] = 0.0
            if H.max() < min_h:
                continue
            top = np.c_[-s.ravel(), -side_sign * (r + H.ravel()), (Vv * W / 2).ravel()]
            sc = a + np.array([u[0], u[0], u[-1], u[-1]]) * (b - a)
            zc = np.array([v[0], v[-1], v[0], v[-1]]) * W / 2
            base = np.c_[-sc, np.full(4, -side_sign * (r - embed)), zc]
            pts = np.vstack([top, base])
            try:
                Vh, F, vol = hull_mesh(pts)
            except Exception:
                continue
            if vol > 1e-10:
                tiles.append((Vh, F))
    return tiles


def build_pad_geoms(gen, params, K, r, phi, pc):
    """설계 → [(link body 이름, geom 이름, 꼭짓점, 면)]. 두 손가락은 같은 패드를 거울 대칭으로."""
    out = []
    for finger, sgn in (("upper", 1.0), ("lower", -1.0)):
        for link, key, L, body in (("prox", "p", K["L_p"], f"{finger}_link1"),
                                   ("dist", "d", K["L_d"], f"{finger}_link2")):
            for k, (V, F) in enumerate(pad_tiles(gen, params[key], link, L, r, phi, sgn, pc)):
                out.append((body, f"{finger}_{link}pad_t{k}", V, F))
    return out
