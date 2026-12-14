"""손가락별 패드 → MuJoCo mesh 타일. 높이맵·관절 2 규칙·타일 나누기는 v1(coopt.pads)과 같다."""
from coopt.pads import pad_tiles


def build_pad_geoms2(gen, pf, K, r, phi, pc):
    """pf = {'upper': {'p': 변수, 'd': 변수}, 'lower': {...}} → [(link body, geom 이름, 꼭짓점, 면)].
    sym(거울 대칭)도 두 손가락에 같은 값을 넣으면 v1 build_pad_geoms와 같은 결과."""
    out = []
    for finger, sgn in (("upper", 1.0), ("lower", -1.0)):
        for link, key, L, body in (("prox", "p", K["L_p"], f"{finger}_link1"),
                                   ("dist", "d", K["L_d"], f"{finger}_link2")):
            for k, (V, F) in enumerate(pad_tiles(gen, pf[finger][key], link, L, r, phi, sgn, pc)):
                out.append((body, f"{finger}_{link}pad_t{k}", V, F))
    return out
