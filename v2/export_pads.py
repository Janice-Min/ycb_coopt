"""[Stage R] 실물 제작용 내보내기: run의 최종(또는 최고) 설계 → 패드 STL 4개 + 치수 JSON.

실행 (ycb_coopt 폴더에서 — v1/, v2/가 들어 있는 폴더)
    python v2/export_pads.py --run v2/runs/sym/sim/seed04
    python v2/export_pads.py --run v2/runs/sym/sim/seed04 --design best --out v2/export/sym_sim_s04
    python v2/export_pads.py --v1 v1/runs/exp3/sym/seed04/best.json --layout sym   # v1 설계도 가능

옵션
    --run DIR         run 폴더 (final.json이 있으면 그것, 없으면 best.json)
    --design          auto | final | best
    --v1 PATH         v1 best.json 경로 (--layout 필요)
    --layout          sym | nonsym (--v1일 때)
    --out DIR         결과 폴더 (기본: <run>/export)

결과
    pad_<손가락>_<링크>.stl   패드 하나 (관절 2 규칙 적용 후 볼록 타일들을 한 파일에). 단위 mm, 그 링크의 body 좌표:
                              원점 = 그 링크의 관절(proximal: 관절 1, distal: 관절 2), 링크 축은 -x 방향,
                              안쪽(물체 쪽)은 upper -y / lower +y, 폭은 z. 타일끼리 겹치는 면이 있으니
                              슬라이서에서 합치거나(union) CAD에서 링크 모델에 붙여 하나로 만든다.
    dimensions.json           L_p, L_d (mm), G (피벗 간격, mm), θ_open (deg), 링크 반지름, 패드 변수, 설계 설명
    preview.stl               열린 자세의 그리퍼 전체 (palm 좌표, mm) — 형상 확인용
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import coopt_v2  # noqa: E402,F401  (v1 폴더의 coopt를 찾아 sys.path에 넣음 — coopt_v2/__init__.py)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from coopt.gripper import GripperTemplate  # noqa: E402
from coopt.objects import hull_mesh  # noqa: E402
from coopt_v2 import eval2 as ev  # noqa: E402
from coopt_v2.config2 import describe2, design_to_K, load_config2, pad_params2, to_layout_keys  # noqa: E402
from coopt_v2.pads2 import build_pad_geoms2  # noqa: E402
from coopt_v2.runutil2 import read_json, write_json  # noqa: E402


def write_stl(path, tris, name="pad"):
    """tris: (n, 3, 3) mm → ASCII STL."""
    with open(path, "w", encoding="ascii") as f:
        f.write(f"solid {name}\n")
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            n = n / (np.linalg.norm(n) or 1.0)
            f.write(f" facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n  outer loop\n")
            for v in t:
                f.write(f"   vertex {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            f.write("  endloop\n endfacet\n")
        f.write(f"endsolid {name}\n")


def preview_tris(xml):
    """열린 자세 모델의 충돌 geom들을 palm 좌표 삼각형으로 (원통·캡슐·상자는 점 구름의 볼록 껍질)."""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("open").id)
    mujoco.mj_kinematics(m, d)
    palm = m.body("palm").id
    p0, R0 = d.xpos[palm], d.xmat[palm].reshape(3, 3)
    keep = {m.body(n).id for n in ("palm", "upper_link1", "upper_link2", "lower_link1", "lower_link2")}
    tris = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in keep or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        c, R, s, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g])
            a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            P = m.mesh_vert[a:a + n]
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            P = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s[:3]
        elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
            a_ = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            ring = np.c_[np.cos(a_), np.sin(a_)] * s[0]
            P = np.vstack([np.c_[ring, np.full(24, z)] for z in (-s[1], s[1])])
            if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                u = np.random.default_rng(0).normal(size=(200, 3))
                u = u / np.linalg.norm(u, axis=1)[:, None] * s[0]
                P = np.vstack([P, u + [0, 0, s[1]], u - [0, 0, s[1]]])
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            u = np.random.default_rng(0).normal(size=(200, 3))
            P = u / np.linalg.norm(u, axis=1)[:, None] * s[0]
        else:
            continue
        W = (P @ R.T + c - p0) @ R0
        try:
            V, F, _ = hull_mesh(W)
        except Exception:
            continue
        tris.append(V[F] * 1000)
    return np.concatenate(tris) if tris else np.zeros((0, 3, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_v2.yaml"))
    ap.add_argument("--run")
    ap.add_argument("--design", default="auto", choices=["auto", "final", "best"])
    ap.add_argument("--v1")
    ap.add_argument("--layout", choices=["sym", "nonsym"])
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg = load_config2(args.config)
    if args.v1:
        if not args.layout:
            raise SystemExit("--v1에는 --layout이 필요합니다.")
        layout, src = args.layout, os.path.abspath(args.v1)
        design = read_json(src)["design"]
        out = args.out or os.path.join(os.path.dirname(src), "export")
    elif args.run:
        d = os.path.abspath(args.run)
        layout = "nonsym" if f"{os.sep}nonsym{os.sep}" in d + os.sep or "/nonsym/" in d.replace("\\", "/") else "sym"
        order = ["final", "best"] if args.design == "auto" else [args.design]
        src = next((os.path.join(d, f"{w}.json") for w in order if os.path.exists(os.path.join(d, f"{w}.json"))), None)
        if src is None:
            raise SystemExit(f"{d}에 final.json / best.json이 없습니다.")
        design = read_json(src)["design"]
        out = args.out or os.path.join(d, "export")
    else:
        raise SystemExit("--run 또는 --v1 을 주세요.")
    design = to_layout_keys(design, cfg, layout)
    os.makedirs(out, exist_ok=True)
    t = GripperTemplate(cfg["templates"][layout], layout)
    K = design_to_K(design)
    pp = pad_params2(design, cfg, layout)
    files = []
    if pp:
        geoms = build_pad_geoms2(cfg["pad"]["generator"], pp, K, t.r_link, t.q2_max, cfg["pad"])
        groups = {}
        for body, gname, V, F in geoms:
            key = gname.rsplit("_t", 1)[0]           # upper_proxpad 등
            groups.setdefault(key, []).append(V[F] * 1000)
        for key, tl in groups.items():
            p = os.path.join(out, f"pad_{key.replace('pad', '')}.stl")
            write_stl(p, np.concatenate(tl), key)
            files.append(os.path.basename(p))
    xml = ev.gripper_xml2(design, cfg, layout, keep_object=True, tmpl=t)
    write_stl(os.path.join(out, "preview.stl"), preview_tris(xml), "gripper_open")
    write_json(os.path.join(out, "dimensions.json"), dict(
        source=src, layout=layout, describe=describe2(design), design=design,
        L_p_mm=K["L_p"] * 1000, L_d_mm=K["L_d"] * 1000, G_mm=design["G_mm"], th_open_deg=design["th_open_deg"],
        link_radius_mm=t.r_link * 1000, joint2_max_deg=float(np.degrees(t.q2_max)), pad_files=files,
        pad_frame="링크 body 좌표, mm: 원점 = 그 링크의 관절, 링크 축 -x, 안쪽 upper -y / lower +y, 폭 z"))
    print(f"{describe2(design)}\n저장: {out} ({', '.join(files) or '패드 없음'}, preview.stl, dimensions.json)")


if __name__ == "__main__":
    main()
