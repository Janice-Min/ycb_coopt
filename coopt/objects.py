"""YCB 물체 XML/URDF → 충돌 형상(볼록 조각) + 질량 특성 + 안정 자세.

MuJoCo는 mesh 충돌을 볼록 껍질로 계산하므로, 각 충돌 mesh 조각을 볼록 껍질로 바꿔 저장해도
원래 XML과 충돌 결과가 같다(꼭짓점 수만 줄어듦). 물체 하나는 강체 하나로 합친다.
"""
import glob
import os
import pickle

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

G = mujoco.mjtGeom
PRIMS = {int(G.mjGEOM_SPHERE): "sphere", int(G.mjGEOM_CAPSULE): "capsule",
         int(G.mjGEOM_CYLINDER): "cylinder", int(G.mjGEOM_BOX): "box",
         int(G.mjGEOM_ELLIPSOID): "ellipsoid"}


# ------------------------------------------------------------------ 파일 찾기
def list_ycb(ycb_dir):
    """이름 → 파일 경로. 같은 이름의 .xml이 있으면 .xml, 없으면 .urdf."""
    files = {}
    for ext in ("urdf", "xml"):  # xml이 나중에 덮어써서 우선
        for p in glob.glob(os.path.join(ycb_dir, f"*.{ext}")):
            files[os.path.splitext(os.path.basename(p))[0]] = p
    return dict(sorted(files.items()))


# ------------------------------------------------------------------ 기하 도구
def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def hull_mesh(points):
    """볼록 껍질 (꼭짓점, 바깥 방향 삼각형)."""
    try:
        h = ConvexHull(points)
    except Exception:
        h = ConvexHull(points, qhull_options="QJ")
    idx = h.vertices
    remap = {int(v): i for i, v in enumerate(idx)}
    V = points[idx]
    c = V.mean(axis=0)
    F = []
    for tri in h.simplices:
        a, b, d = (remap[int(t)] for t in tri)
        n = np.cross(V[b] - V[a], V[d] - V[a])
        if np.dot(n, V[a] - c) < 0:
            b, d = d, b
        F.append((a, b, d))
    return V, np.array(F, int), float(h.volume)


def _sphere_pts(n=600):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def primitive_points(kind, size):
    """원시 형상 표면 점 (자기 좌표계)."""
    if kind == "sphere":
        return _sphere_pts() * size[0]
    if kind == "ellipsoid":
        return _sphere_pts() * np.asarray(size[:3])
    if kind == "box":
        g = np.linspace(-1, 1, 5)
        pts = np.array([[x, y, z] for x in g for y in g for z in g])
        pts = pts[np.max(np.abs(pts), axis=1) >= 1 - 1e-9]
        return pts * np.asarray(size[:3])
    if kind in ("capsule", "cylinder"):
        r, h = size[0], size[1]
        a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        ring = np.c_[np.cos(a), np.sin(a)] * r
        pts = [np.c_[ring, np.full(len(a), z)] for z in np.linspace(-h, h, 5)]
        if kind == "capsule":
            s = _sphere_pts(400) * r
            pts += [s[s[:, 2] >= 0] + [0, 0, h], s[s[:, 2] <= 0] - [0, 0, h]]
        else:
            for rr in (0.5, 0.0):
                pts += [np.c_[ring * rr, np.full(len(a), h)], np.c_[ring * rr, np.full(len(a), -h)]]
        return np.vstack(pts)
    raise ValueError(kind)


def piece_points(p):
    if p["type"] == "mesh":
        return p["verts"]
    R = quat_to_mat(p["quat"])
    return primitive_points(p["type"], p["size"]) @ R.T + p["pos"]


def sample_surface(pieces, n, rng):
    """면적 비례 표면 샘플 (물체 좌표계)."""
    tris = []
    for p in pieces:
        if p["type"] == "mesh":
            V, F = p["verts"], p["faces"]
        else:
            V, F, _ = hull_mesh(piece_points(p))
        tris.append(V[F])
    T = np.concatenate(tris)
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    k = rng.choice(len(T), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = T[k]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


# ------------------------------------------------------------------ 추출
def _subtree(m, root):
    out, stack = [], [root]
    children = {}
    for b in range(1, m.nbody):
        children.setdefault(int(m.body_parentid[b]), []).append(b)
    while stack:
        b = stack.pop()
        out.append(b)
        stack.extend(children.get(b, []))
    return out


def _load_model(path):
    """from_xml_path가 실패하면(예: Windows 한글 경로) 파이썬으로 파일을 읽어 assets로 넘긴다."""
    try:
        return mujoco.MjModel.from_xml_path(path)
    except Exception as e1:
        import xml.etree.ElementTree as ET
        base = os.path.dirname(os.path.abspath(path))
        with open(path, "rb") as f:
            text = f.read()
        root = ET.fromstring(text)
        dirs = {"": ""}
        comp = root.find("compiler")
        if comp is not None:
            for k in ("meshdir", "texturedir", "assetdir"):
                if comp.get(k):
                    dirs[k] = comp.get(k)
        assets = {}
        for el in root.iter():
            f = el.get("filename") or el.get("file")
            if not f or f.startswith("package://"):
                continue
            for dkey, dval in dirs.items():
                rel = os.path.join(dval, f) if dval else f
                full = rel if os.path.isabs(rel) else os.path.join(base, rel)
                if os.path.exists(full):
                    with open(full, "rb") as fh:
                        data = fh.read()
                    for k in {f, rel, rel.replace("\\", "/"), f.replace("\\", "/")}:
                        assets[k] = data
                    break
        try:
            return mujoco.MjModel.from_xml_string(text.decode("utf-8"), assets)
        except Exception as e2:
            raise RuntimeError(f"불러오기 실패: {e1} / assets 방식: {e2}")


def extract(path):
    """YCB 물체 파일 하나 → dict(pieces, mass_orig, com, inertia, flags)."""
    m = _load_model(path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    flags = []
    is_coll = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    not_plane = m.geom_type != int(G.mjGEOM_PLANE)
    if not np.any(is_coll & not_plane):
        flags.append("no_collision_geom_flag(all geoms used)")
        is_coll = np.ones(m.ngeom, bool)

    # 기준 body: freejoint가 있는 body → 없으면 geom을 가진 최상위 body → 없으면 world
    free_bodies = [int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    geom_bodies = sorted({int(m.geom_bodyid[g]) for g in range(m.ngeom) if is_coll[g] and not_plane[g]})
    if free_bodies:
        roots = free_bodies
    else:
        roots = sorted({int(m.body_rootid[b]) for b in geom_bodies if b != 0}) or [0]
    if len(roots) > 1:
        flags.append(f"multi_body({len(roots)}): largest used")
        vol = {r: sum(m.body_mass[b] for b in _subtree(m, r)) for r in roots}
        roots = [max(vol, key=vol.get)]
    root = roots[0]
    bodies = _subtree(m, root) if root != 0 else [0]
    if root == 0:
        flags.append("static_world_geoms")
    p_root, R_root = d.xpos[root].copy(), d.xmat[root].reshape(3, 3).copy()

    pieces = []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b not in bodies or not is_coll[g] or not not_plane[g]:
            continue
        gp, gR = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
        if m.geom_type[g] == int(G.mjGEOM_MESH):
            mid = int(m.geom_dataid[g])
            a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            Vw = m.mesh_vert[a:a + n] @ gR.T + gp
            V = (Vw - p_root) @ R_root
            if len(V) < 4:
                continue
            Vh, F, vol = hull_mesh(V)
            if vol < 1e-9:
                flags.append(f"tiny_piece_skipped(geom {g})")
                continue
            pieces.append(dict(type="mesh", verts=Vh, faces=F))
        elif int(m.geom_type[g]) in PRIMS:
            pos = R_root.T @ (gp - p_root)
            R = R_root.T @ gR
            pieces.append(dict(type=PRIMS[int(m.geom_type[g])], size=m.geom_size[g].copy(),
                               pos=pos, quat=mat_to_quat(R)))
    if not pieces:
        raise RuntimeError("충돌 geom을 찾지 못함")

    # 질량 특성 (원래 모델 기준, 물체 좌표계)
    M = float(sum(m.body_mass[b] for b in bodies if b != 0))
    com, I = None, None
    if M > 1e-6:
        cw = sum(m.body_mass[b] * d.xipos[b] for b in bodies if b != 0) / M
        Iw = np.zeros((3, 3))
        for b in bodies:
            if b == 0:
                continue
            Rb = d.ximat[b].reshape(3, 3)
            r = d.xipos[b] - cw
            Iw += Rb @ np.diag(m.body_inertia[b]) @ Rb.T + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
        com = R_root.T @ (cw - p_root)
        I = R_root.T @ Iw @ R_root
        if not _valid_inertia(I):
            flags.append("orig_inertia_invalid")
            com, I = None, None
    if com is None:
        M, com, I = hull_mass_props(pieces)
        flags.append("mass_from_hulls(density 1000)")
    return dict(pieces=pieces, mass_orig=M, com=com, inertia=I, flags=flags,
                source=os.path.abspath(path))


def _valid_inertia(I):
    try:
        w = np.linalg.eigvalsh(I)
    except Exception:
        return False
    return bool(np.all(w > 0) and w[0] + w[1] >= w[2] * (1 - 1e-6))


def hull_mass_props(pieces):
    asset, body = object_snippet(dict(pieces=pieces, com=None), mass=None, friction=(1, 0, 0))
    xml = f"<mujoco><asset>{asset}</asset><worldbody>{body}</worldbody></mujoco>"
    m = mujoco.MjModel.from_xml_string(xml)
    b = 1
    R = quat_to_mat(m.body_iquat[b])
    return float(m.body_mass[b]), m.body_ipos[b].copy(), R @ np.diag(m.body_inertia[b]) @ R.T


# ------------------------------------------------------------------ MJCF 조각
def object_snippet(obj, mass, friction, rgba=(0.2, 0.5, 1.0, 1.0), extra_geom_attr=""):
    """(asset xml, body xml). mass=None이면 geom 밀도(1000)로 관성 계산."""
    assets, geoms = [], []
    fr = " ".join(f"{v:g}" for v in friction)
    rg = " ".join(f"{v:g}" for v in rgba)
    for i, p in enumerate(obj["pieces"]):
        if p["type"] == "mesh":
            vs = " ".join(f"{v:.7g}" for v in p["verts"].ravel())
            fs = " ".join(str(int(v)) for v in p["faces"].ravel())
            assets.append(f'<mesh name="obj_m{i}" vertex="{vs}" face="{fs}"/>')
            geoms.append(f'<geom name="obj_g{i}" type="mesh" mesh="obj_m{i}" friction="{fr}" '
                         f'rgba="{rg}" density="1000" {extra_geom_attr}/>')
        else:
            nsz = {"sphere": 1, "capsule": 2, "cylinder": 2, "box": 3, "ellipsoid": 3}[p["type"]]
            sz = " ".join(f"{v:.7g}" for v in p["size"][:nsz])
            geoms.append(f'<geom name="obj_g{i}" type="{p["type"]}" size="{sz}" '
                         f'pos="{" ".join(f"{v:.7g}" for v in p["pos"])}" '
                         f'quat="{" ".join(f"{v:.7g}" for v in p["quat"])}" friction="{fr}" '
                         f'rgba="{rg}" density="1000" {extra_geom_attr}/>')
    inertial = ""
    if mass is not None:
        I = obj["inertia"] * (mass / obj["mass_orig"])
        fi = f"{I[0,0]:.7g} {I[1,1]:.7g} {I[2,2]:.7g} {I[0,1]:.7g} {I[0,2]:.7g} {I[1,2]:.7g}"
        c = " ".join(f"{v:.7g}" for v in obj["com"])
        inertial = f'<inertial pos="{c}" mass="{mass:g}" fullinertia="{fi}"/>'
    body = (f'<body name="object_body" pos="0 0 1"><freejoint name="object_free"/>'
            f'{inertial}{"".join(geoms)}</body>')
    return "".join(assets), body


# ------------------------------------------------------------------ 안정 자세
def rest_facets(points, com, max_facets=2000):
    """책상 위에 놓일 수 있는 면: 볼록 껍질의 (같은 평면끼리 합친) 면 중 질량 중심을 그 면에 수직으로
    내린 점이 면 안에 들어가는 것. 구·원통 옆면처럼 곡면은 작은 면이 많이 생기고 모두 (중립) 안정으로 잡힘.

    반환: dict(d=(F,3) 바깥 법선 = 책상 쪽 '아래' 방향 (물체 좌표계),
               sigma=(F,) 그 방향 지지값 max(P·d), w=(F,) 면적 비율) — 면적 큰 순.
    """
    h = ConvexHull(points)
    eq = h.equations
    groups = {}
    for k, e in enumerate(eq):
        key = tuple(np.round(e / max(1e-12, np.linalg.norm(e[:3])), 4))
        groups.setdefault(key, []).append(k)
    D, S, A = [], [], []
    for key, ks in groups.items():
        nrm = np.asarray(key[:3], float)
        nrm /= np.linalg.norm(nrm)
        vid = np.unique(h.simplices[ks].ravel())
        P = points[vid]
        sigma = float(np.max(P @ nrm))
        # 면 좌표계로 투영
        t1 = np.cross(nrm, [1.0, 0, 0])
        if np.linalg.norm(t1) < 1e-6:
            t1 = np.cross(nrm, [0, 1.0, 0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(nrm, t1)
        uv = np.c_[P @ t1, P @ t2]
        c2 = np.array([com @ t1, com @ t2])
        area = 0.0
        tri = h.simplices[ks]
        for a_, b_, c_ in tri:
            area += 0.5 * np.linalg.norm(np.cross(points[b_] - points[a_], points[c_] - points[a_]))
        try:
            hh = ConvexHull(uv)
            inside = np.all(hh.equations[:, :2] @ c2 + hh.equations[:, 2] <= 1e-9)
        except Exception:  # 면이 선/점 → 무게중심이 그 선 위에 있는지
            if len(uv) == 1:
                inside = np.linalg.norm(uv[0] - c2) < 1e-6
            else:
                d0 = uv[-1] - uv[0]
                tt = np.clip((c2 - uv[0]) @ d0 / max(d0 @ d0, 1e-18), 0, 1)
                inside = np.linalg.norm(uv[0] + tt * d0 - c2) < 1e-4
        if inside:
            D.append(nrm)
            S.append(sigma)
            A.append(area)
    if not D:
        return dict(d=np.zeros((0, 3)), sigma=np.zeros(0), w=np.zeros(0))
    order = np.argsort(A)[::-1][:max_facets]
    A = np.asarray(A)[order]
    return dict(d=np.asarray(D)[order], sigma=np.asarray(S)[order], w=A / A.sum())


# ------------------------------------------------------------------ 저장
def save_pickle(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)
