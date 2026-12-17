"""YCB 물체(기본 apple) 불러오기: v1 objects.pkl의 충돌 형상 + v2 natural.pkl의 자연 놓임 자세.

- 충돌 형상: objects.pkl[name]["pieces"] (볼록 조각 mesh / 원시 형상) — v1 prepare_objects.py 결과
- 질량 특성: 조각들을 균일 밀도로 보고 MuJoCo로 계산한 무게중심·관성을 질량에 맞춰 비율 조정
  (objects.pkl의 apple 관성은 원본 XML의 자리표시 값 diag(1e-3)이라 실제 구보다 수십 배 크다)
- 자연 놓임 자세: natural.pkl[name]["poses"] (d: 책상 쪽 '아래' 단위벡터, pi: 확률).
  natural.pkl이 없으면 objects.pkl의 안정 면(rest) 중 면적 큰 2개를 면적 비율로 쓴다.
"""
import functools
import os
import pickle

import mujoco
import numpy as np


@functools.lru_cache(maxsize=4)
def _load(path):
    """pickle 읽기 (같은 파일은 한 번만 — 물체 78종을 만들 때 objects.pkl을 매번 읽지 않게)."""
    with open(path, "rb") as f:
        return pickle.load(f)


def _hull_faces(V):
    from scipy.spatial import ConvexHull
    h = ConvexHull(V)
    c = V.mean(axis=0)
    F = []
    for a, b, d in h.simplices:
        if np.dot(np.cross(V[b] - V[a], V[d] - V[a]), V[a] - c) < 0:
            b, d = d, b
        F.append((a, b, d))
    return np.array(F, int)


def piece_xml(pieces, prefix="obj"):
    """(asset 조각들, geom 조각들) — geom 속성(마찰 등)은 나중에 붙임."""
    assets, geoms = [], []
    for i, p in enumerate(pieces):
        if p["type"] == "mesh":
            V = np.asarray(p["verts"], float)
            F = np.asarray(p.get("faces"), int) if p.get("faces") is not None else _hull_faces(V)
            assets.append(f'<mesh name="{prefix}_m{i}" vertex="{" ".join(f"{v:.7g}" for v in V.ravel())}" '
                          f'face="{" ".join(str(int(v)) for v in F.ravel())}"/>')
            geoms.append(f'type="mesh" mesh="{prefix}_m{i}"')
        else:
            nsz = {"sphere": 1, "capsule": 2, "cylinder": 2, "box": 3, "ellipsoid": 3}[p["type"]]
            geoms.append(f'type="{p["type"]}" size="{" ".join(f"{v:.7g}" for v in p["size"][:nsz])}" '
                         f'pos="{" ".join(f"{v:.7g}" for v in p["pos"])}" '
                         f'quat="{" ".join(f"{v:.7g}" for v in p["quat"])}"')
    return assets, geoms


def mass_props(pieces):
    """균일 밀도 1000으로 본 (질량, 무게중심, 관성 행렬) — 물체 좌표계."""
    assets, geoms = piece_xml(pieces, "mp")
    body = "".join(f'<geom {g} density="1000"/>' for g in geoms)
    xml = (f'<mujoco><asset>{"".join(assets)}</asset><worldbody><body name="b"><freejoint/>{body}</body>'
           f'</worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.body_iquat[1])
    R = R.reshape(3, 3)
    return float(m.body_mass[1]), m.body_ipos[1].copy(), R @ np.diag(m.body_inertia[1]) @ R.T


class ObjectData:
    def __init__(self, name, objects_pkl, natural_pkl=None):
        objs = _load(objects_pkl)
        if name not in objs:
            raise KeyError(f"{name}이(가) {objects_pkl}에 없음")
        o = objs[name]
        self.name = name
        self.pieces = o["pieces"]
        self.hull_pts = np.asarray(o["hull_pts"], float)
        self.surface = np.asarray(o.get("surface", o["hull_pts"]), float)    # 표면 샘플 (파지 기준점 계산용)
        self.mass_orig = float(o["mass_orig"])
        m1000, self.com, I1000 = mass_props(self.pieces)
        self.I_per_kg = I1000 / m1000                 # 질량 1 kg일 때 관성
        self.center = 0.5 * (self.hull_pts.min(0) + self.hull_pts.max(0))   # 파지 기준점 (경계 상자 가운데)
        self.extent = self.hull_pts.max(0) - self.hull_pts.min(0)
        self.poses, self.pose_source = self._poses(o, name, natural_pkl)

    def _poses(self, o, name, natural_pkl):
        if natural_pkl and os.path.exists(natural_pkl):
            nat = _load(natural_pkl)
            if name in nat and nat[name]["poses"]:
                P = [dict(d=np.asarray(p["d"], float), pi=float(p["pi"])) for p in nat[name]["poses"]]
                return P, f"natural.pkl ({len(P)}개)"
        rest = o["rest"]
        k = min(2, len(rest["d"]))
        w = np.asarray(rest["w"][:k], float)
        P = [dict(d=np.asarray(rest["d"][i], float), pi=float(w[i] / w.sum())) for i in range(k)]
        return P, "objects.pkl rest 면 (natural.pkl 없음)"

    def snippet(self, mass, friction, rgba=(0.78, 0.12, 0.1, 1.0), condim=3, priority=1):
        """(asset xml, body xml). body 이름 object_body, freejoint object_free."""
        assets, geoms = piece_xml(self.pieces, "obj")
        fr = " ".join(f"{v:g}" for v in friction)
        rg = " ".join(f"{v:g}" for v in rgba)
        gx = "".join(f'<geom name="obj_g{i}" {g} friction="{fr}" condim="{condim}" priority="{priority}" '
                     f'rgba="{rg}" mass="0"/>' for i, g in enumerate(geoms))
        I = self.I_per_kg * mass
        fi = f"{I[0,0]:.7g} {I[1,1]:.7g} {I[2,2]:.7g} {I[0,1]:.7g} {I[0,2]:.7g} {I[1,2]:.7g}"
        body = (f'<body name="object_body" pos="0 0 1"><freejoint name="object_free"/>'
                f'<inertial pos="{" ".join(f"{v:.7g}" for v in self.com)}" mass="{mass:g}" fullinertia="{fi}"/>'
                f'{gx}</body>')
        return "".join(assets), body
