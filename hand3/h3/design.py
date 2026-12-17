"""3손가락 차동 텐던 그리퍼: 설계 변수 <-> MuJoCo XML.

템플릿(초기 설계 XML, gripper_v2_init.xml)이 기준이다.
  - 그대로 쓰는 것: compiler/option/statistic/visual/asset/default/actuator/sensor/keyframe,
    조명·카메라, 관절 강성·감쇠·armature·범위, 텐던 강성·폭, 풀리·캐리지 높이·질량·이동 관절,
    가이드(아일릿) 위치 규칙(관절에서 떨어진 거리), 텐던이 링크 표면에서 떨어진 거리.
  - 설계 변수로 다시 만드는 것: 손가락 mount 위치·자세, 링크 길이·지름(질량은 부피 비례),
    그에 딸린 가이드·포트·풀리 반지름·캐리지 위치, 텐던 자연 길이(열린 자세 길이), palm 반지름(mount가 넘칠 때만).

손가락 mount 좌표계 (template과 같음): z = 손가락 방향, y = 관절축, x = 굽힘 방향(텐던이 있는 쪽).
자세 3각 (phi, beta, theta)로 만든다:
  h    = (cos phi, sin phi, 0)          굽힘 방향의 수평 방위
  a_h  = z_hat x h                      수평 관절축
  y    = cos beta a_h + sin beta z_hat  관절축 (beta = 관절축 기울기)
  v_up = cos beta z_hat - sin beta a_h  굽힘 평면 안에서 가장 위를 향하는 방향
  z    = cos theta v_up - sin theta h   손가락: v_up에서 굽힘 반대쪽으로 theta(= theta_open) 젖힘
  x    = cos theta h + sin theta v_up
한 쌍 L (y > 0): phi = -toe_in, beta = -splay.  R은 L을 xz 평면에 대해 거울상.
엄지: phi = 180 deg + yaw, beta = 0.
"""
import copy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

# (이름, 설명) — 순서가 곧 최적화 벡터 순서
VARS = [
    ("pair_spacing_mm", "검지-중지 간격: 두 mount 중심 사이 (y)"),
    ("thumb_gap_mm", "엄지-한 쌍 거리: mount 중심 사이 (x)"),
    ("pair_open_deg", "한 쌍 theta_open: 굽힘 평면 안에서 바깥으로 젖힌 각"),
    ("thumb_open_deg", "엄지 theta_open"),
    ("pair_toein_deg", "관절축(한 쌍): 굽힘 방향이 +x(엄지 쪽)에서 중앙선 쪽으로 돌아간 각"),
    ("pair_splay_deg", "관절축(한 쌍): 관절축 기울기 - 굽힘 평면이 바깥으로 기운 각"),
    ("thumb_yaw_deg", "관절축(엄지): 대향 방향, 굽힘 방향의 수평 방위 (0 = -x, 한 쌍 가운데 쪽)"),
    ("pair_L1_mm", "한 쌍 proximal 길이"),
    ("pair_L2_mm", "한 쌍 distal 길이"),
    ("thumb_L1_mm", "엄지 proximal 길이"),
    ("thumb_L2_mm", "엄지 distal 길이"),
    ("pair_d_mm", "한 쌍 링크 지름"),
    ("thumb_d_mm", "엄지 링크 지름"),
]
NAMES = [v[0] for v in VARS]
FINGERS = ("pair_L", "pair_R", "thumb")
LINK_BODIES = {f: (f"{f}_prox", f"{f}_dist") for f in FINGERS}

C_DARK = ".12 .19 .28 1"
C_LIGHT = ".53 .62 .71 1"
RGBA = {"pair": (".15 .47 .68 1", ".65 .82 .92 1"), "thumb": (".92 .57 .19 1", ".94 .89 .73 1")}


def _f(v):
    if np.isscalar(v):
        v = [v]
    return " ".join(f"{float(x):.10g}" for x in v)


def _vec(s):
    return np.array([float(t) for t in s.split()])


def _unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def mount_frame(phi, beta, theta):
    """(rad) -> 3x3 [x y z] (열 = mount 축, palm 좌표)."""
    zh = np.array([0.0, 0, 1])
    h = np.array([np.cos(phi), np.sin(phi), 0.0])
    a_h = np.array([-np.sin(phi), np.cos(phi), 0.0])
    y = np.cos(beta) * a_h + np.sin(beta) * zh
    v_up = np.cos(beta) * zh - np.sin(beta) * a_h
    z = np.cos(theta) * v_up - np.sin(theta) * h
    x = np.cos(theta) * h + np.sin(theta) * v_up
    return np.c_[x, y, z]


def frame_angles(R):
    """mount_frame의 역: 3x3 -> (phi, beta, theta) rad."""
    x, y, z = R[:, 0], R[:, 1], R[:, 2]
    beta = np.arcsin(np.clip(y[2], -1, 1))
    a_h = _unit([y[0], y[1], 0.0])
    phi = np.arctan2(-a_h[0], a_h[1])
    h = np.array([np.cos(phi), np.sin(phi), 0.0])
    v_up = np.cos(beta) * np.array([0, 0, 1.0]) - np.sin(beta) * a_h
    theta = np.arctan2(-z @ h, z @ v_up)
    return float(phi), float(beta), float(theta)


def mirror_y(R):
    M = np.diag([1.0, -1.0, 1.0])
    return np.c_[M @ R[:, 0], -(M @ R[:, 1]), M @ R[:, 2]]


def xyaxes_of(R):
    return np.r_[R[:, 0], R[:, 1]]


def R_of_xyaxes(s):
    v = _vec(s)
    x, y = _unit(v[:3]), _unit(v[3:])
    return np.c_[x, y, np.cross(x, y)]


class HandTemplate:
    """템플릿 XML을 읽어 고정 값과 초기 설계 x0를 꺼내고, 설계 -> XML을 만든다."""

    def __init__(self, path):
        self.path = path
        self.root = ET.parse(path).getroot()
        r = self.root
        B = {b.get("name"): b for b in r.iter("body")}
        J = {j.get("name"): j for j in r.iter("joint")}
        G = {g.get("name"): g for g in r.iter("geom") if g.get("name")}
        S = {s.get("name"): s for s in r.iter("site")}
        self.B, self.J = B, J

        # --- 손가락 고정 값 ---
        self.fix = {}
        for kind, f in (("pair", "pair_L"), ("thumb", "thumb")):
            r0 = float(_vec(G[f"{f}_prox_link"].get("size"))[0])
            L1 = float(_vec(G[f"{f}_prox_link"].get("fromto"))[5])
            L2 = float(_vec(G[f"{f}_dist_link"].get("fromto"))[5])
            c0 = float(_vec(S[f"{f}_base"].get("pos"))[0])
            self.fix[kind] = dict(
                r0=r0, L1_0=L1, L2_0=L2,
                m1_0=float(G[f"{f}_prox_link"].get("mass")), m2_0=float(G[f"{f}_dist_link"].get("mass")),
                cable_off=c0 - r0,                                   # 텐던이 링크 표면에서 떨어진 거리
                base_z=float(_vec(S[f"{f}_base"].get("pos"))[2]),     # 관절 아래 가이드
                p_in=float(_vec(S[f"{f}_prox_in"].get("pos"))[2]),    # 관절에서 위로
                p_out_end=L1 - float(_vec(S[f"{f}_prox_out"].get("pos"))[2]),
                d_in=float(_vec(S[f"{f}_dist_in"].get("pos"))[2]),
                d_out_end=L2 - float(_vec(S[f"{f}_dist_out"].get("pos"))[2]),
                eye_size=G[f"{f}_prox_in_eye"].get("size"),
                eye_inset=c0 - float(_vec(G[f"{f}_prox_in_eye"].get("pos"))[0]),
                j1={k: v for k, v in J[f"{f}_prox_pin"].attrib.items() if k != "name"},
                j2={k: v for k, v in J[f"{f}_dist_pin"].attrib.items() if k != "name"},
            )
        self.mount_z = float(_vec(B["pair_L_mount"].get("pos"))[2])
        palm_geoms = list(B["palm"].findall("geom"))
        self.base_geom = copy.deepcopy(palm_geoms[0])      # 바닥판 (충돌)
        self.plate_geom = copy.deepcopy(palm_geoms[1])     # 윗판 (보기)
        self.R_palm0 = float(_vec(self.base_geom.get("size"))[0])
        self.base_top = float(_vec(self.base_geom.get("pos"))[2] + _vec(self.base_geom.get("size"))[1])
        self.pulley = copy.deepcopy(B["moving_pulley"])
        self.carriage = copy.deepcopy(B["thumb_carriage"])
        self.pulley_z = float(_vec(self.pulley.get("pos"))[2])
        self.carriage_z = float(_vec(self.carriage.get("pos"))[2])
        wraps = [s for s in self.pulley.findall("site") if s.get("name", "").startswith("wrap_")]
        self.n_wrap = len(wraps)
        Rp0 = float(_vec(wraps[0].get("pos"))[1])          # 템플릿 풀리 반지름 (= 텐던이 감기는 반지름)
        pg0 = self.pulley.findall("geom")
        self.pulley_off = [float(_vec(g.get("size"))[0]) - Rp0 for g in pg0[:3]]   # 보기용 원판 반지름 차
        ten = {t.get("name"): t for t in r.iter("spatial")}
        self.tendon_attr = {n: {k: v for k, v in t.attrib.items() if k not in ("name", "springlength")}
                            for n, t in ten.items()}

        # --- 초기 설계 x0 ---
        pL = _vec(B["pair_L_mount"].get("pos"))
        pT = _vec(B["thumb_mount"].get("pos"))
        self.center_x = 0.5 * (pL[0] + pT[0])              # 한 쌍과 엄지 mount의 가운데 (고정)
        phL, beL, thL = frame_angles(R_of_xyaxes(B["pair_L_mount"].get("xyaxes")))
        phT, beT, thT = frame_angles(R_of_xyaxes(B["thumb_mount"].get("xyaxes")))
        self.thumb_beta = beT                               # 엄지 관절축 기울기 (고정, 보통 0)
        fp, ft = self.fix["pair"], self.fix["thumb"]
        self.x0 = dict(
            pair_spacing_mm=2 * pL[1] * 1000, thumb_gap_mm=(pT[0] - pL[0]) * 1000,
            pair_open_deg=np.degrees(thL), thumb_open_deg=np.degrees(thT),
            pair_toein_deg=-np.degrees(phL), pair_splay_deg=-np.degrees(beL),
            thumb_yaw_deg=(np.degrees(phT) - 180.0 + 180.0) % 360.0 - 180.0,
            pair_L1_mm=fp["L1_0"] * 1000, pair_L2_mm=fp["L2_0"] * 1000,
            thumb_L1_mm=ft["L1_0"] * 1000, thumb_L2_mm=ft["L2_0"] * 1000,
            pair_d_mm=2 * fp["r0"] * 1000, thumb_d_mm=2 * ft["r0"] * 1000)
        self.x0 = {k: float(v) for k, v in self.x0.items()}

    # ------------------------------------------------------------------ 기하
    def geometry(self, d):
        """설계 dict -> 손가락별 mount 위치·자세와 치수 (m, rad)."""
        mm = 1e-3
        xp = self.center_x - 0.5 * d["thumb_gap_mm"] * mm
        xt = self.center_x + 0.5 * d["thumb_gap_mm"] * mm
        yp = 0.5 * d["pair_spacing_mm"] * mm
        RL = mount_frame(np.radians(-d["pair_toein_deg"]), np.radians(-d["pair_splay_deg"]),
                         np.radians(d["pair_open_deg"]))
        RT = mount_frame(np.radians(180.0 + d["thumb_yaw_deg"]), self.thumb_beta, np.radians(d["thumb_open_deg"]))
        out = {}
        for f, kind, pos, R in (("pair_L", "pair", (xp, yp), RL), ("pair_R", "pair", (xp, -yp), mirror_y(RL)),
                                ("thumb", "thumb", (xt, 0.0), RT)):
            fx = self.fix[kind]
            r = 0.5 * d[f"{kind}_d_mm"] * mm
            L1, L2 = d[f"{kind}_L1_mm"] * mm, d[f"{kind}_L2_mm"] * mm
            p = np.array([pos[0], pos[1], self.mount_z])
            c = r + fx["cable_off"]
            base_w = p + R @ np.array([c, 0.0, fx["base_z"]])
            out[f] = dict(kind=kind, pos=p, R=R, r=r, L1=L1, L2=L2, c=c, base_w=base_w,
                          m1=fx["m1_0"] * (r / fx["r0"]) ** 2 * L1 / fx["L1_0"],
                          m2=fx["m2_0"] * (r / fx["r0"]) ** 2 * L2 / fx["L2_0"])
        return out

    def check(self, d):
        """기하 제약 위반 [(이름, 크기 m)] — 빈 목록이면 통과 (컴파일 전 검사)."""
        g = self.geometry(d)
        v = []
        clr = 0.002
        L, Rr, T = g["pair_L"], g["pair_R"], g["thumb"]
        v.append(("pair_pedestal_overlap", (L["r"] + Rr["r"] + clr) - np.linalg.norm(L["pos"][:2] - Rr["pos"][:2])))
        v.append(("thumb_pedestal_overlap", (L["r"] + T["r"] + clr) - np.linalg.norm(L["pos"][:2] - T["pos"][:2])))
        v.append(("pulley_radius_small", 0.004 - L["base_w"][1]))      # 풀리 반지름 = L 가이드의 y
        for f in ("pair_L", "thumb"):
            fx = self.fix[g[f]["kind"]]
            v.append((f"{f}_L1_short", (fx["p_in"] + fx["p_out_end"] + 0.005) - g[f]["L1"]))
            v.append((f"{f}_L2_short", (fx["d_in"] + fx["d_out_end"] + 0.005) - g[f]["L2"]))
        return [(n, float(x)) for n, x in v if x > 0]

    # ------------------------------------------------------------------ XML
    def _finger_xml(self, f, gf):
        kind, fx = gf["kind"], self.fix[gf["kind"]]
        r, c, L1, L2 = gf["r"], gf["c"], gf["L1"], gf["L2"]
        col1, col2 = RGBA[kind]
        eye_x = c - fx["eye_inset"]
        es = fx["eye_size"]
        mount = ET.Element("body", name=f"{f}_mount", pos=_f(gf["pos"]), xyaxes=_f(xyaxes_of(gf["R"])))
        ET.SubElement(mount, "geom", name=f"{f}_base_eye", type="box", pos=_f([eye_x, 0, fx["base_z"]]),
                      size=es, mass="0", rgba=C_DARK)
        ET.SubElement(mount, "site", name=f"{f}_base", pos=_f([c, 0, fx["base_z"]]), size="0.00035", rgba="0 0 0 0")

        def link(parent, name, L, m, jattr, col, sites, tip):
            b = ET.SubElement(parent, "body", name=name, pos=_f([0, 0, 0]) if parent is mount else _f([0, 0, L1]),
                              gravcomp="1")
            ET.SubElement(b, "joint", name=f"{name}_pin", **jattr)
            for s in (-1, 1):   # 핀 (보기)
                ET.SubElement(b, "geom", type="cylinder", pos=_f([0, s * r, 0]), size="0.005 0.00135", rgba=C_DARK,
                              contype="0", conaffinity="0", mass="0", xyaxes="1 0 0 0 0 1")
                ET.SubElement(b, "geom", type="cylinder", pos=_f([0, s * (r + 0.0014), 0]), size="0.003 0.0004",
                              rgba=C_LIGHT, contype="0", conaffinity="0", mass="0", xyaxes="1 0 0 0 0 1")
            ET.SubElement(b, "geom", name=f"{name}_link", type="capsule", fromto=_f([0, 0, 0, 0, 0, L]), size=_f(r),
                          mass=_f(m), rgba="0 0 0 0")
            ET.SubElement(b, "geom", type="cylinder", pos=_f([0, 0, L / 2]), size=_f([r, L / 2]), rgba=col,
                          contype="0", conaffinity="0", mass="0")
            ET.SubElement(b, "geom", type="sphere", pos="0 0 0", size=_f(r + 0.0001), rgba=C_DARK,
                          contype="0", conaffinity="0", mass="0")
            if tip:
                ET.SubElement(b, "geom", type="sphere", pos=_f([0, 0, L]), size=_f(r), rgba=col,
                              contype="0", conaffinity="0", mass="0")
            zi, zo = sites
            ET.SubElement(b, "geom", name=f"{name}_cable_span", type="capsule", fromto=_f([c, 0, zi, c, 0, zo]),
                          size="0.0009", mass="0", rgba="0 0 0 0")
            for tag, z in (("in", zi), ("out", zo)):
                ET.SubElement(b, "geom", name=f"{name}_{tag}_eye", type="box", pos=_f([eye_x, 0, z]), size=es,
                              mass="0", rgba=C_DARK)
                ET.SubElement(b, "site", name=f"{name}_{tag}", pos=_f([c, 0, z]), size="0.00035", rgba="0 0 0 0")
            return b

        prox = link(mount, f"{f}_prox", L1, gf["m1"], fx["j1"], col1, (fx["p_in"], L1 - fx["p_out_end"]), False)
        dist = link(prox, f"{f}_dist", L2, gf["m2"], fx["j2"], col2, (fx["d_in"], L2 - fx["d_out_end"]), True)
        ET.SubElement(dist, "site", name=f"{f}_tip", pos=_f([0, 0, L2]), size="0.00035", rgba="0 0 0 0")
        hz = 0.5 * (self.mount_z - self.base_top)
        ped = ET.Element("geom", type="cylinder", pos=_f([gf["pos"][0], gf["pos"][1], self.base_top + hz]),
                         size=_f([r, hz]), rgba=C_DARK, contype="0", conaffinity="0", mass="0")
        port = ET.Element("site", name=f"{f}_port", pos=_f([gf["base_w"][0], gf["base_w"][1], 0.0]),
                          size="0.00035", rgba="0 0 0 0")
        return mount, ped, port

    def build(self, d, springlength=True):
        """설계 dict -> 그리퍼 XML 문자열 (템플릿과 같은 형식). springlength=True면 열린 자세 텐던 길이를 넣음."""
        g = self.geometry(d)
        root = copy.deepcopy(self.root)
        wb_old = root.find("worldbody")
        wb = ET.Element("worldbody")
        for el in wb_old:
            if el.tag in ("light", "camera"):
                wb.append(copy.deepcopy(el))
        palm = ET.SubElement(wb, "body", name="palm")
        reach = max(np.linalg.norm(gf["pos"][:2]) + gf["r"] for gf in g.values())
        reach0 = getattr(self, "_reach0", None)   # 템플릿 mount 바깥 끝 — palm 여유는 템플릿과 같게
        if reach0 is None:
            g0 = self.geometry(self.x0)
            self._reach0 = reach0 = max(np.linalg.norm(gf["pos"][:2]) + gf["r"] for gf in g0.values())
        R_palm = max(self.R_palm0, reach + (self.R_palm0 - reach0))
        base = copy.deepcopy(self.base_geom)
        base.set("size", _f([R_palm, _vec(base.get("size"))[1]]))
        plate = copy.deepcopy(self.plate_geom)
        plate.set("size", _f([R_palm - (self.R_palm0 - float(_vec(self.plate_geom.get("size"))[0])),
                              _vec(plate.get("size"))[1]]))
        palm.extend([base, plate])
        for f in FINGERS:
            mount, ped, port = self._finger_xml(f, g[f])
            palm.extend([mount, ped, port])
        # 차동 풀리: L/R 가이드 바로 아래, 반지름 = L 가이드의 y
        bL = g["pair_L"]["base_w"]
        Rp = float(bL[1])
        pul = copy.deepcopy(self.pulley)
        pul.set("pos", _f([bL[0], 0.0, self.pulley_z]))
        pg = pul.findall("geom")
        for k in range(3):
            pg[k].set("size", _f([Rp + self.pulley_off[k], _vec(pg[k].get("size"))[1]]))
        for s in [s for s in pul.findall("site") if s.get("name", "").startswith("wrap_")]:
            pul.remove(s)
        n = self.n_wrap
        for i in range(n):
            a = np.pi * i / (n - 1)
            ET.SubElement(pul, "site", name=f"wrap_{i:02d}", pos=_f([0, Rp * np.cos(a), -Rp * np.sin(a)]),
                          size="0.00035", rgba="0 0 0 0")
        wb.append(pul)
        bT = g["thumb"]["base_w"]
        car = copy.deepcopy(self.carriage)
        car.set("pos", _f([bT[0], bT[1], self.carriage_z]))
        wb.append(car)
        # 텐던
        ten = ET.Element("tendon")
        pc = ET.SubElement(ten, "spatial", name="pair_cable", **self.tendon_attr["pair_cable"])
        seq = ([f"pair_L_dist_out", "pair_L_dist_in", "pair_L_prox_out", "pair_L_prox_in", "pair_L_base", "pair_L_port"]
               + [f"wrap_{i:02d}" for i in range(n)]
               + ["pair_R_port", "pair_R_base", "pair_R_prox_in", "pair_R_prox_out", "pair_R_dist_in", "pair_R_dist_out"])
        for s in seq:
            ET.SubElement(pc, "site", site=s)
        tc = ET.SubElement(ten, "spatial", name="thumb_cable", **self.tendon_attr["thumb_cable"])
        for s in ["thumb_pull", "thumb_port", "thumb_base", "thumb_prox_in", "thumb_prox_out", "thumb_dist_in",
                  "thumb_dist_out"]:
            ET.SubElement(tc, "site", site=s)
        # 템플릿 순서대로 교체
        for i, el in enumerate(list(root)):
            if el.tag == "worldbody":
                root.remove(el)
                root.insert(i, wb)
            elif el.tag == "tendon":
                root.remove(el)
                root.insert(i, ten)
        xml = ET.tostring(root, encoding="unicode")
        if springlength:
            m = mujoco.MjModel.from_xml_string(xml)
            dd = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, dd, m.key("open").id) if m.nkey else mujoco.mj_resetData(m, dd)
            mujoco.mj_forward(m, dd)
            for t in ("pair_cable", "thumb_cable"):
                ten.find(f"spatial[@name='{t}']").set("springlength", _f([0, dd.ten_length[m.tendon(t).id]]))
            xml = ET.tostring(root, encoding="unicode")
        return xml

    # ------------------------------------------------------------------ 컴파일 뒤 검사
    def self_collision(self, xml):
        """열린 자세에서 서로 다른 손가락끼리 겹치면 그 깊이(m), 없으면 0."""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        owner = {m.body(b).id: f for f in FINGERS for b in LINK_BODIES[f]}
        worst = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            o1, o2 = owner.get(m.geom_bodyid[c.geom1]), owner.get(m.geom_bodyid[c.geom2])
            if o1 and o2 and o1 != o2 and c.dist < 0:
                worst = max(worst, -float(c.dist))
        return worst


class Space:
    """설계 공간: 범위, 고정 변수, [0,1] 정규화 벡터 <-> 설계 dict (최적화는 활성 변수만)."""

    def __init__(self, bounds, x0, fixed=()):
        self.bounds = {n: (float(bounds[n][0]), float(bounds[n][1])) for n in NAMES}
        self.x0 = dict(x0)
        self.fixed = {n: float(self.x0[n]) for n in fixed}
        self.active = [n for n in NAMES if n not in self.fixed]
        for n in NAMES:
            lo, hi = self.bounds[n]
            if not lo <= self.x0[n] <= hi:
                raise ValueError(f"x0 {n}={self.x0[n]:.3f} 이 범위 [{lo}, {hi}] 밖")

    def to_z(self, d):
        return np.array([(d[n] - self.bounds[n][0]) / (self.bounds[n][1] - self.bounds[n][0]) for n in self.active])

    def from_z(self, z):
        d = dict(self.fixed)
        for i, n in enumerate(self.active):
            lo, hi = self.bounds[n]
            d[n] = float(lo + np.clip(z[i], 0.0, 1.0) * (hi - lo))
        return {n: d[n] for n in NAMES}
