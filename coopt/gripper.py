"""그리퍼 템플릿 XML(sym_gripper / nonsym_gripper)을 설계 변수로 수정.

두 템플릿은 이름(body/geom/site/joint)이 같고 손가락 z 위치만 다르므로 같은 코드로 다룬다.
y·x 값만 바꾸고 z 값(엇갈림 ±12 mm)은 그대로 둔다.
관계식(오프셋)은 하드코딩하지 않고 템플릿에서 읽는다.
"""
import xml.etree.ElementTree as ET

import numpy as np

OBJ_ASSET_MARK = "<!--__OBJ_ASSET__-->"
OBJ_BODY_MARK = "<!--__OBJ_BODY__-->"

FINGERS = ("upper", "lower")
SIGN = {"upper": +1.0, "lower": -1.0}
LINK_BODIES = {"upper": ("upper_link1", "upper_link2"), "lower": ("lower_link1", "lower_link2")}
LINK_GEOMS = {"upper": ("upper_green_link", "upper_red_link"),
              "lower": ("lower_green_link", "lower_red_link")}
FINGER_JOINTS = {"upper": ("joint1", "joint2"), "lower": ("joint3", "joint4")}
PIVOT = {"upper": ("joint1_pin", "joint1_wrap", "joint1_side", "palm_up"),
         "lower": ("joint3_pin", "joint3_wrap", "joint3_side", "palm_lo")}
DIST_PIN = {"upper": "joint2_pin", "lower": "joint4_pin"}
PROX_TOP = {"upper": "upper_prox_top", "lower": "lower_prox_top"}
TIP = {"upper": "upper_tip", "lower": "lower_tip"}


def _vec(s):
    return np.array([float(v) for v in s.split()])


def _fmt(v):
    return " ".join(f"{x:.9g}" for x in v)


def _find(root, tag, name):
    for el in root.iter(tag):
        if el.get("name") == name:
            return el
    raise KeyError(f"템플릿에 <{tag} name='{name}'>이 없습니다")


class GripperTemplate:
    def __init__(self, path, layout):
        self.path = path
        self.layout = layout
        with open(path, encoding="utf-8") as f:
            self.text = f.read()
        root = ET.fromstring(self.text)
        self.K0 = self._read_K(root)
        self.off = self._read_offsets(root, self.K0)
        self.r_link = float(_vec(_find(root, "geom", "upper_green_link").get("size"))[0])
        self.q2_max = float(abs(_vec(_find(root, "joint", "joint2").get("range"))).max())

    # ---- 템플릿에서 현재 설계값과 관계식 읽기 ----
    @staticmethod
    def _read_K(root):
        Lp = -_vec(_find(root, "geom", "upper_green_link").get("fromto"))[3]
        Ld = -_vec(_find(root, "geom", "upper_red_link").get("fromto"))[3]
        G = 2 * abs(_vec(_find(root, "body", "upper_link1").get("pos"))[1])
        th = -_vec(_find(root, "joint", "joint1").get("range"))[0]
        return dict(L_p=Lp, L_d=Ld, G=G, th_open=th)

    @staticmethod
    def _read_offsets(root, K):
        half = K["G"] / 2
        side = _vec(_find(root, "site", "joint1_side").get("pos"))[1]
        palm_up = _vec(_find(root, "site", "palm_up").get("pos"))[1]
        palm_hy = _vec(_find(root, "geom", "palm_geom").get("size"))[1]
        prox_top = _vec(_find(root, "site", "upper_prox_top").get("pos"))[0]
        tip = _vec(_find(root, "site", "upper_tip").get("pos"))[0]
        j1 = _find(root, "joint", "joint1")
        return dict(side=half - side, palm_up=half - palm_up, palm_margin=palm_hy - half,
                    prox_top=prox_top + K["L_p"], tip=tip + K["L_d"],
                    springref=float(j1.get("springref")) + K["th_open"])

    # ---- 설계 적용 ----
    def build_xml(self, K, sim_cfg=None, keep_object=False, pad_geoms=None):
        """pad_geoms: [(link body 이름, geom 이름, 꼭짓점, 면)] (coopt.pads.build_pad_geoms)."""
        root = ET.fromstring(self.text)
        o = self.off
        Lp, Ld, G, th = K["L_p"], K["L_d"], K["G"], K["th_open"]
        half = G / 2

        def set_xyz(el, attr, idx, val):
            v = _vec(el.get(attr))
            v[idx] = val
            el.set(attr, _fmt(v))

        for f in FINGERS:
            s = SIGN[f]
            b1, b2 = LINK_BODIES[f]
            g1, g2 = LINK_GEOMS[f]
            set_xyz(_find(root, "body", b1), "pos", 1, s * half)
            _find(root, "geom", g1).set("fromto", _fmt([0, 0, 0, -Lp, 0, 0]))
            set_xyz(_find(root, "site", PROX_TOP[f]), "pos", 0, -Lp + o["prox_top"])
            set_xyz(_find(root, "geom", DIST_PIN[f]), "pos", 0, -Lp)
            set_xyz(_find(root, "body", b2), "pos", 0, -Lp)
            _find(root, "geom", g2).set("fromto", _fmt([0, 0, 0, -Ld, 0, 0]))
            set_xyz(_find(root, "site", TIP[f]), "pos", 0, -Ld + o["tip"])
            pin, wrap, side, pal = PIVOT[f]
            set_xyz(_find(root, "geom", pin), "pos", 1, s * half)
            set_xyz(_find(root, "geom", wrap), "pos", 1, s * half)
            set_xyz(_find(root, "site", side), "pos", 1, s * (half - o["side"]))
            set_xyz(_find(root, "site", pal), "pos", 1, s * (half - o["palm_up"]))
        set_xyz(_find(root, "geom", "palm_geom"), "size", 1, half + o["palm_margin"])

        # proximal 관절 범위·예하중 (upper: 음수 쪽이 벌림, lower: 대칭)
        j1 = _find(root, "joint", "joint1")
        r = _vec(j1.get("range"))
        j1.set("range", _fmt([-th, r[1]]))
        j1.set("springref", f"{-th + o['springref']:.9g}")
        j3 = _find(root, "joint", "joint3")
        r = _vec(j3.get("range"))
        j3.set("range", _fmt([r[0], th]))
        j3.set("springref", f"{th - o['springref']:.9g}")
        for key in root.iter("key"):
            if key.get("name") == "open":
                q = _vec(key.get("qpos"))
                q[0], q[2] = -th, th
                key.set("qpos", _fmt(q))

        if pad_geoms:
            asset = root.find("asset")
            if asset is None:
                asset = ET.Element("asset")
                root.insert(1, asset)
            for body, gname, V, F in pad_geoms:
                ET.SubElement(asset, "mesh", name=f"{gname}_m",
                              vertex=" ".join(f"{x:.7g}" for x in V.ravel()),
                              face=" ".join(str(int(i)) for i in F.ravel()))
                ET.SubElement(_find(root, "body", body), "geom", name=gname, type="mesh",
                              mesh=f"{gname}_m", rgba="0.95 0.75 0.2 1", density="1100")

        if sim_cfg is not None and sim_cfg.get("solreflimit"):
            for f in FINGERS:
                for jn in FINGER_JOINTS[f]:
                    _find(root, "joint", jn).set("solreflimit", _fmt(sim_cfg["solreflimit"]))

        if not keep_object:
            # 바닥은 동역학에서 끔 (책상 조건은 table filter로 따로 검사)
            try:
                floor = _find(root, "geom", "floor")
                floor.set("contype", "0")
                floor.set("conaffinity", "0")
            except KeyError:
                pass
            wb = root.find("worldbody")
            # 가상 책상: mocap body + 얇은 상자. 파지마다 위치·방향을 바꿔 쓰고, 안 쓸 때는 멀리 치움
            # (contype을 실행 중에 바꾸면 body 단위 충돌 필터 때문에 적용되지 않으므로 위치로 끔)
            tb = ET.SubElement(wb, "body", name="table", mocap="true", pos="0 0 -10")
            ET.SubElement(tb, "geom", name="table_geom", type="box", size="0.5 0.5 0.005",
                          friction="0.5 0.005 0.0001", rgba="0.8 0.7 0.6 0.35", group="1")
            obj = _find(root, "body", "object_body")
            idx = list(wb).index(obj)
            wb.remove(obj)
            wb.insert(idx, ET.Comment("__OBJ_BODY__"))
            asset = root.find("asset")
            if asset is None:
                asset = ET.Element("asset")
                root.insert(1, asset)
            asset.append(ET.Comment("__OBJ_ASSET__"))
        return ET.tostring(root, encoding="unicode")

    @staticmethod
    def insert_object(xml, asset_xml, body_xml):
        assert OBJ_ASSET_MARK in xml and OBJ_BODY_MARK in xml
        return xml.replace(OBJ_ASSET_MARK, asset_xml).replace(OBJ_BODY_MARK, body_xml)
