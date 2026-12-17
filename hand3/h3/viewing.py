"""보기·녹화: 손 좌표에 고정된 장면을 '책상 위쪽이 화면 위'가 되도록 찍는다.
화면 없는 Linux에서는 MUJOCO_GL=egl 로 실행."""
import xml.etree.ElementTree as ET

import numpy as np
import mujoco

from .sim3 import HandScene, mat2quat


def add_camera(xml):
    return xml.replace("</worldbody>", '<camera name="view" pos="0 0 0" mode="fixed" fovy="40"/></worldbody>', 1)


def aim_camera(m, u, target, view_dir, dist=0.62, elev_deg=22.0):
    """고정 카메라 'view'를 u(책상 위쪽)가 화면 위가 되게 놓음. view_dir: 바라보는 방향 (u와 수직으로 맞춤)."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    v = np.asarray(view_dir, float)
    v = v - (v @ u) * u
    v /= np.linalg.norm(v)
    v = np.cos(np.radians(elev_deg)) * v - np.sin(np.radians(elev_deg)) * u     # 위에서 내려다봄
    y = u - (u @ v) * v
    y /= np.linalg.norm(y)
    z = -v
    cid = m.camera("view").id
    m.cam_pos[cid] = np.asarray(target) - dist * v
    m.cam_quat[cid] = mat2quat(np.c_[np.cross(y, z), y, z])
    return cid


class Recorder:
    def __init__(self, scene, size=(480, 640), fps=30):
        self.sc, self.fps = scene, fps
        self.r = mujoco.Renderer(scene.m, size[0], size[1])
        self.frames, self.tags, self._next = [], [], 0.0
        self.opt = mujoco.MjvOption()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = True

    def aim(self, u, target, view_dir, dist=0.62):
        aim_camera(self.sc.m, u, target, view_dir, dist)

    def snap(self, d, tag=""):
        self.r.update_scene(d, camera="view", scene_option=self.opt)
        self.frames.append(self.r.render().copy())
        self.tags.append(tag)

    def on_step(self, d, phase):
        if d.time + 1e-9 >= self._next:
            self.snap(d, phase)
            self._next = d.time + 1.0 / self.fps


def make_view_scene(hand_xml, obj, cfg):
    sc = HandScene(add_camera(hand_xml), obj, cfg)
    sc.m.geom_rgba[sc.table_geom] = [0.72, 0.62, 0.5, 0.9]
    return sc


def wrap_hand(hand_xml):
    """손 XML의 worldbody 아래 body들(palm, 풀리, 캐리지)을 'hand_base' 하나로 묶음 — 통째로 돌리기 위해."""
    root = ET.fromstring(hand_xml)
    wb = root.find("worldbody")
    bodies = [el for el in wb if el.tag == "body"]
    base = ET.Element("body", name="hand_base", pos="0 0 0")
    for b in bodies:
        wb.remove(b)
        base.append(b)
    wb.append(base)
    return ET.tostring(root, encoding="unicode")


def make_world_scene(hand_xml, obj, cfg):
    """보기용 장면: 후보마다 set_hand_pose로 손을 돌려 책상 = world 바닥(z = 0), 중력 = -Z."""
    sc = HandScene(wrap_hand(hand_xml), obj, cfg)
    sc.m.geom_rgba[sc.table_geom] = [0.72, 0.62, 0.5, 1.0]
    return sc


def world_pose_for(u, h, p):
    """손 좌표의 책상 (u, h)와 물체 위치 p -> (Rw, pw): 책상 위쪽 u가 +Z, 책상 윗면이 z = 0, 물체가 z축 위."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(u, z), float(u @ z)
    if np.linalg.norm(v) < 1e-9:
        Rw = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = v / np.linalg.norm(v)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        a = np.arctan2(np.linalg.norm(v), c)
        Rw = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    q = Rw @ np.asarray(p, float)
    return Rw, np.array([-q[0], -q[1], -h])
