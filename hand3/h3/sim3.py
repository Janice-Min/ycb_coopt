"""(설계, 물체) 장면 하나에서의 계산 — 손은 world에 고정, 물체·책상·중력을 손 좌표로 돌려 놓는다 (v1/v2와 같은 방식).

  1) 깊이 탐색: 열린 손(관절 0)에 물체를 손 z축(접근 방향)으로 넣으며, 손이 물체나 책상을 처음 뚫기 직전 깊이
  2) 닫기: 물체는 책상 위(중력 = 책상 아래쪽), 두 구동기를 같은 램프로 끝까지 당김 (구동 방식은 고정)
  3) 들기: 책상을 치우고 hold_time 동안 유지 → 미끄러짐·회전으로 성공 판정
  4) 외란: 들어 올린 상태에서 손 좌표 ±x, ±y, ±z 6방향으로 물체에 힘을 0 → F_max 램프.
     방향마다 같은 상태에서 다시 시작하고, 물체가 밀린 순간의 힘 / F_max = 그 방향 견딤 비율.
"""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .design import FINGERS, LINK_BODIES

DIRS6 = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)


def quat_z_to(v):
    v = v / np.linalg.norm(v)
    c = float(v[2])
    if c < -0.999999:
        return np.array([0.0, 1, 0, 0])
    q = np.r_[1 + c, -v[1], v[0], 0.0]   # z x v = (-v_y, v_x, 0)
    return q / np.linalg.norm(q)


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def quat_angle_deg(q1, q2):
    return float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(q1, q2)))))))


def scene_xml(hand_xml, obj, cfg):
    oc, sc = cfg["object"], cfg["sim"]
    root = ET.fromstring(hand_xml)
    a_xml, b_xml = obj.snippet(oc["mass"], oc["friction"], condim=int(oc.get("condim", 3)))
    asset = ET.SubElement(root, "asset")
    for el in ET.fromstring(f"<a>{a_xml}</a>"):
        asset.append(el)
    wb = root.find("worldbody")
    wb.append(ET.fromstring(b_xml))
    tb = ET.SubElement(wb, "body", name="table", mocap="true", pos="0 0 -50")
    ET.SubElement(tb, "geom", name="table_geom", type="box", size="0.5 0.5 0.005", priority="2",
                  friction=f"{sc['table_friction']:g} 0.005 0.0001", rgba="0.8 0.7 0.6 0.4")
    if sc.get("timestep"):
        root.find("option").set("timestep", f"{float(sc['timestep']):g}")
    return ET.tostring(root, encoding="unicode")


class HandScene:
    def __init__(self, hand_xml, obj, cfg):
        self.cfg, self.obj = cfg, obj
        self.xml = scene_xml(hand_xml, obj, cfg)
        m = self.m = mujoco.MjModel.from_xml_string(self.xml)
        self.d = mujoco.MjData(m)
        self.key_open = m.key("open").id if m.nkey else None
        self.obj_body = m.body("object_body").id
        self.oq = int(m.jnt_qposadr[m.joint("object_free").id])
        self.ov = int(m.jnt_dofadr[m.joint("object_free").id])
        self.obj_geoms = np.where(m.geom_bodyid == self.obj_body)[0]
        palm = m.body("palm").id
        has_base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand_base") >= 0
        self.hand_base = m.body("hand_base").id if has_base else None
        hand_root = self.hand_base if has_base else palm      # 보기 장면에서는 손 body들이 hand_base 아래에 있음
        coll = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        self.is_hand = (m.body_rootid[m.geom_bodyid] == hand_root) & coll
        self.is_obj = m.geom_bodyid == self.obj_body
        self.table_geom = m.geom("table_geom").id
        self.table_mocap = int(m.body_mocapid[m.body("table").id])
        self.table_half = float(m.geom_size[self.table_geom][2])
        self.link_of = {}
        for f in FINGERS:
            for i, b in enumerate(LINK_BODIES[f]):
                self.link_of[m.body(b).id] = f"{f}{i + 1}"
        self.palm_bodies = {palm} | {m.body(f"{f}_mount").id for f in FINGERS}
        self.finger_geoms = {f: [m.geom(f"{b}_link").id for b in LINK_BODIES[f]] for f in FINGERS}
        self.ctrl_hi = m.actuator_ctrlrange[:, 1].copy()
        self.mass0 = float(m.body_mass[self.obj_body])
        self.inertia0 = m.body_inertia[self.obj_body].copy()
        self.fric0 = m.geom_friction[self.obj_geoms].copy()
        self.stat0 = (m.stat.center.copy(), float(m.stat.extent))   # 보기용 장면 크기 (mj_setConst가 다시 계산하므로 되돌림)
        self.tol = cfg["sim"]["penetration_tol_mm"] / 1000
        # 손 자세 (보기용). 평가에서는 None = 손 좌표가 곧 world.
        # 보기에서는 손 body들을 'hand_base'로 묶어 돌려서 책상이 world 바닥, 중력이 -Z가 되게 한다.
        self.Rw = self.pw = None
        self.reset()
        mujoco.mj_kinematics(m, self.d)
        tips = [self.d.site_xpos[m.site(f"{f}_tip").id] for f in FINGERS]
        self.reach = float(max(t[2] for t in tips)) + 0.03           # 열린 손 끝 높이 + 여유

    # ------------------------------------------------------------ 배치
    def reset(self):
        if self.key_open is not None:
            mujoco.mj_resetDataKeyframe(self.m, self.d, self.key_open)
        else:
            mujoco.mj_resetData(self.m, self.d)
        self.table_off()

    def set_hand_pose(self, Rw, pw):
        """손 좌표 -> world 변환 (회전 Rw, 위치 pw). 'hand_base' body가 있는 장면에서만 (보기용)."""
        if self.hand_base is None:
            raise RuntimeError("hand_base가 없는 장면 — viewing.make_world_scene으로 만들 것")
        self.Rw, self.pw = np.asarray(Rw, float), np.asarray(pw, float)
        self.m.body_pos[self.hand_base] = self.pw
        self.m.body_quat[self.hand_base] = mat2quat(self.Rw)

    def to_world(self, p):
        return p if self.Rw is None else self.Rw @ p + self.pw

    def _wv(self, v):
        return v if self.Rw is None else self.Rw @ v

    def place(self, R, p):
        d = self.d
        d.qpos[self.oq:self.oq + 3] = self.to_world(p)
        d.qpos[self.oq + 3:self.oq + 7] = mat2quat(R if self.Rw is None else self.Rw @ R)
        d.qvel[self.ov:self.ov + 6] = 0

    def table_for(self, R, p, down):
        """물체가 '아래' 방향 down(물체 좌표)으로 책상에 닿아 있을 때 책상 (u: 위쪽, h: 윗면 u·x = h), 손 좌표."""
        u = -(R @ down)
        sigma = float(np.max(self.obj.hull_pts @ down))
        return u, float(u @ p - sigma)

    def table_on(self, u, h):
        self.d.mocap_pos[self.table_mocap] = self.to_world(u * (h - 0.0005 - self.table_half))
        self.d.mocap_quat[self.table_mocap] = quat_z_to(self._wv(u))

    def table_off(self):
        self.d.mocap_pos[self.table_mocap] = [0.0, 0.0, -50.0]

    # ------------------------------------------------------------ 기구학 검사
    def penetration(self):
        """(손-물체 뚫림, 손-책상 뚫림) — 열린 손, 현재 배치."""
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        if d.ncon == 0:
            return False, False
        deep = d.contact.dist < -self.tol
        if not np.any(deep):
            return False, False
        g = d.contact.geom[deep]
        h1, h2 = self.is_hand[g[:, 0]], self.is_hand[g[:, 1]]
        ho = np.any((h1 & self.is_obj[g[:, 1]]) | (h2 & self.is_obj[g[:, 0]]))
        ht = np.any((h1 & (g[:, 1] == self.table_geom)) | (h2 & (g[:, 0] == self.table_geom)))
        return bool(ho), bool(ht)

    def depth_search(self, R, q_b, xy, down):
        """물체 점 q_b(물체 좌표)를 손 점 (xy, t)에 두고 t를 줄여 가며(= palm 쪽으로) 처음 막히기 직전 t.
        반환 (t, 막은 것 'object'/'table') 또는 (None, 이유)."""
        sc = self.cfg["sim"]
        self.reset()

        def blocked(t):
            p = np.array([xy[0], xy[1], t]) - R @ q_b
            self.place(R, p)
            self.table_on(*self.table_for(R, p, down))
            ho, ht = self.penetration()
            return "object" if ho else ("table" if ht else "")

        t = self.reach + float(np.max(np.linalg.norm(self.obj.hull_pts - q_b, axis=1)))
        why = blocked(t)
        if why:
            return None, f"blocked_far_{why}"
        step = sc["depth_step_mm"] / 1000
        last = t
        while t > -0.05:
            t -= step
            why = blocked(t)
            if why:
                break
            last = t
        t = last
        while t - 0.001 > last - step:
            w = blocked(t - 0.001)
            if w:
                why = w
                break
            t -= 0.001
        return t + sc["depth_backoff_mm"] / 1000, why

    # ------------------------------------------------------------ 동역학
    def _set_physics(self, mu, mass):
        m = self.m
        m.body_mass[self.obj_body] = mass
        m.body_inertia[self.obj_body] = self.inertia0 * (mass / self.mass0)
        m.geom_friction[self.obj_geoms, 0] = mu
        mujoco.mj_setConst(m, self.d)
        self._keep_stat()

    def _restore_physics(self):
        m = self.m
        m.body_mass[self.obj_body] = self.mass0
        m.body_inertia[self.obj_body] = self.inertia0
        m.geom_friction[self.obj_geoms] = self.fric0
        mujoco.mj_setConst(m, self.d)
        self._keep_stat()

    def _keep_stat(self):
        """mj_setConst는 책상(mocap)이 멀리 치워진 위치까지 넣어 장면 크기를 다시 잡는다 → 카메라 근평면이 1 m까지
        밀려 손이 안 보임. 보기에만 쓰는 center·extent만 컴파일 값으로 되돌린다 (물리 결과와 무관)."""
        self.m.stat.center[:] = self.stat0[0]
        self.m.stat.extent = self.stat0[1]

    def touched(self):
        m, d = self.m, self.d
        out = set()
        for k in range(d.ncon):
            b1 = m.geom_bodyid[d.contact.geom[k, 0]]
            b2 = m.geom_bodyid[d.contact.geom[k, 1]]
            if self.obj_body not in (b1, b2):
                continue
            o = b2 if b1 == self.obj_body else b1
            if o in self.link_of:
                out.add(self.link_of[o])
            elif o in self.palm_bodies:
                out.add("palm")
        return out

    def finger_dist(self):
        """손가락마다 링크와 물체 사이 최소 거리 (m, 50 mm에서 자름)."""
        m, d = self.m, self.d
        out = {}
        ft = np.zeros(6)
        for f, gs in self.finger_geoms.items():
            out[f] = min(mujoco.mj_geomDistance(m, d, int(g1), int(g2), 0.05, ft)
                         for g1 in gs for g2 in self.obj_geoms)
        return out

    def _shape(self, dist, hold_frac, n_fing):
        """실패 시행의 부분 점수 [0,1]: 손가락이 물체에 가까울수록 + (두 손가락 이상 닿았을 때) 오래 버틸수록."""
        prox = float(np.mean([np.exp(-max(v, 0.0) / 0.01) for v in dist.values()]))
        return 0.5 * prox + 0.5 * hold_frac * (n_fing >= 2)

    def simulate(self, R, p, table, mu, mass, disturb=True, on_step=None):
        """table = (u, h). 반환 dict(success, robust, reason, ...)."""
        m, d, sc = self.m, self.d, self.cfg["sim"]
        u, h = table
        self._set_physics(mu, mass)
        try:
            self.reset()
            self.place(R, p)
            self.table_on(u, h)
            m.opt.gravity[:] = self._wv(-np.asarray(u)) * sc["gravity"]
            mujoco.mj_forward(m, d)
            p_init = d.xpos[self.obj_body].copy()
            ramp, t_close = sc["ramp"], sc["ramp"] + sc["settle"]
            push = sc["push_abort_mm"] / 1000
            n = 0
            while d.time < t_close:
                d.ctrl[:] = self.ctrl_hi * min(1.0, d.time / ramp)
                mujoco.mj_step(m, d)
                if on_step:
                    on_step(d, "close")
                n += 1
                if n % 40 == 0 and np.linalg.norm(d.xpos[self.obj_body] - p_init) > push:
                    dist = self.finger_dist()
                    return dict(success=0, robust=0.0, reason="pushed", touched=sorted(self.touched()),
                                shape=round(self._shape(dist, 0.0, 0), 4))
            touched = self.touched()
            dist = self.finger_dist()
            res = dict(touched=sorted(touched), push_mm=round(float(np.linalg.norm(d.xpos[self.obj_body] - p_init)) * 1000, 1),
                       stroke_mm=[round(float(x) * 1000, 1) for x in d.qpos[[m.jnt_qposadr[m.actuator_trnid[a, 0]]
                                                                            for a in range(m.nu)]]])
            fingers = {t[:-1] for t in touched if t != "palm"}
            res["dist_mm"] = {f: round(v * 1000, 1) for f, v in dist.items()}
            # 들기
            self.table_off()
            p0, q0 = d.xpos[self.obj_body].copy(), d.xquat[self.obj_body].copy()
            t0 = d.time
            dmax = rmax = 0.0
            slip, rot = sc["slip_mm"] / 1000, sc["rot_deg"]
            t_fail = None
            while d.time < t0 + sc["hold_time"]:
                mujoco.mj_step(m, d)
                if on_step:
                    on_step(d, "hold")
                dmax = max(dmax, float(np.linalg.norm(d.xpos[self.obj_body] - p0)))
                rmax = max(rmax, quat_angle_deg(q0, d.xquat[self.obj_body]))
                if t_fail is None and (dmax > slip or rmax > rot):
                    t_fail = d.time
                if dmax > 3 * slip:
                    break
            res.update(hold_disp_mm=round(dmax * 1000, 2), hold_rot_deg=round(rmax, 2))
            if t_fail is not None:
                hf = min(1.0, (t_fail - t0) / sc["hold_time"])
                res.update(success=0, robust=0.0, hold_frac=round(hf, 3),
                           reason=("no_grip" if len(fingers) < 2 else ("slip" if dmax > slip else "rot")),
                           shape=round(self._shape(dist, hf, len(fingers)), 4))
                return res
            res.update(success=1, reason="", shape=1.0)
            res["robust"], res["robust_dirs"] = (self.disturb(on_step) if disturb else (0.0, []))
            return res
        finally:
            d.xfrc_applied[:] = 0
            self.table_off()
            m.opt.gravity[:] = 0
            self._restore_physics()

    def disturb(self, on_step=None):
        """들어 올린 상태에서 6방향 힘 램프 → (견딤 비율 집계, 방향별 비율)."""
        m, d = self.m, self.d
        dc = self.cfg["disturb"]
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        buf = np.zeros(mujoco.mj_stateSize(m, spec))
        mujoco.mj_getState(m, d, buf, spec)
        p0, q0 = d.xpos[self.obj_body].copy(), d.xquat[self.obj_body].copy()
        Fmax, T = float(dc["F_max"]), float(dc["ramp_s"])
        dl, rl = dc["slip_mm"] / 1000, dc["rot_deg"]
        ratios = []
        for e in DIRS6:
            mujoco.mj_setState(m, d, buf, spec)
            t0 = d.time
            r = 1.0
            while d.time < t0 + T:
                F = Fmax * (d.time - t0) / T
                d.xfrc_applied[self.obj_body, :3] = F * self._wv(e)
                mujoco.mj_step(m, d)
                if on_step:
                    on_step(d, f"disturb{'+-'[int(e.sum() < 0)]}{'xyz'[int(np.argmax(np.abs(e)))]}")
                if (np.linalg.norm(d.xpos[self.obj_body] - p0) > dl
                        or quat_angle_deg(q0, d.xquat[self.obj_body]) > rl):
                    r = F / Fmax
                    break
            ratios.append(round(float(r), 4))
        d.xfrc_applied[:] = 0
        mujoco.mj_setState(m, d, buf, spec)
        agg = min(ratios) if dc.get("aggregate", "mean") == "min" else float(np.mean(ratios))
        return float(agg), ratios
