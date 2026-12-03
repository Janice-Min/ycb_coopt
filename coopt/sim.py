"""한 (설계, 물체) 장면에서의 계산: 깊이 탐색 → 책상 검사 → 접촉 예측(기구학) → 동역학 시뮬레이션."""
import mujoco
import numpy as np

from . import geometry as geo
from .gripper import FINGERS, FINGER_JOINTS, LINK_BODIES, LINK_GEOMS, SIGN

KIND_Q = {"env": 1.0, "tip": None, "fail": 0.0}


class Scene:
    def __init__(self, xml, obj, cfg, L_total):
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.cfg = cfg
        self.obj = obj
        m = self.m
        self.key_open = m.key("open").id
        self.obj_body = m.body("object_body").id
        self.obj_qadr = m.jnt_qposadr[m.joint("object_free").id]
        self.obj_dadr = m.jnt_dofadr[m.joint("object_free").id]
        self.obj_geoms = np.where(m.geom_bodyid == self.obj_body)[0]
        self.link_body = {}   # body id → (finger, 0/1)
        self.link_geom = {}   # (finger, 0/1) → geom id
        self.jq = {}          # finger → qpos 주소 2개
        self.jrange = {}
        for f in FINGERS:
            for i in range(2):
                self.link_body[m.body(LINK_BODIES[f][i]).id] = (f, i)
                self.link_geom[(f, i)] = m.geom(LINK_GEOMS[f][i]).id
            js = [m.joint(j).id for j in FINGER_JOINTS[f]]
            self.jq[f] = np.array([m.jnt_qposadr[j] for j in js])
            self.jrange[f] = m.jnt_range[js].copy()
        self.finger_bodies = set(self.link_body)
        palm = m.body("palm").id
        self.palm_pos = None
        self.grip_geoms = [g for g in range(m.ngeom)
                           if m.geom_bodyid[g] in self.finger_bodies | {palm}
                           and (m.geom_contype[g] or m.geom_conaffinity[g])]
        mujoco.mj_resetDataKeyframe(m, self.d, self.key_open)
        mujoco.mj_kinematics(m, self.d)
        self.palm_pos = self.d.xpos[palm].copy()
        self.R_wp = self.d.xmat[palm].reshape(3, 3).copy()
        self.q_open = self.d.qpos.copy()
        # 열린 자세 그리퍼 형상 (palm 좌표) — 책상 검사용
        self.grip_open = []
        for g in self.grip_geoms:
            c = self.R_wp.T @ (self.d.geom_xpos[g] - self.palm_pos)
            R = self.R_wp.T @ self.d.geom_xmat[g].reshape(3, 3)
            extra = float(m.geom_rbound[g])
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:   # 패드 타일: 꼭짓점 (palm 좌표)
                mid = int(m.geom_dataid[g])
                a_, n_ = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                extra = m.mesh_vert[a_:a_ + n_] @ R.T + c
            self.grip_open.append((int(m.geom_type[g]), c, R, m.geom_size[g].copy(), extra))
        # 가상 책상 (mocap 상자). 평소에는 충돌 끄고 멀리 둠.
        self.table_geom = m.geom("table_geom").id
        self.table_mocap = int(m.body_mocapid[m.body("table").id])
        self.table_half = float(m.geom_size[self.table_geom][2])
        tip = self.R_wp.T @ (self.d.site_xpos[m.site("upper_tip").id] - self.palm_pos)
        self.x_tip = float(-tip[0])   # palm에서 손끝까지 (open, x 방향 거리)
        self.tol = cfg["sim"]["penetration_tol_mm"] / 1000
        self.pts = obj["hull_pts"]          # 물체 좌표계 점 (깊이·책상 계산용)
        self.L_total = L_total

    # ---------- 배치 ----------
    def set_object(self, R_pb, p_pb, d=None):
        d = d or self.d
        R_wb = self.R_wp @ R_pb
        d.qpos[self.obj_qadr:self.obj_qadr + 3] = self.palm_pos + self.R_wp @ p_pb
        d.qpos[self.obj_qadr + 3:self.obj_qadr + 7] = geo_mat2quat(R_wb)
        d.qvel[self.obj_dadr:self.obj_dadr + 6] = 0

    def reset_open(self):
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.key_open)
        self._table_off()

    def _table_off(self):
        self.d.mocap_pos[self.table_mocap] = self.palm_pos + np.array([0.0, 0.0, -50.0])

    def _table_on(self, u, h):
        """palm 기준 평면 u·x = h를 윗면으로 하는 책상."""
        u_w = self.R_wp @ u
        self.d.mocap_pos[self.table_mocap] = self.palm_pos + u_w * (h - 0.0005 - self.table_half)
        self.d.mocap_quat[self.table_mocap] = _quat_z_to(u_w)

    # ---------- 충돌 검사 (기구학만) ----------
    def contacts_now(self):
        """반환: (물체를 뚫은 링크 집합, 손가락끼리 뚫음, 물체가 그리퍼(링크/palm)를 뚫음)."""
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        hit, ff, any_obj = set(), False, False
        if d.ncon == 0:
            return hit, ff, any_obj
        dist = d.contact.dist
        geoms = d.contact.geom
        for k in np.where(dist < -self.tol)[0]:
            b1, b2 = m.geom_bodyid[geoms[k, 0]], m.geom_bodyid[geoms[k, 1]]
            if b1 == self.obj_body or b2 == self.obj_body:
                other = b2 if b1 == self.obj_body else b1
                any_obj = True
                if other in self.link_body:
                    hit.add(self.link_body[other])
            elif b1 in self.finger_bodies and b2 in self.finger_bodies:
                if self.link_body[b1][0] != self.link_body[b2][0]:
                    ff = True
        return hit, ff, any_obj

    # ---------- 1) 깊이 탐색 ----------
    def depth_search(self, R_pb, q_b):
        """열린 손에서 물체를 palm 쪽으로 넣으며 처음 뚫리기 직전 깊이(m)."""
        sc = self.cfg["sim"]
        rel = (self.pts - q_b) @ R_pb.T
        reach = self.L_total + np.max(np.linalg.norm(rel, axis=1)) + 0.03
        self.reset_open()
        step = sc["depth_step_mm"] / 1000

        def blocked(dep):
            self.set_object(R_pb, geo.body_origin_in_palm(R_pb, q_b, dep))
            return self.contacts_now()[2]

        if blocked(reach):
            return None
        dep, last_free = reach, reach
        while dep > -0.2:
            dep -= step
            if blocked(dep):
                break
            last_free = dep
        else:
            return last_free
        dep = last_free
        while dep - 0.001 > last_free - step:
            if blocked(dep - 0.001):
                break
            dep -= 0.001
        return dep + sc["depth_backoff_mm"] / 1000

    # ---------- 2) 책상 검사 ----------
    def table_check(self, R_pb, p_pb):
        """물체가 책상에 놓일 수 있는 면들 중 하나로 놓여 있을 때, 열린 그리퍼가 책상을 뚫지 않고
        이 파지 자세로 들어갈 수 있는지.

        반환: 가능한 책상 방향 목록 [(u: palm 기준 책상 위쪽 단위벡터, h: 책상 높이 u·x=h)], 선호 순.
        선호: 중력(-u)이 손가락 평면(x-y) 안에 있을수록 앞 (링크가 받쳐 줌; 관절축 z 방향은 마찰로만 버팀),
              같으면 그 면의 면적이 큰(흔한) 자세. 서로 20도 이상 다른 방향만 남김. 빈 목록 = 불가.
        책상 정보가 없으면 [(None, None)] (책상 없이 기본 중력 방향)."""
        sc = self.cfg["sim"]
        rf = self.obj.get("rest")
        if not sc["table_filter"] or rf is None or len(rf["d"]) == 0:
            return [(None, None)]
        U = -(rf["d"] @ R_pb.T)                 # 책상 위쪽 방향 (palm 좌표), (F,3)
        h = -rf["sigma"] + U @ p_pb             # 그 방향으로 물체의 가장 낮은 점 = 책상 높이
        ok = U[:, 0] >= -0.1                    # palm 뒤(팔 쪽)가 책상 아래를 향하면 불가
        ok &= self._grip_min_support(U) >= h + sc["table_clearance_mm"] / 1000
        idx = np.where(ok)[0]
        if len(idx) == 0:
            return []
        key = np.round(np.abs(U[idx, 2]), 1) - 1e-3 * rf["w"][idx]
        out = []
        for k in idx[np.argsort(key, kind="stable")]:
            if all(np.dot(U[k], u) < np.cos(np.radians(20)) for u, _ in out):
                out.append((U[k].copy(), float(h[k])))
            if len(out) >= int(sc.get("hold_dirs_max", 2)):
                break
        return out

    def _grip_min_support(self, U):
        best = np.full(len(U), np.inf)
        for t, c, R, s, rb in self.grip_open:
            cu = U @ c
            if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                v = cu - np.abs(U @ R[:, 2]) * s[1] - s[0]
            elif t == mujoco.mjtGeom.mjGEOM_BOX:
                v = cu - np.abs(U @ R) @ s[:3]
            elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
                az = np.abs(U @ R[:, 2])
                v = cu - az * s[1] - s[0] * np.sqrt(np.clip(1 - az * az, 0, None))
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                v = cu - s[0]
            elif t == mujoco.mjtGeom.mjGEOM_MESH:
                v = (U @ rb.T).min(axis=1)
            else:
                v = cu - rb
            best = np.minimum(best, v)
        return best

    # ---------- 3) 접촉 예측 (기구학 닫힘) ----------
    def free_path(self):
        """물체 없이 닫을 때 upper 손가락 (q1, q2) 경로 (약 1도 간격)."""
        m, d = self.m, self.d
        sc = self.cfg["sim"]
        self.reset_open()
        d.qpos[self.obj_qadr:self.obj_qadr + 3] = self.palm_pos + [-5.0, 0, 0]
        m.opt.gravity[:] = 0
        qa = self.jq["upper"]
        path = [d.qpos[qa].copy()]
        while d.time < sc["ramp"] + sc["settle"]:
            d.ctrl[0] = sc["F_pull"] * min(1.0, d.time / sc["ramp"])
            mujoco.mj_step(m, d)
            q = d.qpos[qa].copy()
            if np.linalg.norm(q - path[-1]) >= np.radians(1.0):
                path.append(q)
        return np.array(path)

    def predict(self, R_pb, p_pb, path):
        """준정적 닫힘: 자유 경로를 따라가다 링크가 닿으면 underactuated 규칙으로 나머지 관절 진행.

        - proximal이 먼저 닿으면: q1 고정, distal만 더 굽힘
        - distal이 먼저 닿으면: proximal을 더 돌리며 distal은 물체를 뚫지 않을 만큼 폄
        - 손가락끼리 막히면(나란한 배치) 그 자리에서 멈춤
        """
        pc = self.cfg["plan"]
        step = np.radians(pc["step_deg"])
        self.reset_open()
        self.set_object(R_pb, p_pb)
        d = self.d
        st = {}
        for f in FINGERS:
            st[f] = dict(mode="path", i=0, q=SIGN[f] * path[0], end="")
            d.qpos[self.jq[f]] = st[f]["q"]

        def try_q(f, q):
            old = d.qpos[self.jq[f]].copy()
            d.qpos[self.jq[f]] = q
            hit, ff, _ = self.contacts_now()
            mine = {i for (ff_, i) in hit if ff_ == f}
            if ff or mine:
                d.qpos[self.jq[f]] = old
                return False, ("ff" if ff else ("prox" if 0 in mine else "dist"))
            return True, None

        for _ in range(2000):
            active = [f for f in FINGERS if st[f]["mode"] != "done"]
            if not active:
                break
            for f in active:
                s, sg = st[f], SIGN[f]
                lo1, hi1 = sorted(self.jrange[f][0])
                lo2, hi2 = sorted(self.jrange[f][1])
                if s["mode"] == "path":
                    if s["i"] >= len(path) - 1:
                        s.update(mode="done", end="path_end")
                        continue
                    qn = sg * path[s["i"] + 1]
                    ok, why = try_q(f, qn)
                    if ok:
                        s["i"] += 1
                        s["q"] = qn
                    elif why == "ff":
                        s.update(mode="done", end="finger_block")
                    elif why == "prox":
                        s["mode"] = "distal"
                    elif pc.get("roll", False):
                        s["mode"] = "roll"
                    else:   # distal이 먼저 닿으면 그 손가락은 거기서 멈춤 (동역학 결과와 맞음)
                        s.update(mode="done", end="distal_first")
                elif s["mode"] == "distal":
                    qn = s["q"] + np.array([0.0, sg * step])
                    if not lo2 <= qn[1] <= hi2:
                        s.update(mode="done", end="q2_limit")
                        continue
                    ok, why = try_q(f, qn)
                    if ok:
                        s["q"] = qn
                    else:
                        s.update(mode="done", end=f"distal_{why}")
                elif s["mode"] == "roll":
                    q1 = s["q"][0] + sg * step
                    if not lo1 <= q1 <= hi1:
                        s.update(mode="done", end="q1_limit")
                        continue
                    q2 = s["q"][1]
                    while True:
                        ok, why = try_q(f, np.array([q1, q2]))
                        if ok:
                            s["q"] = np.array([q1, q2])
                            break
                        if why == "dist" and abs(q2) > step:
                            q2 -= sg * step
                            continue
                        s.update(mode="done", end=f"roll_{why}")
                        break
        for f in FINGERS:
            d.qpos[self.jq[f]] = st[f]["q"]
        mujoco.mj_kinematics(self.m, d)
        contacts, touched = self._contacts_by_distance()
        kind = classify(touched)
        com_p = R_pb @ self.obj["com"] + p_pb
        rho = np.max(np.linalg.norm(self.pts @ R_pb.T + p_pb - com_p, axis=1))
        eps = 0.0 if kind == "fail" else geo.epsilon_quality(
            contacts, com_p, pc["mu"], rho, pc["cone_edges"], pc.get("max_contacts", 6))
        return dict(kind=kind, eps=eps, touched=sorted(f"{f[0]}{i+1}" for f, i in touched),
                    q={f: st[f]["q"].tolist() for f in FINGERS},
                    ends={f: st[f]["end"] for f in FINGERS},
                    contacts=[(np.round(p * 1000, 1).tolist(), np.round(nv, 3).tolist()) for p, nv in contacts])

    def _contacts_by_distance(self):
        """링크(패드 포함)-물체 근접 접촉 (거리 < contact_tol). 반환 [(점, 물체를 미는 방향)] (palm 좌표).
        물체 geom margin을 잠깐 contact_tol로 키워 mj_collision이 가까운 쌍도 내도록 한다."""
        m, d = self.m, self.d
        tolc = self.cfg["sim"]["contact_tol_mm"] / 1000
        old = m.geom_margin[self.obj_geoms].copy()
        m.geom_margin[self.obj_geoms] = tolc
        try:
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            contacts, touched = [], set()
            for k in range(d.ncon):
                b1 = m.geom_bodyid[d.contact.geom[k, 0]]
                b2 = m.geom_bodyid[d.contact.geom[k, 1]]
                if self.obj_body not in (b1, b2):
                    continue
                other = b1 if b2 == self.obj_body else b2
                if other not in self.link_body:
                    continue
                nrm = d.contact.frame[k, :3].copy()     # geom1 → geom2
                f_obj = nrm if b2 == self.obj_body else -nrm
                contacts.append((self.R_wp.T @ (d.contact.pos[k] - self.palm_pos), self.R_wp.T @ f_obj))
                touched.add(self.link_body[other])
            return contacts, touched
        finally:
            m.geom_margin[self.obj_geoms] = old

    # ---------- 4) 동역학 시뮬레이션 ----------
    def simulate(self, R_pb, p_pb, table, viewer=None, realtime=False):
        """table = (u, h): 물체가 책상(palm 기준 u·x = h)에 놓인 채 중력(-u)을 받으며 닫고,
        책상을 치워(=들어 올림) 유지되는지 본다. table = (None, None)이면 책상 없이 기본 중력 방향."""
        m, d, sc = self.m, self.d, self.cfg["sim"]
        u, h = table
        if u is None:
            g_palm = -np.asarray(sc["default_gravity_palm"], float)
            g_palm = -g_palm / np.linalg.norm(g_palm)
        else:
            g_palm = -np.asarray(u, float)
        self.reset_open()
        self.set_object(R_pb, p_pb)
        use_table = u is not None and sc.get("closing_support", "table") == "table"
        if use_table:
            self._table_on(u, h)
        g_w = self.R_wp @ g_palm * sc["hold_g"]
        m.opt.gravity[:] = g_w if use_table else 0.0
        mujoco.mj_forward(m, d)
        q_init = d.xquat[self.obj_body].copy()

        def step():
            mujoco.mj_step(m, d)
            if viewer is not None:
                viewer.sync()
                if realtime:
                    import time
                    time.sleep(m.opt.timestep)

        try:
            t_close = sc["ramp"] + sc["settle"]
            while d.time < t_close:
                d.ctrl[0] = sc["F_pull"] * min(1.0, d.time / sc["ramp"])
                step()
            touched, ff = set(), False
            for k in range(d.ncon):
                b1, b2 = m.geom_bodyid[d.contact.geom[k, 0]], m.geom_bodyid[d.contact.geom[k, 1]]
                if self.obj_body in (b1, b2):
                    other = b2 if b1 == self.obj_body else b1
                    if other in self.link_body:
                        touched.add(self.link_body[other])
                elif b1 in self.finger_bodies and b2 in self.finger_bodies \
                        and self.link_body[b1][0] != self.link_body[b2][0]:
                    ff = True
            kind = classify(touched)
            overshoot = 0.0
            for f in FINGERS:
                for i in range(2):
                    q = d.qpos[self.jq[f][i]]
                    lo, hi = self.jrange[f][i]
                    overshoot = max(overshoot, lo - q, q - hi)
            roll_close = roll_about_x(self.R_wp, q_init, d.xquat[self.obj_body])
            res = dict(kind=kind, q=0.0, reason="", roll_close_deg=round(roll_close, 2),
                       overshoot_deg=round(float(np.degrees(max(0.0, overshoot))), 2),
                       touched=sorted(f"{f[0]}{i+1}" for f, i in touched),
                       g_palm=np.round(g_palm, 3).tolist())
            if kind == "fail":
                sides = {f for f, _ in touched}
                res["reason"] = "finger_block" if ff and len(sides) < 2 else ("one_side" if sides else "no_contact")
                return res
            # 들어 올림: 책상 치우고 중력 유지
            self._table_off()
            p0 = d.xpos[self.obj_body].copy()
            q0 = d.xquat[self.obj_body].copy()
            t0 = d.time
            max_disp, max_rot = 0.0, 0.0
            while d.time < t0 + sc["hold_time"]:
                if not use_table:
                    m.opt.gravity[:] = g_w * min(1.0, (d.time - t0) / max(sc["hold_ramp"], 1e-6))
                d.ctrl[0] = sc["F_pull"]
                step()
                max_disp = max(max_disp, float(np.linalg.norm(d.xpos[self.obj_body] - p0)))
                max_rot = max(max_rot, quat_angle_deg(q0, d.xquat[self.obj_body]))
                if max_disp > 3 * sc["slip_mm"] / 1000:
                    break
            res.update(hold_disp_mm=round(max_disp * 1000, 2), hold_rot_deg=round(max_rot, 2))
            if max_disp <= sc["slip_mm"] / 1000 and max_rot <= sc["rot_deg"]:
                res["q"] = 1.0 if kind == "env" else self.cfg["score"]["w_tip"]
            else:
                roll = abs(roll_about_x(self.R_wp, q0, d.xquat[self.obj_body]))
                res["reason"] = "slip" if max_disp > sc["slip_mm"] / 1000 else \
                    ("roll" if roll > 0.7 * max_rot else "rot")
            return res
        finally:
            self._table_off()
            m.opt.gravity[:] = 0


def _quat_z_to(v):
    v = v / np.linalg.norm(v)
    z = np.array([0.0, 0, 1])
    c = float(np.dot(z, v))
    if c < -0.999999:
        return np.array([0.0, 1, 0, 0])
    ax = np.cross(z, v)
    q = np.r_[1 + c, ax]
    return q / np.linalg.norm(q)


def classify(touched):
    if len(touched) == 4:
        return "env"
    sides = {f for f, _ in touched}
    return "tip" if len(sides) == 2 else "fail"


def geo_mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def quat_angle_deg(q1, q2):
    return float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(q1, q2)))))))


def roll_about_x(R_wp, q_ref, q):
    """palm x축 둘레 회전 (deg)."""
    qi = np.array([q_ref[0], -q_ref[1], -q_ref[2], -q_ref[3]])
    qr = np.zeros(4)
    mujoco.mju_mulQuat(qr, q, qi)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, qr)
    R = R_wp.T @ R.reshape(3, 3) @ R_wp
    return float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))
