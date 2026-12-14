"""시뮬레이션 보기·녹화 공용 도구 (view_run.py).

카메라: 손가락이 굽는 평면을 항상 정면(관절축 방향)에서 봄. 중력의 평면 안 성분이 있으면 그 반대가 화면 위,
        없으면 palm이 위. 반투명 책상이 앞을 가리지 않게 책상 반대쪽에 둠. 물체 + 열린 그리퍼가 다 들어오게.
Scene.simulate(viewer=...)는 매 step viewer.sync()만 부르므로, 그 자리에 녹화기(FrameSink)나
화면 갱신기(ViewerSink)를 넣는다.
"""
import os
import time

import mujoco
import numpy as np

CAM = "rec_cam"


def add_camera(xml):
    """녹화용 카메라 + 밝은 배경 (물리에는 영향 없음)."""
    xml = xml.replace("<worldbody>", f'<worldbody><camera name="{CAM}" pos="0 0 1" />', 1)
    if "<asset>" in xml:
        xml = xml.replace("<asset>", '<asset><texture type="skybox" builtin="gradient" rgb1="0.96 0.96 0.97" '
                                     'rgb2="0.78 0.80 0.84" width="64" height="64" />', 1)
    return xml


def set_offscreen(sc, w, h):
    sc.m.vis.global_.offwidth = max(int(sc.m.vis.global_.offwidth), w)
    sc.m.vis.global_.offheight = max(int(sc.m.vis.global_.offheight), h)


def aim_camera(sc, R_pb, p_pb, g_palm, aspect, fovy=40.0, margin=1.35):
    """반환 (카메라 id, 중력 방향 설명)."""
    m = sc.m
    cid = m.camera(CAM).id
    g = sc.R_wp @ np.asarray(g_palm, float)
    g /= np.linalg.norm(g)
    nrm = sc.R_wp[:, 2]
    gz = float(g @ nrm)
    v = -nrm if gz > 0.05 else nrm
    g_in = g - gz * nrm
    up = -g_in / np.linalg.norm(g_in) if np.linalg.norm(g_in) > 0.3 else sc.R_wp[:, 0]
    up = up - v * (up @ v)
    up /= np.linalg.norm(up)
    x = np.cross(up, v)
    R_cam = np.column_stack([x, up, v])
    into = float(np.degrees(np.arcsin(np.clip(-(g @ v), -1, 1))))
    if abs(into) < 15:
        gnote = "gravity: down (in finger plane)"
    elif abs(into) > 75:
        gnote = "gravity: into screen (along joint axis)"
    else:
        gnote = f"gravity: down + {abs(into):.0f} deg into screen"
    pts = [sc.palm_pos + sc.R_wp @ p_pb + sc.pts @ (sc.R_wp @ R_pb).T]
    for gtype, c, R, size, extra in sc.grip_open:
        q = [c]
        if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
            q += [c + R[:, 2] * size[1], c - R[:, 2] * size[1]]
        if isinstance(extra, np.ndarray):
            q += list(extra)
        pts.append(sc.palm_pos + np.asarray(q) @ sc.R_wp.T)
    pts = np.vstack(pts)
    c0 = pts.mean(axis=0)
    rel = pts - c0
    px, py, pz = rel @ x, rel @ up, rel @ v
    hx, hy = (px.max() - px.min()) / 2, (py.max() - py.min()) / 2
    target = c0 + x * (px.max() + px.min()) / 2 + up * (py.max() + py.min()) / 2
    dist = max(hy, hx / aspect) * margin / np.tan(np.radians(fovy) / 2) + pz.max()
    m.cam_pos[cid] = target + v * dist
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R_cam.ravel())
    m.cam_quat[cid] = quat
    m.cam_fovy[cid] = fovy
    m.vis.headlight.ambient[:] = 0.35
    m.vis.headlight.diffuse[:] = 0.55
    fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if fid >= 0:
        m.geom_rgba[fid, 3] = 1.0 if m.cam_pos[cid][2] > 0.02 else 0.0
    return cid, gnote


def vis_option(forces=False):
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = bool(forces)
    return opt


class FrameSink:
    """sync()마다 일정 간격으로 한 장씩 렌더 (화면 없이 녹화)."""

    def __init__(self, sc, w, h, fps, slowmo, opt):
        self.sc, self.opt = sc, opt
        self.r = mujoco.Renderer(sc.m, h, w)
        self.dt = 1.0 / (fps * slowmo)
        self.frames, self.t_next = [], 0.0

    def begin(self):
        self.frames, self.t_next = [], 0.0

    def sync(self):
        d = self.sc.d
        if d.time + 1e-9 >= self.t_next:
            self.r.update_scene(d, camera=CAM, scene_option=self.opt)
            self.frames.append((float(d.time), self.r.render().copy()))
            self.t_next += self.dt

    def close(self):
        self.r.close()


class ViewerSink:
    """화면 갱신 60 Hz, 시뮬레이션 시간을 벽시계에 맞춤 (slow배 느리게)."""

    def __init__(self, viewer, sc, slow):
        self.v, self.sc, self.slow = viewer, sc, slow
        self.t_last, self.wall0 = -1.0, time.time()

    def begin(self):
        self.t_last, self.wall0 = -1.0, time.time()

    def sync(self):
        d = self.sc.d
        if d.time - self.t_last < 1 / 60 or not self.v.is_running():
            return
        self.v.sync()
        self.t_last = d.time
        lag = d.time * self.slow - (time.time() - self.wall0)
        if lag > 0:
            time.sleep(lag)


# ---------------------------------------------------------------- 글자·영상
_FONT = {}


def font(size):
    if size not in _FONT:
        from PIL import ImageFont
        try:
            import matplotlib
            f = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), size)
        except Exception:
            try:
                f = ImageFont.load_default(size=size)
            except TypeError:
                f = ImageFont.load_default()
        _FONT[size] = f
    return _FONT[size]


def banner_of(trial, w_tip):
    """시행 결과 → (글자, 색)."""
    if trial is None:
        return "NO FEASIBLE GRASP", (120, 120, 120)
    k = trial["k"]
    if k == "E":
        return "ENV  hold OK  (score 1.0)", (30, 150, 60)
    if k == "T":
        return f"TIP  hold OK  (score {w_tip:g})", (200, 150, 20)
    why = trial.get("reason") or "fail"
    extra = ""
    if trial.get("disp") is not None and why in ("slip", "rot", "roll"):
        extra = f"  moved {trial['disp']:.0f} mm, rot {trial['rot']:.0f} deg"
    return f"FAIL  {why}{extra}  (score 0)", (200, 50, 40)


def annotate(img, lines, phase=None, banner=None):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    s = max(11, img.shape[0] // 26)
    kw = dict(stroke_width=2, stroke_fill=(255, 255, 255))
    y = 4
    for i, line in enumerate(lines):
        if not line:
            continue
        size = s + 2 if i == 0 else (s if i == 1 else s - 1)
        col = (15, 15, 15) if i == 0 else ((60, 60, 60) if i == 1 else (40, 40, 120))
        dr.text((6, y), line, fill=col, font=font(size), **kw)
        y += size + 4
    if phase:
        dr.text((6, img.shape[0] - s - 8), phase, fill=(40, 40, 120), font=font(s), **kw)
    if banner:
        text, col = banner
        hh = s + 12
        dr.rectangle([0, img.shape[0] - hh, img.shape[1], img.shape[0]], fill=col)
        dr.text((8, img.shape[0] - hh + 5), text, fill=(255, 255, 255), font=font(s))
    return np.asarray(im)


def clip_frames(frames, lines, banner, sim_cfg, fps, w, h, hold_s=1.0):
    """프레임에 단계·결과 글자를 넣고, 끝에 결과 장면을 hold_s초 붙임."""
    t_close = sim_cfg["ramp"] + sim_cfg["settle"]
    blank = np.full((h, w, 3), 235, np.uint8)
    out = []
    for t, img in frames:
        ph = (f"closing  t={t:.2f} s" if t < t_close
              else f"table removed: hold  {t - t_close:.2f} / {sim_cfg['hold_time']:.1f} s")
        out.append(annotate(img, lines, phase=ph))
    last = annotate(frames[-1][1] if frames else blank, lines, banner=banner)
    return out + [last] * max(1, int(round(hold_s * fps)))


def write_mp4(path, frames, fps):
    import imageio.v2 as imageio
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=1, pixelformat="yuv420p",
                            ffmpeg_params=["-preset", "veryfast", "-crf", "23"]) as wtr:
        for f in frames:
            wtr.append_data(f)


def contact_sheet(path, tiles, cols, w, h):
    """마지막 장면들을 격자 한 장으로 (PNG)."""
    from PIL import Image
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), (245, 245, 245))
    for i, t in enumerate(tiles):
        sheet.paste(Image.fromarray(t), ((i % cols) * w, (i // cols) * h))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    sheet.save(path)
