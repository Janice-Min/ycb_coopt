"""seed별 최적 설계로 물체를 잡는 MuJoCo 시뮬레이션 보기·녹화.

실험(1·2·3) × seed의 best.json 설계마다, 물체를 평가 절차(eval_object)와 똑같이 평가해서
시뮬레이션 점수가 가장 높은 파지를 고르고, 그 파지를 다시 시뮬레이션해서 보여 줍니다.
  장면 순서: 물체가 책상(반투명 판)에 놓여 중력을 받는 상태 → 손가락 닫기(0.8 s) → 책상 치움(= 들기) → 1 s 유지
  카메라: 중력 반대 방향이 화면 위쪽이 되도록 맞춤(들어 올리는 방향 = 위). 손가락이 굽는 평면을 정면으로 봄.

    # viewer로 차례대로 보기 (Enter → 다음, r → 다시, q → 끝)
    python view_seeds.py --layout sym --exp 2 3 --objects pudding_box

    # 화면 없이 mp4로 저장: 설계마다 하나 + (배치, 물체)마다 격자 영상(행 = 실험, 열 = seed)과 마지막 장면 PNG
    python view_seeds.py --layout sym nonsym --exp 2 3 --objects pudding_box sugar_box --record videos

    # 결과 표만
    python view_seeds.py --layout sym --exp 1 2 3 --objects mug --no-viewer

옵션
  --set test|train   파지 후보 세트 (기본 test: compare.py의 J_test와 같은 기준)
  --seeds 0 1 2 3 4, --tag _quick (run_opt.py와 같은 tag)
  --fps 30 --slowmo 2 (영상 2배 느리게) --size 400 340 --forces (접촉력 화살표)
녹화: pip install imageio imageio-ffmpeg. 화면 없는 Linux에서는 MUJOCO_GL=egl. macOS viewer는 mjpython으로 실행.
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from coopt import evaluate as ev  # noqa: E402
from coopt import geometry as geo  # noqa: E402
from coopt.config import describe, design_to_K, load_config  # noqa: E402
from coopt.runutil import read_csv, run_dir  # noqa: E402
from coopt.sim import Scene  # noqa: E402

CAM = "rec_cam"
EXP_LABEL = {1: "exp1 kin only", 2: "exp2 sequential", 3: "exp3 simultaneous"}


# ---------------------------------------------------------------- 장면·파지
def make_scene(design, obj, cfg, w, h):
    """평가와 같은 XML + 녹화용 카메라 하나 (물리에는 영향 없음)."""
    K = design_to_K(design)
    xml = ev._W["tmpl"].insert_object(ev.gripper_xml(design, cfg), *ev._W["snip"][obj])
    assert "<worldbody>" in xml
    xml = xml.replace("<worldbody>", f'<worldbody><camera name="{CAM}" pos="0 0 1" />', 1)
    if "<asset>" in xml:   # 밝은 배경 (바닥이 안 보이는 각도에서도)
        xml = xml.replace("<asset>", '<asset><texture type="skybox" builtin="gradient" rgb1="0.96 0.96 0.97" '
                                     'rgb2="0.78 0.80 0.84" width="64" height="64" />', 1)
    sc = Scene(xml, ev._W["objs"][obj], cfg, K["L_p"] + K["L_d"])
    sc.m.vis.global_.offwidth = max(int(sc.m.vis.global_.offwidth), w)
    sc.m.vis.global_.offheight = max(int(sc.m.vis.global_.offheight), h)
    return sc


def pick_grasp(design, obj):
    """eval_object 결과와 그 물체의 최고 파지 행(없으면 None)."""
    res = ev.eval_object((0, design, obj, True))
    if res.get("error"):
        raise RuntimeError(res["error"])
    simmed = [r for r in res["rows"] if "sim" in r]
    if not simmed:
        return res, None
    same = [r for r in simmed if r["label"] == res["best_label"] and r.get("depth_mm") == res["best_depth_mm"]]
    return res, (same[0] if same else max(simmed, key=lambda r: r["sim"]["q"]))


def placement(sc, obj, row):
    """평가 때와 똑같은 물체 자세 (깊이는 반올림된 depth_mm 대신 탐색을 다시 해서 정확히)."""
    c = ev._W["cands"][obj][row["cand"]]
    R = geo.frame_R_pb(c["a"], c["n"])
    r0 = sc.depth_search(R, c["q_b"])
    p = geo.body_origin_in_palm(R, c["q_b"], r0 + row["depth_off_mm"] / 1000)
    return R, p, sc.table_check(R, p)


def gravity_palm(sc, table):
    u = table[0]
    if u is None:
        g = -np.asarray(sc.cfg["sim"]["default_gravity_palm"], float)
        return -g / np.linalg.norm(g)
    return -np.asarray(u, float)


def aim_camera(sc, R_pb, p_pb, g_palm, aspect, fovy=40.0, margin=1.35):
    """손가락 굽힘 평면을 항상 정면(관절축 방향)에서 봄. 물체 + 열린 그리퍼가 다 들어오게.
    중력의 평면 안 성분이 있으면 그 반대가 화면 위, 없으면 palm이 위(손가락이 아래로).
    카메라는 책상 반대쪽에 둠(반투명 책상이 앞을 가리지 않게). 반환: (카메라 id, 중력 방향 설명)."""
    m = sc.m
    cid = m.camera(CAM).id
    g = sc.R_wp @ np.asarray(g_palm, float)
    g /= np.linalg.norm(g)
    nrm = sc.R_wp[:, 2]                            # 관절축 = 손가락 평면의 법선
    gz = float(g @ nrm)
    v = -nrm if gz > 0.05 else nrm                 # 책상은 물체에서 +g 쪽 → 카메라는 반대쪽
    g_in = g - gz * nrm
    up = -g_in / np.linalg.norm(g_in) if np.linalg.norm(g_in) > 0.3 else sc.R_wp[:, 0]
    up = up - v * (up @ v)
    up /= np.linalg.norm(up)
    x = np.cross(up, v)
    R_cam = np.column_stack([x, up, v])          # 카메라는 자기 −z 방향을 봄, +y가 화면 위
    into = float(np.degrees(np.arcsin(np.clip(-(g @ v), -1, 1))))   # 화면 안쪽으로 기운 각
    if abs(into) < 15:
        gnote = "gravity: down (in finger plane)"
    elif abs(into) > 75:
        gnote = "gravity: into screen (along joint axis)"
    else:
        gnote = f"gravity: down + {abs(into):.0f} deg into screen"
    # 카메라가 바닥(시각용 평면, z = 0) 아래로 가면 바닥을 숨김
    fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    m.vis.headlight.ambient[:] = 0.35
    m.vis.headlight.diffuse[:] = 0.55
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
    if fid >= 0:
        m.geom_rgba[fid, 3] = 1.0 if m.cam_pos[cid][2] > 0.02 else 0.0
    return cid, gnote


def vis_option(forces):
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = bool(forces)
    return opt


# ---------------------------------------------------------------- simulate()에 넘기는 viewer 대용
class FrameSink:
    """Scene.simulate(viewer=...)가 매 step 부르는 sync()에서 일정 간격으로 한 장씩 렌더."""

    def __init__(self, sc, w, h, fps, slowmo, opt):
        self.sc, self.opt = sc, opt
        self.r = mujoco.Renderer(sc.m, h, w)
        self.dt = 1.0 / (fps * slowmo)
        self.frames = []
        self.t_next = 0.0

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
    """화면 갱신은 60 Hz, 시뮬레이션 시간을 벽시계에 맞춤 (slow배 느리게)."""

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


def replay(sc, R, p, tables, sink, on_attempt=None):
    """평가와 같은 순서로 책상 방향을 바꿔 가며 시뮬레이션. 반환: [(결과, 책상, 프레임, 중력 설명)], 최고 시도 번호."""
    out = []
    for tb in tables:
        note = on_attempt(tb) if on_attempt else None
        sink.begin()
        res = sc.simulate(R, p, tb, viewer=sink)
        out.append((res, tb, getattr(sink, "frames", None), note))
        if res["q"] > 0 or res["kind"] == "fail":
            break
    best = max(range(len(out)), key=lambda i: (out[i][0]["q"], -i))
    return out, best


# ---------------------------------------------------------------- 글자·영상
_FONT = {}


def font(size):
    if size not in _FONT:
        from PIL import ImageFont
        f = None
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


def result_text(res):
    if res is None:
        return "NO FEASIBLE GRASP", (120, 120, 120)
    if res["q"] >= 1.0:
        return "ENV  hold OK  (score 1.0)", (30, 150, 60)
    if res["q"] > 0:
        return "TIP  hold OK  (score 0.2)", (200, 150, 20)
    why = res.get("reason") or "fail"
    extra = ""
    if "hold_disp_mm" in res and why in ("slip", "rot", "roll"):
        extra = f"  moved {res['hold_disp_mm']:.0f} mm, rot {res['hold_rot_deg']:.0f} deg"
    return f"{res['kind'].upper()}  {why}{extra}  (score 0)", (200, 50, 40)


def annotate(img, title, sub, phase=None, banner=None, note=None):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    s = max(11, img.shape[0] // 26)
    kw = dict(stroke_width=2, stroke_fill=(255, 255, 255))
    dr.text((6, 4), title, fill=(15, 15, 15), font=font(s + 2), **kw)
    dr.text((6, 8 + s + 2), sub, fill=(60, 60, 60), font=font(s), **kw)
    if note:
        dr.text((6, 12 + 2 * s + 2), note, fill=(40, 40, 120), font=font(s - 1), **kw)
    if phase:
        dr.text((6, img.shape[0] - s - 8), phase, fill=(40, 40, 120), font=font(s), **kw)
    if banner:
        text, col = banner
        h = s + 12
        dr.rectangle([0, img.shape[0] - h, img.shape[1], img.shape[0]], fill=col)
        dr.text((8, img.shape[0] - h + 5), text, fill=(255, 255, 255), font=font(s))
    return np.asarray(im)


def clip_frames(frames, res, title, sub, cfg, fps, hold_s=1.0, w=None, h=None, note=None):
    """프레임에 단계·결과 글자 넣고, 끝에 결과 장면을 hold_s초 붙임."""
    t_close = cfg["sim"]["ramp"] + cfg["sim"]["settle"]
    out = []
    for t, img in frames:
        ph = f"closing  t={t:.2f} s" if t < t_close else f"table removed: hold  {t - t_close:.2f} / {cfg['sim']['hold_time']:.1f} s"
        out.append(annotate(img, title, sub, phase=ph, note=note))
    if not frames:
        out.append(annotate(np.full((h, w, 3), 235, np.uint8), title, sub))
    last = annotate(frames[-1][1] if frames else np.full((h, w, 3), 235, np.uint8), title, sub,
                    banner=result_text(res), note=note)
    out += [last] * int(round(hold_s * fps))
    return out


def write_mp4(path, frames, fps):
    import imageio.v2 as imageio
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=1, pixelformat="yuv420p",
                            ffmpeg_params=["-preset", "veryfast", "-crf", "23"]) as wtr:
        for f in frames:
            wtr.append_data(f)


def write_grid(path_mp4, path_png, clips, rows, cols, fps, w, h):
    """clips[(row, col)] = 프레임 리스트. 짧은 클립은 마지막 장면을 유지."""
    blank = np.full((h, w, 3), 245, np.uint8)
    T = max(len(c) for c in clips.values())

    def frame(t):
        return np.vstack([np.hstack([(clips[(r, c)][min(t, len(clips[(r, c)]) - 1)] if (r, c) in clips else blank)
                                     for c in cols]) for r in rows])
    write_mp4(path_mp4, (frame(t) for t in range(T)), fps)
    from PIL import Image
    Image.fromarray(frame(T - 1)).save(path_png)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_exp1.yaml")
    ap.add_argument("--layout", nargs="+", default=["sym"], choices=["sym", "nonsym"])
    ap.add_argument("--exp", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--objects", nargs="+", required=True)
    ap.add_argument("--set", default="test", choices=["train", "test"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--record", metavar="DIR", help="화면 없이 mp4·png로 저장할 폴더")
    ap.add_argument("--no-viewer", action="store_true", help="결과 표만")
    ap.add_argument("--slow", type=float, default=1.0, help="viewer: 1이면 실시간, 2면 2배 느리게")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--slowmo", type=float, default=2.0, help="녹화: 영상 재생 속도를 이만큼 느리게")
    ap.add_argument("--size", type=int, nargs=2, default=[400, 340], metavar=("W", "H"))
    ap.add_argument("--forces", action="store_true", help="접촉력 화살표 표시")
    args = ap.parse_args()
    cfg = load_config(args.config)
    w, h = (args.size[0] // 2) * 2, (args.size[1] // 2) * 2
    mode = "record" if args.record else ("none" if args.no_viewer else "viewer")
    if mode == "viewer":
        import mujoco.viewer as mjv   # 화면이 없으면 여기서 바로 알 수 있게
    opt = vis_option(args.forces)
    summary, grids = [], {}

    for lay in args.layout:
        ev.init_worker(cfg, lay, args.set)
        missing = [o for o in args.objects if o not in ev._W["objs"]]
        if missing:
            raise SystemExit(f"objects_cache에 없는 물체: {missing}")
        for e in args.exp:
            for seed in args.seeds:
                d = run_dir(cfg, e, lay, seed, args.tag)
                bp = os.path.join(d, "best.json")
                if not os.path.exists(bp):
                    print(f"[건너뜀] {bp} 없음")
                    continue
                with open(bp, encoding="utf-8") as f:
                    design = json.load(f)["design"]
                saved = {}
                if args.set == "test":
                    saved = {r["object"]: r for r in read_csv(os.path.join(d, "test_per_object.csv"))}
                print(f"\n== {lay} / {EXP_LABEL[e]} / seed {seed}\n   {describe(design)}")
                for obj in args.objects:
                    t0 = time.time()
                    res, row = pick_grasp(design, obj)
                    s_saved = saved.get(obj, {}).get("s_o", "")
                    rec = dict(layout=lay, exp=e, seed=seed, object=obj, s_o=res["s_o"], s_o_saved=s_saved,
                               kind=res["best_kind"], reason=res["best_reason"], grasp=res["best_label"],
                               depth_mm=res["best_depth_mm"], touched="", hold_disp_mm="", replay_q="")
                    title = f"{lay} | {EXP_LABEL[e]} | seed {seed}"
                    frames, sim_res, gnote = [], None, None
                    if row is not None and mode != "none":
                        sc = make_scene(design, obj, cfg, w, h)
                        R, p, tables = placement(sc, obj, row)
                        if mode == "record":
                            sink = FrameSink(sc, w, h, args.fps, args.slowmo, opt)
                            atts, bi = replay(sc, R, p, tables, sink,
                                              on_attempt=lambda tb: aim_camera(sc, R, p, gravity_palm(sc, tb), w / h)[1])
                            sink.close()
                            sim_res, frames, gnote = atts[bi][0], atts[bi][2], atts[bi][3]
                        else:
                            with mjv.launch_passive(sc.m, sc.d) as v:
                                with v.lock():
                                    v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
                                    v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = bool(args.forces)

                                def on_att(tb):
                                    with v.lock():
                                        cid, note = aim_camera(sc, R, p, gravity_palm(sc, tb), 4 / 3)
                                        v.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                                        v.cam.fixedcamid = cid
                                    print(f"   책상 방향 시도: {note}")
                                    return note
                                while True:
                                    print(f"   {obj}: 파지 {row['label']} 깊이 {row['depth_mm']} mm 재생 중 ...")
                                    atts, bi = replay(sc, R, p, tables, ViewerSink(v, sc, args.slow), on_attempt=on_att)
                                    sim_res = atts[bi][0]
                                    print(f"   결과: {result_text(sim_res)[0]}  (닿은 링크 {sim_res['touched']})")
                                    a = input("   Enter: 다음 / r: 다시 / q: 끝 > ").strip().lower()
                                    if a != "r":
                                        break
                            if a == "q":
                                return
                    if sim_res is not None:
                        rec.update(replay_q=sim_res["q"], touched=" ".join(sim_res["touched"]),
                                   hold_disp_mm=sim_res.get("hold_disp_mm", ""))
                    flag = ""
                    if s_saved != "" and abs(float(s_saved) - res["s_o"]) > 1e-9:
                        flag = f"  ※ 저장된 결과 {float(s_saved):.1f}과 다름"
                    print(f"   {obj:22s} 점수 {res['s_o']:.1f} ({res['best_kind'] or '-'} {res['best_reason']})"
                          f"  파지 {res['best_label']} 깊이 {res['best_depth_mm']}  {time.time() - t0:.1f}s{flag}")
                    summary.append(rec)
                    if mode == "record":
                        sub = f"{obj}   grasp {res['best_label'] or '-'}"
                        clip = clip_frames(frames, sim_res if row is not None else None, title, sub, cfg,
                                           args.fps, w=w, h=h, note=gnote)
                        write_mp4(os.path.join(args.record, lay, obj, f"exp{e}_seed{seed:02d}.mp4"), clip, args.fps)
                        grids.setdefault((lay, obj), {})[(e, seed)] = clip

    if mode == "record":
        for (lay, obj), clips in grids.items():
            rows = [e for e in args.exp if any(k[0] == e for k in clips)]
            base = os.path.join(args.record, f"{lay}_{obj}_grid")
            write_grid(base + ".mp4", base + "_final.png", clips, rows, args.seeds, args.fps, w, h)
            print(f"격자 영상: {base}.mp4 (행 = 실험 {rows}, 열 = seed {args.seeds})")
        with open(os.path.join(args.record, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
            wtr = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            wtr.writeheader()
            wtr.writerows(summary)
        print(f"저장: {args.record}")


if __name__ == "__main__":
    main()
