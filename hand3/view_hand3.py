"""설계로 사과 파지 시뮬레이션 보기 / 녹화 / 초기 설계와 비교.

실행 (ycb_coopt 폴더에서):
  python hand3/view_hand3.py --run hand3/runs/apple/seed00                     # 최고 설계, 자세마다 가장 좋은 후보를 viewer로
  python hand3/view_hand3.py --run hand3/runs/apple/seed00 --cands P0_top_w0 P1_oblique_az90_w0
  python hand3/view_hand3.py --run hand3/runs/apple/seed00 --record hand3/videos/seed00   # mp4 + 장면 모음 png
  python hand3/view_hand3.py --run hand3/runs/apple/seed00 --compare --record hand3/videos/cmp  # 초기 vs 최고 한 장
  python hand3/view_hand3.py --design init --cands P0_top_w0                   # 초기 설계 (run 없이)
  python hand3/view_hand3.py --xml my_hand.xml --cands P0_top_w0               # 손 XML 파일 직접 (템플릿 형식)

YCB (config_ycb.yaml) — 물체를 --object로:
  python hand3/view_hand3.py --config hand3/config_ycb.yaml --run hand3/runs_ycb/seed00 --object mug
  python hand3/view_hand3.py --config hand3/config_ycb.yaml --run hand3/runs_ycb/final --object hammer banana
  python hand3/view_hand3.py --config hand3/config_ycb.yaml --design init --object mug --cands P0_s+0_top_w90
  --run 폴더에 final.json(select_final_ycb.py 결과)이 있으면 최종 설계, 없으면 best.json.
  물체를 여러 개 주면 차례대로 (viewer에서는 → 로 다음 후보, 마지막 후보 다음은 다음 물체).

viewer 조작 (마우스로 화면 조정 가능 — 책상이 바닥, 중력이 아래로 보이게 손을 돌려 놓음):
  왼쪽 드래그 = 회전, 오른쪽 드래그 = 이동, 휠 = 확대/축소, 더블클릭 = 그 점을 중심으로
  Space = 일시정지/재생, → = 다음 후보, ← = 이전 후보, Enter = 다시 재생
  후보 하나가 끝나면 멈춰 있으니 마우스로 둘러본 뒤 키로 넘어간다. 카메라 위치는 후보가 바뀌어도 유지된다.

옵션:
  --design best|init     run 폴더의 best.json / 템플릿 초기 설계 (기본 best, run이 없으면 init)
  --speed 0.3            재생 속도 (1 = 실시간, 작을수록 느리게)
  --trial nominal|번호    nominal = 섭동 없이 (마찰 1, 질량 = 설정 기준값), 번호 = 학습 세트 그 시행의 섭동
  --no-disturb           외란 단계 생략
  --record DIR           화면 없이 녹화: 후보별 mp4, sheet.png (닫기 전 / 닫은 뒤 / 들기 / 외란 끝)
화면 없는 Linux 녹화: MUJOCO_GL=egl.  macOS viewer: mjpython hand3/view_hand3.py ...
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from h3 import eval3, ycb3                        # noqa: E402
from h3.apple import ObjectData                   # noqa: E402
from h3.design import HandTemplate                # noqa: E402
from h3.viewing import Recorder, make_view_scene, make_world_scene, world_pose_for  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_hand3.yaml"))
    ap.add_argument("--run", default=None)
    ap.add_argument("--design", choices=["best", "init"], default=None)
    ap.add_argument("--xml", default=None)
    ap.add_argument("--cands", nargs="*", default=None)
    ap.add_argument("--object", nargs="*", default=None, help="YCB 설정에서 볼 물체 이름 (여러 개 가능)")
    ap.add_argument("--trial", default="nominal")
    ap.add_argument("--no-disturb", action="store_true")
    ap.add_argument("--record", default=None)
    ap.add_argument("--compare", action="store_true", help="초기 설계와 최고 설계를 같은 후보로 나란히 (--record 필요)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--speed", type=float, default=0.5, help="viewer 재생 속도 (1 = 실시간)")
    return ap.parse_args()


def run_file(a):
    """--run 폴더의 결과 파일: final.json(최종 선택) 또는 best.json. 없으면 None."""
    if not a.run:
        return None
    for fn in ("final.json", "best.json"):
        p = os.path.join(a.run, fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return fn, json.load(f)
    return None


def load_design(a, tmpl):
    if a.xml:
        return None, open(a.xml, encoding="utf-8").read(), "xml"
    rf = run_file(a)
    if a.design == "init" or rf is None:
        return tmpl.x0, tmpl.build(tmpl.x0), "init"
    fn, b = rf
    des = b["final"]["design"] if fn == "final.json" else b["design"]
    return des, tmpl.build(des), fn.replace(".json", "")


def result_rows(a, name):
    """run 결과에서 (자세, 후보 이름, 점수) 목록 — 사과 best.json, YCB best.json, YCB final.json 모두."""
    rf = run_file(a)
    if rf is None:
        return []
    fn, b = rf
    if fn == "final.json":
        rows = b["final"]["test"]["rows"]
    else:
        rows = b.get("rows", [])
    if rows and "object" in rows[0]:                       # YCB: 물체별 행
        ro = [r for r in rows if r["object"] == name]
        out = []
        for p in (ro[0]["poses"] if ro else []):
            for g in p["grasps"]:
                lab = g["label"]
                if "_p" in lab and lab.rsplit("_p", 1)[1].isdigit():   # 검증·시험 후보 -> 학습 후보 이름
                    lab = lab.rsplit("_p", 1)[0]
                out.append(dict(pose=p["pose"], label=lab, s=g["s"]))
        return out
    return [dict(pose=r["pose"], label=r["label"], s=r["s"]) for r in rows]


def pick_cands(a, cands, name=None):
    if a.cands:
        names = set(a.cands)
        sel = [c for c in cands if c["label"] in names]
        missing = names - {c["label"] for c in sel}
        if missing:
            sys.exit(f"없는 후보: {sorted(missing)}\n가능한 후보: {[c['label'] for c in cands]}")
        return sel
    rows = result_rows(a, name)
    if rows:                                                       # 자세마다 점수 최고 후보
        out = []
        for p in sorted({r["pose"] for r in rows}):
            r = max([r for r in rows if r["pose"] == p], key=lambda r: r["s"])
            out += [c for c in cands if c["label"] == r["label"]]
        if out:
            return out
    tops = [c for c in cands if "top" in c["label"]]
    return [next(c for c in tops if c["pose"] == p) for p in sorted({c["pose"] for c in tops})][:3]


def placement(sc, cand, cfg, trial):
    if trial == "nominal":
        R, xy, dz = cand["R"], cand["xy"], 0.0
        mu, mass = float(cfg["object"]["friction"][0]), float(cfg["object"]["mass"])
    else:
        pos, ang, mu, mass = eval3.trial_delta(cfg["trials"], int(cfg["trials"]["seed"]["train"]), cand["label"], int(trial))
        R, xy, dz = eval3._rotvec(ang) @ cand["R"], cand["xy"] + pos[:2], pos[2]
    t0, _ = sc.depth_search(cand["R"], cand["q_b"], cand["xy"], cand["down"])
    t1, why = sc.depth_search(R, cand["q_b"], xy, cand["down"])
    if t1 is None or t0 is None:
        return None, why
    t = max(t1, t0 + cand["off"] + dz)
    p = np.array([xy[0], xy[1], t]) - R @ cand["q_b"]
    return (R, p, sc.table_for(R, p, cand["down"]), mu, mass), ""


def view_dir(u, yaw_deg=35.0):
    """손 y축(한 쌍 L-R 방향)에서 책상 위쪽 u 둘레로 yaw만큼 돌린 방향 — 한 쌍 두 손가락이 겹치지 않게."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    b = np.array([0.0, 1.0, 0.0]) if abs(u[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    b = b - (b @ u) * u
    b /= np.linalg.norm(b)
    c = np.cross(u, b)
    a = np.radians(yaw_deg)
    return np.cos(a) * b + np.sin(a) * c


def result_line(label, res):
    return (f"  {label:24s} 성공 {res['success']}  외란 견딤 {res.get('robust', 0):.2f} {res.get('robust_dirs', '')}  "
            f"닿은 링크 {res.get('touched')}  {res.get('reason', '')}")


def run_one(sc, cand, cfg, a, rec):
    """녹화용 (고정 카메라)."""
    pl, why = placement(sc, cand, cfg, a.trial)
    if pl is None:
        print(f"  {cand['label']}: 손이 들어갈 수 없음 ({why})")
        return None
    R, p, tb, mu, mass = pl
    rec.aim(tb[0], 0.5 * p, view_dir(tb[0]), dist=0.62)
    rec._next = 0.0
    res = sc.simulate(R, p, tb, mu, mass, disturb=not a.no_disturb, on_step=rec.on_step)
    print(result_line(cand["label"], res))
    return res


PHASE = {"close": "닫기 (책상 위)", "hold": "들기 (책상 치움, 1 s 유지)"}
KEYS = "Space: pause/play   Right: next   Left: prev   Enter: replay\nmouse: L-drag rotate, R-drag move, wheel zoom"


class _Skip(Exception):
    pass


def viewer_loop(xml, work, cfg, a):
    """마우스로 조정하는 자유 카메라 viewer. 후보마다 손을 돌려 책상 = 바닥(z = 0), 중력 = -Z.
    work = [(물체, 후보 목록)] — 물체마다 장면을 따로 만들고, 물체가 바뀔 때 viewer 창을 다시 연다."""
    items = [(obj, c) for obj, sel in work for c in sel]
    if not items:
        sys.exit("볼 후보가 없음")
    i = 0
    while 0 <= i < len(items):
        obj = items[i][0]
        group = [k for k, (o, _) in enumerate(items) if o is obj]
        nxt = _viewer_object(xml, obj, [items[k][1] for k in group], cfg, a, group.index(i), len(items), group[0])
        if nxt is None:
            return
        i = nxt


def _viewer_object(xml, obj, sel, cfg, a, i, n_total, base):
    """물체 하나의 viewer. 반환: 다음에 볼 전체 순번 (창을 닫으면 None)."""
    import mujoco
    import mujoco.viewer
    sc = make_world_scene(xml, obj, cfg)
    m, d = sc.m, sc.d          # d = 시뮬레이션용
    dv = mujoco.MjData(m)      # 화면용 — viewer 자체 단축키(되감기 등)가 시뮬레이션 data를 건드리지 못하게 분리
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    st = dict(paused=False, cmd=None)

    def on_key(k):
        if k == 32:
            st["paused"] = not st["paused"]
        elif k == 262:
            st["cmd"] = "next"
        elif k == 263:
            st["cmd"] = "prev"
        elif k in (257, 335):
            st["cmd"] = "replay"

    def texts(v, label, line):
        v.set_texts([(None, mujoco.mjtGridPos.mjGRID_TOPLEFT, label, line),
                     (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, KEYS, "")])

    print("[viewer] Space 일시정지/재생, → 다음 후보, ← 이전 후보, Enter 다시 재생 / 마우스: 왼쪽 회전, 오른쪽 이동, 휠 확대")
    with mujoco.viewer.launch_passive(m, dv, key_callback=on_key) as v:
        sbuf = np.zeros(mujoco.mj_stateSize(m, spec))

        def show():     # 시뮬레이션 상태를 화면용 data로 복사
            mujoco.mj_getState(m, d, sbuf, spec)
            with v.lock():
                mujoco.mj_setState(m, dv, sbuf, spec)
                mujoco.mj_forward(m, dv)
            v.sync()

        v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.6, 135.0, -18.0
        first = True
        while v.is_running():
            c = sel[i]
            st["cmd"] = None
            label = f"[{base + i + 1}/{n_total}] {obj.name}  {c['label']}"
            pl, why = placement(sc, c, cfg, a.trial)
            if pl is None:
                print(f"  {c['label']}: 손이 들어갈 수 없음 ({why})")
                texts(v, label, f"no entry ({why})")
            else:
                R, p, tb, mu, mass = pl
                with v.lock():
                    sc.set_hand_pose(*world_pose_for(tb[0], tb[1], p))
                    sc.reset()
                    sc.place(R, p)
                    sc.table_on(*tb)
                    mujoco.mj_forward(m, d)
                if first:     # 처음 한 번만: 손과 물체 사이를 중심으로 (이후에는 사용자가 맞춘 카메라 유지)
                    v.cam.lookat[:] = 0.5 * (sc.pw + d.xpos[sc.obj_body])
                    first = False
                show()
                buf = np.zeros(mujoco.mj_stateSize(m, spec))
                keep = dict(hold=None, last=None)
                pace = dict(phase="", sim=0.0, synced=0.0, wall0=time.time())
                dt = float(m.opt.timestep)

                def hook(dd, phase):
                    if st["cmd"] is not None or not v.is_running():
                        raise _Skip
                    mujoco.mj_getState(m, dd, buf, spec)
                    keep["last"] = buf.copy()
                    if phase == "hold":
                        keep["hold"] = keep["last"]
                    if phase != pace["phase"]:
                        pace["phase"] = phase
                        name = PHASE.get(phase, f"외란 {phase[7:]} (0 -> F_max)")
                        print(f"    {name}")
                        texts(v, label, phase)
                    pace["sim"] += dt
                    if pace["sim"] - pace["synced"] >= 1.0 / 60:
                        if st["paused"]:
                            t_p = time.time()
                            while st["paused"] and v.is_running() and st["cmd"] is None:
                                texts(v, label, phase + "  (paused)")
                                show()
                                time.sleep(1.0 / 30)
                            pace["wall0"] += time.time() - t_p
                            texts(v, label, phase)
                        lag = pace["wall0"] + pace["sim"] / max(a.speed, 1e-3) - time.time()
                        if lag > 0:
                            time.sleep(lag)
                        show()
                        pace["synced"] = pace["sim"]

                print(f"  {label}")
                try:
                    res = sc.simulate(R, p, tb, mu, mass, disturb=not a.no_disturb, on_step=hook)
                    print(result_line(c["label"], res))
                    line = (f"success {res['success']}  robust {res.get('robust', 0):.2f}  "
                            f"{res.get('reason', '')}  touched {' '.join(res.get('touched', []))}")
                except _Skip:
                    line = "skipped"
                # 시뮬레이션 끝에 물리 상수를 되돌리며 data가 초기화되므로, 들기 끝(없으면 마지막) 장면으로 되돌려 보여줌
                with v.lock():
                    snap = keep["hold"] if keep["hold"] is not None else keep["last"]
                    if snap is not None:
                        mujoco.mj_setState(m, d, snap, spec)
                        d.xfrc_applied[:] = 0
                        mujoco.mj_forward(m, d)
                texts(v, label, line + "   (Right/Left/Enter)")
                show()
            while v.is_running() and st["cmd"] is None:     # 끝난 장면에서 대기 — 마우스로 둘러보기
                show()
                time.sleep(1.0 / 30)
            if st["cmd"] == "next":
                if i + 1 >= len(sel) and n_total > len(sel):     # 다음 물체로 (창을 다시 엶)
                    return (base + len(sel)) % n_total
                i = (i + 1) % len(sel)
            elif st["cmd"] == "prev":
                if i == 0 and n_total > len(sel):
                    return (base - 1) % n_total
                i = (i - 1) % len(sel)
    return None


def sheet(rec):
    tags = rec.tags
    ce = max([i for i, t in enumerate(tags) if t == "close"] or [0])
    he = max([i for i, t in enumerate(tags) if t == "hold"] or [ce])
    idx = [0, ce, he, len(rec.frames) - 1]
    return np.concatenate([rec.frames[i] for i in idx], axis=1)


def label(img, text):
    try:
        from PIL import Image, ImageDraw
        im = Image.fromarray(img)
        ImageDraw.Draw(im).text((8, 6), text, fill=(235, 235, 235))
        return np.array(im)
    except Exception:
        return img


def objects_and_cands(a, cfg, tmpl):
    """[(물체, 고른 후보 목록)] — 사과 설정이면 object_name 하나, YCB 설정이면 --object로 준 물체들."""
    if "objects" in cfg:     # YCB 설정
        if not a.object:
            sys.exit("YCB 설정에서는 --object가 필요 (예: --object mug banana)")
        out = []
        for n in a.object:
            obj = ObjectData(n, cfg["objects_pkl"], cfg.get("natural_pkl"))
            out.append((obj, pick_cands(a, ycb3.make_candidates(obj, cfg["candidates"], tmpl.center_x), n)))
        return out
    obj = ObjectData(a.object[0] if a.object else cfg["object_name"], cfg["objects_pkl"], cfg.get("natural_pkl"))
    return [(obj, pick_cands(a, eval3.make_candidates(obj, cfg["candidates"], tmpl.center_x), obj.name))]


def main():
    a = parse()
    cfg = ycb3.load_config(a.config)     # 사과 설정도 읽을 수 있음 (경로 키가 더 많을 뿐)
    tmpl = HandTemplate(cfg["template"])
    work = objects_and_cands(a, cfg, tmpl)
    if a.compare:
        if not (a.run and a.record):
            sys.exit("--compare에는 --run과 --record가 필요")
        os.makedirs(a.record, exist_ok=True)
        from PIL import Image
        best, _, src = load_design(a, tmpl)
        if best is None or src == "init":
            sys.exit("--compare: --run 폴더에 best.json 또는 final.json이 필요")
        for obj, sel in work:
            rows = []
            for name, des in (("initial", tmpl.x0), ("optimized", best)):
                sc = make_view_scene(tmpl.build(des), obj, cfg)
                ims = []
                for c in sel:
                    rec = Recorder(sc, (360, 400), a.fps)
                    r = run_one(sc, c, cfg, a, rec=rec)
                    ims.append(label(sheet(rec), f"{name}  {obj.name}  {c['label']}  success={r['success']}")
                               if r is not None else np.zeros((360, 1600, 3), np.uint8))
                rows.append(np.concatenate(ims, axis=0))
            out = os.path.join(a.record, "compare.png" if len(work) == 1 else f"compare_{obj.name}.png")
            Image.fromarray(np.concatenate(rows, axis=0)).save(out)
            print(f"[저장] {out}  (위: 초기 설계, 아래: {src} / 열: 닫기 전, 닫은 뒤, 들기 끝, 외란 끝)")
        return
    design, xml, src = load_design(a, tmpl)
    print(f"[설계] {src}" + ("" if design is None else "  " + ", ".join(f"{k}={v:.1f}" for k, v in design.items())))
    if a.record:
        import imageio.v2 as imageio
        from PIL import Image
        os.makedirs(a.record, exist_ok=True)
        sheets = []
        for obj, sel in work:
            sc = make_view_scene(xml, obj, cfg)
            pre = "" if len(work) == 1 else f"{obj.name}_"
            for c in sel:
                rec = Recorder(sc, (480, 560), a.fps)
                r = run_one(sc, c, cfg, a, rec=rec)
                if r is None:
                    continue
                imageio.mimsave(os.path.join(a.record, f"{pre}{c['label']}.mp4"), rec.frames, fps=a.fps,
                                macro_block_size=8)
                sheets.append(label(sheet(rec), f"{obj.name}  {c['label']}  success={r['success']}  "
                                                f"robust={r.get('robust', 0):.2f}"))
        if sheets:
            Image.fromarray(np.concatenate(sheets, axis=0)).save(os.path.join(a.record, "sheet.png"))
        print(f"[저장] {a.record}")
        return
    viewer_loop(xml, work, cfg, a)


if __name__ == "__main__":
    main()
