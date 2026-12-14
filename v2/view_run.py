"""[보기] run 하나의 최종(또는 최고) 설계로 물체마다 파지 시뮬레이션을 보거나 녹화.

실행 (ycb_coopt 폴더에서 — v1/, v2/가 들어 있는 폴더)
    python v2/view_run.py --run v2/runs/sym/sim/seed00                          # viewer로 78종을 차례대로
    python v2/view_run.py --layout sym --method sim --seed 0 --objects mug apple
    python v2/view_run.py --run v2/runs/sym/sim/seed00 --record v2/videos/sym_sim_s00   # 화면 없이 mp4 + 요약 그림
    python v2/view_run.py --run v2/runs/sym/sim/seed00 --no-viewer              # 점수 표만

옵션
    --run DIR                run 폴더. 또는 --layout, --method, --seed (--tag)로 지정
    --design final|best      final: select_final.py가 고른 설계(final.json), best: 학습 J 최고(best.json)
                             (기본: final.json이 있으면 final)
    --set test|val|train     채점·재생에 쓸 후보 세트와 섭동 (기본 test)
    --objects all | 이름...   (기본 all = 78종)
    --pose all|top           all: 자연 놓임 자세마다, top: π가 가장 큰 자세만 (기본 all)
    --trial best|nominal|숫자 best: 그 파지에서 처음 성공한 섭동 시행 (없으면 0번) / nominal: 섭동 없이 계획한 그대로 /
                             0..R-1: 그 번호의 섭동 시행 (기본 best)
    --record DIR             화면 없이 녹화 (pip install imageio imageio-ffmpeg, Linux 서버는 MUJOCO_GL=egl)
    --no-viewer              재생 없이 채점 표만
    --slow 1.0               viewer 재생 속도 (2면 2배 느리게)
    --fps 30 --slowmo 2      녹화 영상 (2배 느리게)
    --size 400 340           녹화 크기
    --forces                 접촉력 화살표
    --cols 8                 요약 그림(contact_sheet.png) 열 수

하는 일 (물체마다)
    1) 그 세트의 평가 절차(coopt_v2/eval2.py)로 자세별 파지를 채점 (s_o, 자세별 s, 파지별 r_g와 시행 결과 E/T/F)
    2) 자세마다 r_g가 가장 높은 파지(같으면 예측 순위 앞)를 재생:
       책상 위 자연 놓임 자세 → 닫기(0.8 s) → 책상 치움(= 들기) → 1 s 유지
       카메라는 손가락 굽힘 평면 정면, 중력 반대가 화면 위 (중력이 화면 안쪽이면 글자로 표시)
결과 (--record)
    <DIR>/<물체>.mp4 (자세마다 이어 붙임), <DIR>/contact_sheet.png (물체마다 대표 자세의 마지막 장면),
    <DIR>/summary.csv (물체 × 자세: π, s, 재생한 파지, r_g, 시행 결과, 재생 결과)
viewer 조작: 창을 닫거나 Enter → 다음, r → 다시, q → 끝. 창 안에서 Esc → 자유 카메라. macOS는 mjpython으로 실행.
"""
import argparse
import csv
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
import coopt_v2  # noqa: E402,F401  (v1 폴더의 coopt를 찾아 sys.path에 넣음 — coopt_v2/__init__.py)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from coopt_v2 import eval2 as ev  # noqa: E402
from coopt_v2 import viewing as vw  # noqa: E402
from coopt_v2.config2 import all_objects, describe2, load_config2, to_layout_keys  # noqa: E402
from coopt_v2.runutil2 import METHOD_NAME, read_json, run_dir2  # noqa: E402


def resolve(args, cfg):
    if args.run:
        d = os.path.abspath(args.run)
        m = re.search(r"[\\/](sym|nonsym)[\\/](seq|alt|sim)[\\/]seed(\d+)", d)
        if not m:
            raise SystemExit("--run 폴더 이름에서 배치/방법/seed를 읽지 못했습니다 (…/<layout>/<method>/seedNN).")
        return d, m.group(1), m.group(2), int(m.group(3))
    if not (args.layout and args.method and args.seed is not None):
        raise SystemExit("--run 또는 --layout --method --seed 를 주세요.")
    return run_dir2(cfg, args.layout, args.method, args.seed, args.tag), args.layout, args.method, args.seed


def load_design(d, which, cfg, layout):
    order = ["final", "best"] if which == "auto" else [which]
    for w in order:
        p = os.path.join(d, f"{w}.json")
        if os.path.exists(p):
            return to_layout_keys(read_json(p)["design"], cfg, layout), w
    raise SystemExit(f"{d}에 {' / '.join(o + '.json' for o in order)}이 없습니다.")


def trial_of(g, trial):
    """재생할 시행: best → 처음 성공(E/T)한 시행 번호 (없으면 0)."""
    if trial != "best":
        return trial
    for i, c in enumerate(g["ks"]):
        if c in "ET":
            return str(i)
    return "0"


def replay(sc, name, pi, g, trial, sink):
    """파지 g 재생. 반환 시행 결과 dict(k, reason, disp, rot)."""
    r = g["_row"]
    pose = ev._W["poses"][name][pi]
    sink.begin()
    if trial == "nominal":
        res = sc.simulate(r["_R"], r["_p"], r["_tb"], viewer=sink)
        k = "E" if res["q"] >= 1.0 else ("T" if res["q"] > 0 else "F")
        return dict(k=k, reason=res["reason"], disp=res.get("hold_disp_mm"), rot=res.get("hold_rot_deg"))
    i = int(trial)
    cand = ev._W["cands"][name][r["cand"]]
    delta = ev.trial_delta(ev._W["mode"], name, pi, r["label"], r["off"], i)
    return ev.run_trial(sc, cand, r, pose, delta, viewer=sink)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_v2.yaml"))
    ap.add_argument("--run")
    ap.add_argument("--layout", choices=["sym", "nonsym"])
    ap.add_argument("--method", choices=["seq", "alt", "sim"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--design", default="auto", choices=["auto", "final", "best"])
    ap.add_argument("--set", default="test", choices=["train", "val", "test"])
    ap.add_argument("--objects", nargs="+", default=["all"])
    ap.add_argument("--pose", default="all", choices=["all", "top"])
    ap.add_argument("--trial", default="best")
    ap.add_argument("--record", metavar="DIR")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--slow", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--slowmo", type=float, default=2.0)
    ap.add_argument("--size", type=int, nargs=2, default=[400, 340], metavar=("W", "H"))
    ap.add_argument("--forces", action="store_true")
    ap.add_argument("--cols", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config2(args.config)
    d, layout, method, seed = resolve(args, cfg)
    design, which = load_design(d, args.design, cfg, layout)
    names = all_objects(cfg, args.objects)
    mode = "record" if args.record else ("none" if args.no_viewer else "viewer")
    if mode == "viewer":
        import mujoco.viewer as mjv
    ev.init_worker2(cfg, layout, args.set, overrides={"store_trials": True})
    if args.trial not in ("nominal", "best") and not (0 <= int(args.trial) < ev._W["mode"]["R"]):
        raise SystemExit(f"--trial은 best, nominal 또는 0..{ev._W['mode']['R'] - 1}")
    w, h = (args.size[0] // 2) * 2, (args.size[1] // 2) * 2
    aspect = w / h if mode == "record" else 4 / 3
    opt = vw.vis_option(args.forces)
    w_tip = ev._W["mode"]["w_tip"]
    title = f"{layout} | {method} seed {seed} | {which} design | set {args.set}"   # 영상 글꼴에 한글 없음
    print(f"{layout} | {METHOD_NAME[method]}({method}) seed {seed} | {which}\n  {describe2(design)}\n  세트 {args.set}, 물체 {len(names)}개, 재생 {args.trial}")
    summary, tiles = [], []
    total = 0.0
    for name in names:
        t0 = time.time()
        sc = ev.make_scene(design, name, extra_xml=vw.add_camera)
        vw.set_offscreen(sc, w, h)
        rows = ev.plan_rows(sc, name, sc.free_path())
        s_o, poses, _, _ = ev.grade_object(sc, name, rows, keep_rows=True)
        total += s_o
        print(f"\n{name}: s_o {s_o:.3f}  (자세별 " + ", ".join(f"π {p['pi']:.2f} → {p['s']:.2f}" for p in poses)
              + f")  {time.time()-t0:.1f}s")
        pose_ids = range(len(poses)) if args.pose == "all" else [int(np.argmax([p["pi"] for p in poses]))]
        clips, first_tile = [], None
        for pi in pose_ids:
            p = poses[pi]
            g = max(p["grasps"], key=lambda g: g["r"]) if p["grasps"] else None
            rec = dict(object=name, s_o=round(s_o, 4), pose=pi, pi=p["pi"], s_pose=p["s"],
                       n_feasible=p["n_feasible"], grasp=g["label"] if g else "", depth_off_mm=g["off"] if g else "",
                       r_g=round(g["r"], 3) if g else "", trials=g["ks"] if g else "", replay=args.trial,
                       replay_result="", replay_reason="")
            lines = [title, f"{name}  s_o {s_o:.2f}  |  pose {pi} (pi {p['pi']:.2f}, s {p['s']:.2f})"]
            if g is None:
                print(f"  자세 {pi}: 가능한 파지 없음")
                if mode == "record":
                    img = vw.annotate(np.full((h, w, 3), 235, np.uint8), lines, banner=vw.banner_of(None, w_tip))
                    clips.append([img] * args.fps)
                    first_tile = first_tile if first_tile is not None else img
                summary.append(rec)
                continue
            u = g["_row"]["_tb"][0]
            cid, gnote = vw.aim_camera(sc, g["_row"]["_R"], g["_row"]["_p"], -np.asarray(u), aspect)
            tr = trial_of(g, args.trial)
            lines += [f"grasp {g['label']}  r_g {g['r']:.2f} [{g['ks']}]  replay {tr}", gnote]
            if mode == "none":
                print(f"  자세 {pi}: 파지 {g['label']} r_g {g['r']:.2f} [{g['ks']}]")
                summary.append(rec)
                continue
            if mode == "record":
                sink = vw.FrameSink(sc, w, h, args.fps, args.slowmo, opt)
                res = replay(sc, name, pi, g, tr, sink)
                sink.close()
                clip = vw.clip_frames(sink.frames, lines, vw.banner_of(res, w_tip), cfg["sim"], args.fps, w, h)
                clips.append(clip)
                first_tile = first_tile if first_tile is not None else clip[-1]
            else:
                with mjv.launch_passive(sc.m, sc.d) as v:
                    with v.lock():
                        v.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                        v.cam.fixedcamid = cid
                        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
                        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = bool(args.forces)
                    while True:
                        print(f"  자세 {pi}: 파지 {g['label']} r_g {g['r']:.2f} [{g['ks']}] 재생 중 ({gnote})")
                        res = replay(sc, name, pi, g, tr, vw.ViewerSink(v, sc, args.slow))
                        print(f"  결과: {vw.banner_of(res, w_tip)[0]}")
                        a = input("  Enter: 다음 / r: 다시 / q: 끝 > ").strip().lower()
                        if a != "r":
                            break
                if a == "q":
                    return
            rec.update(replay=tr, replay_result=res["k"], replay_reason=res.get("reason", ""))
            print(f"  자세 {pi}: 파지 {g['label']} r_g {g['r']:.2f} [{g['ks']}] → 재생 {vw.banner_of(res, w_tip)[0]}")
            summary.append(rec)
        if mode == "record" and clips:
            vw.write_mp4(os.path.join(args.record, f"{name}.mp4"), [f for c in clips for f in c], args.fps)
            tiles.append(first_tile)
    print(f"\nJ (이 세트, 물체 {len(names)}개 평균 s_o) = {total/len(names):.4f}  → 물체 {total:.1f}개 환산")
    if mode == "record" and summary:
        vw.contact_sheet(os.path.join(args.record, "contact_sheet.png"), tiles, min(args.cols, len(tiles)), w, h)
        with open(os.path.join(args.record, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            wr.writeheader()
            wr.writerows(summary)
        print(f"저장: {args.record} (물체별 mp4, contact_sheet.png, summary.csv)")


if __name__ == "__main__":
    main()
