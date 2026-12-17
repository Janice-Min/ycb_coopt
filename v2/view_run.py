"""[보기] run 하나의 설계로 물체마다 파지 시뮬레이션을 보거나 영상으로 저장.

실행 (ycb_coopt 폴더에서)
    python v2/view_run.py alt 0                         # sym 교대 seed 0, 물체 78종을 viewer로 차례대로
    python v2/view_run.py alt 0 mug apple               # 물체 지정
    python v2/view_run.py alt 0 mug apple --record      # 화면 없이 영상 저장 → v2/videos/sym_alt_s00/
    python v2/view_run.py nonsym sim 3 banana           # nonsym 배치는 맨 앞에 nonsym (생략하면 sym)

인자 (순서대로)
    [sym|nonsym]   배치 (생략하면 sym)
    seq|alt|sim    방법
    seed           seed 번호
    [물체 ...]     물체 이름 (생략하면 78종 전부)
    --record       viewer 대신 mp4로 저장 (pip install imageio imageio-ffmpeg)

정해 둔 것
    설계   final.json(검증으로 고른 최종) → best.json(학습 J 최고, run이 끝나면 생김)
           → evals.csv에서 지금까지 학습 J 최고(돌아가는 중인 run) 순서로 있는 것
    채점   시험 세트(새 후보·새 섭동, R = 10)로 자세마다 파지를 채점하고,
           자세마다 r_g가 가장 높은 파지를 그 파지에서 처음 성공한 섭동 시행으로 재생 (성공이 없으면 0번 시행)
    화면   책상 위 자연 놓임 자세 → 닫기 0.8 s → 책상 치움(= 들기) → 1 s 유지. 카메라는 손가락 평면 정면
viewer   재생이 끝나면 터미널에서 Enter 다음 / r 다시 / q 끝. 창 안에서 Esc를 누르면 자유 카메라. macOS는 mjpython
--record 결과 (v2/videos/<배치>_<방법>_sNN/)
    <물체>.mp4 (자세마다 이어 붙임), contact_sheet.png (물체마다 첫 자세의 마지막 장면),
    summary.csv (물체 × 자세: π, 자세 점수, 재생한 파지, r_g, 시행 결과, 재생 결과)
    화면 없는 Linux 서버는 MUJOCO_GL=egl
"""
import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
import coopt_v2  # noqa: E402,F401  (coopt를 찾아 sys.path에 넣음 — coopt_v2/__init__.py)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from coopt_v2 import eval2 as ev  # noqa: E402
from coopt_v2 import viewing as vw  # noqa: E402
from coopt_v2.config2 import all_objects, describe2, load_config2, to_layout_keys  # noqa: E402
from coopt_v2.runutil2 import METHOD_NAME, design_from_row, read_json, run_dir2  # noqa: E402

CAND_SET = "test"
W, H, FPS, SLOWMO = 400, 340, 30, 2.0      # 영상 크기, 프레임, 2배 느리게


# ---------------------------------------------------------------- 인자
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 usage="python v2/view_run.py [sym|nonsym] seq|alt|sim seed [물체 ...] [--record]")
    ap.add_argument("items", nargs="+", help=argparse.SUPPRESS)
    ap.add_argument("--record", action="store_true", help="viewer 대신 mp4로 저장")
    a = ap.parse_args()
    items = list(a.items)
    layout = items.pop(0) if items[0] in ("sym", "nonsym") else "sym"
    if len(items) < 2 or items[0] not in ("seq", "alt", "sim") or not items[1].isdigit():
        ap.error("방법(seq|alt|sim)과 seed 번호를 주세요. 예: python v2/view_run.py alt 0")
    return layout, items[0], int(items[1]), items[2:], a.record


# ---------------------------------------------------------------- 설계
def current_best(run, cfg, layout):
    """evals.csv에서 지금까지 학습 J가 가장 높은 설계 (같으면 먼저 평가한 것 — run_opt_v2.py와 같은 규칙)."""
    p = os.path.join(run, "evals.csv")
    if not os.path.exists(p):
        return None
    best = None
    with open(p, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:                                   # 돌아가는 중이면 마지막 줄이 쓰이는 중일 수 있음
                J = float(row["J"])
                design = design_from_row(row, cfg, layout)
            except (KeyError, TypeError, ValueError):
                continue
            if best is None or J > best[0] + 1e-12:
                best = (J, int(row["eval_id"]), row.get("phase", ""), design)
    return best


def load_design(run, cfg, layout):
    """final.json → best.json → evals.csv 지금까지 최고. 반환 (설계, 이름)."""
    for which in ("final", "best"):
        p = os.path.join(run, f"{which}.json")
        if os.path.exists(p):
            return to_layout_keys(read_json(p)["design"], cfg, layout), which
    b = current_best(run, cfg, layout)
    if b is None:
        raise SystemExit(f"{run}에 final.json, best.json, evals.csv가 없습니다.")
    J, eid, phase, design = b
    print(f"  돌아가는 중: 지금까지 최고 = 평가 {eid} (단계 {phase}), 학습 J {J:.4f} (× 78 = 물체 {J * 78:.1f}개)")
    return design, "current"


# ---------------------------------------------------------------- 재생
def replay(sc, name, pose_i, g, sink):
    """파지 g를 처음 성공(E/T)한 섭동 시행으로 재생 (없으면 0번). 반환 시행 결과 dict(k, reason, …)."""
    r = g["_row"]
    i = next((j for j, c in enumerate(g["ks"]) if c in "ET"), 0)
    pose = ev._W["poses"][name][pose_i]
    cand = ev._W["cands"][name][r["cand"]]
    delta = ev.trial_delta(ev._W["mode"], name, pose_i, r["label"], r["off"], i)
    sink.begin()
    return ev.run_trial(sc, cand, r, pose, delta, viewer=sink)


def fix_camera(v, cid):
    with v.lock():
        v.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        v.cam.fixedcamid = cid
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True


class CamSink(vw.ViewerSink):
    """창이 모델을 불러오면서 카메라를 자유 카메라로 되돌리는 경우가 있어, 재생 시작 1초 동안 고정 카메라를 다시 지정.
    그 뒤에는 건드리지 않으므로 창 안에서 Esc로 자유 카메라를 쓸 수 있음."""

    def __init__(self, v, sc, cid):
        super().__init__(v, sc, 1.0)
        self.cid = cid

    def sync(self):
        if time.time() - self.wall0 < 1.0:
            fix_camera(self.v, self.cid)
        super().sync()


def view(mjv, sc, name, pose_i, g, cid, w_tip):
    """viewer 창에서 재생. 반환 (마지막 시행 결과, 누른 키)."""
    # 자유 카메라(Esc)의 기본 시점도 그리퍼 근처로 (멀리 치워 둔 책상 때문에 기본 시점이 수 m 밖으로 감)
    sc.m.stat.center[:] = sc.palm_pos + sc.R_wp @ np.asarray(g["_row"]["_p"], float)
    sc.m.stat.extent = 0.25
    with mjv.launch_passive(sc.m, sc.d) as v:
        t_end = time.time() + 0.5                 # 창이 모델을 다 불러올 때까지 카메라를 계속 지정
        while time.time() < t_end and v.is_running():
            fix_camera(v, cid)
            v.sync()
            time.sleep(0.05)
        while True:
            res = replay(sc, name, pose_i, g, CamSink(v, sc, cid))
            print(f"    재생 → {vw.banner_of(res, w_tip)[0]}")
            key = input("    Enter 다음 / r 다시 / q 끝 > ").strip().lower()
            if key != "r":
                return res, key


def record(sc, name, pose_i, g, lines, cfg, w_tip):
    """화면 없이 재생해 프레임 목록으로. 반환 (시행 결과, 글자를 얹은 프레임들)."""
    sink = vw.FrameSink(sc, W, H, FPS, SLOWMO, vw.vis_option())
    res = replay(sc, name, pose_i, g, sink)
    sink.close()
    print(f"    재생 → {vw.banner_of(res, w_tip)[0]}")
    return res, vw.clip_frames(sink.frames, lines, vw.banner_of(res, w_tip), cfg["sim"], FPS, W, H)


# ---------------------------------------------------------------- main
def main():
    layout, method, seed, objects, rec = parse_args()
    cfg = load_config2(os.path.join(HERE, "config_v2.yaml"))
    run = run_dir2(cfg, layout, method, seed)
    if not os.path.isdir(run):
        raise SystemExit(f"run 폴더가 없습니다: {run}")
    design, which = load_design(run, cfg, layout)
    names = all_objects(cfg, objects or None)
    out = os.path.join(HERE, "videos", f"{layout}_{method}_s{seed:02d}") if rec else None
    mjv = None
    if not rec:
        import mujoco.viewer as mjv
    ev.init_worker2(cfg, layout, CAND_SET, overrides={"store_trials": True})
    w_tip = ev._W["mode"]["w_tip"]
    title = f"{layout} | {method} seed {seed} | {which} design"      # 영상 글꼴에 한글 없음
    print(f"{layout} | {METHOD_NAME[method]}({method}) seed {seed} | 설계 {which}\n  {describe2(design)}\n"
          f"  시험 세트로 채점, 물체 {len(names)}개" + (f", 저장 {out}" if rec else ""))

    summary, tiles, total = [], [], 0.0
    for name in names:
        t0 = time.time()
        sc = ev.make_scene(design, name, extra_xml=vw.add_camera)
        vw.set_offscreen(sc, W, H)
        rows = ev.plan_rows(sc, name, sc.free_path())
        s_o, poses, _, _ = ev.grade_object(sc, name, rows, keep_rows=True)
        total += s_o
        print(f"\n{name}: s_o {s_o:.3f}  (자세별 " + ", ".join(f"π {p['pi']:.2f} → {p['s']:.2f}" for p in poses)
              + f")  채점 {time.time() - t0:.1f}s")
        clips = []
        for pi, p in enumerate(poses):
            g = max(p["grasps"], key=lambda g: g["r"]) if p["grasps"] else None
            row = dict(object=name, s_o=round(s_o, 4), pose=pi, pi=p["pi"], s_pose=p["s"], n_feasible=p["n_feasible"],
                       grasp=g["label"] if g else "", depth_off_mm=g["off"] if g else "",
                       r_g=round(g["r"], 3) if g else "", trials=g["ks"] if g else "", replay_result="", replay_reason="")
            summary.append(row)
            lines = [title, f"{name}  s_o {s_o:.2f}  |  pose {pi} (pi {p['pi']:.2f}, s {p['s']:.2f})"]
            if g is None:
                print(f"  자세 {pi}: 가능한 파지 없음")
                if rec:
                    img = vw.annotate(np.full((H, W, 3), 235, np.uint8), lines, banner=vw.banner_of(None, w_tip))
                    clips.append([img] * FPS)
                continue
            cid, gnote = vw.aim_camera(sc, g["_row"]["_R"], g["_row"]["_p"], -np.asarray(g["_row"]["_tb"][0]),
                                       W / H if rec else 4 / 3)
            print(f"  자세 {pi}: 파지 {g['label']} r_g {g['r']:.2f} [{g['ks']}]  ({gnote})")
            if rec:
                res, clip = record(sc, name, pi, g, lines + [f"grasp {g['label']}  r_g {g['r']:.2f} [{g['ks']}]", gnote],
                                   cfg, w_tip)
                clips.append(clip)
            else:
                res, key = view(mjv, sc, name, pi, g, cid, w_tip)
                if key == "q":
                    return
            row.update(replay_result=res["k"], replay_reason=res.get("reason", ""))
        if rec and clips:
            vw.write_mp4(os.path.join(out, f"{name}.mp4"), [f for c in clips for f in c], FPS)
            tiles.append(clips[0][-1])

    print(f"\nJ (시험 세트, 물체 {len(names)}개) = {total / len(names):.4f}  → 물체 {total:.1f}개 환산")
    if rec and summary:
        vw.contact_sheet(os.path.join(out, "contact_sheet.png"), tiles, min(8, len(tiles)), W, H)
        with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            wr.writeheader()
            wr.writerows(summary)
        print(f"저장: {out} (물체별 mp4, contact_sheet.png, summary.csv)")


if __name__ == "__main__":
    sys.exit(main())
