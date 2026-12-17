"""[먼저 실행] YCB 평가 준비 확인과 실행 시간 추정.

실행 (ycb_coopt 폴더에서):
  python hand3/check_ycb.py                         # 범주마다 물체 1종 (7종), 몇 분
  python hand3/check_ycb.py --all --workers 11      # 78종 모두 한 번 — 오류 나는 물체가 없는지, 설계 하나 평가 시간
  python hand3/check_ycb.py --objects mug banana hammer

확인하는 것:
  1) 경로, 템플릿 재현 (x0로 다시 만든 XML = 템플릿)
  2) 물체 수, 범주, 학습·검증·시험 후보 수
  3) 초기 설계 채점 (작업자 풀) + 오류 물체
  4) 결정성: 같은 설계를 다른 프로세스에서 다시 채점해 s_o가 같은지 (공통 난수)
  5) 시간 추정: 물체당 평균 시간 x 물체 수 / 작업자 = 설계 하나, x 예산 = run 하나
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mujoco       # noqa: E402
import numpy as np  # noqa: E402

from h3 import ycb3                       # noqa: E402
from h3.design import HandTemplate, Space  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_ycb.yaml"))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--objects", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--budget", type=int, default=None)
    a = ap.parse_args()
    cfg = ycb3.load_config(a.config)
    print(f"mujoco {mujoco.__version__} (v1/v2 결과는 3.3.7)")
    ok = True
    for k in ycb3.PATH_KEYS[:-1]:
        e = bool(cfg.get(k)) and os.path.exists(cfg[k])
        ok &= e or k == "categories_csv"
        print(f"  {k:15s} {'OK ' if e else '없음'} {cfg.get(k)}")

    print("\n[1] 템플릿 재현")
    tmpl = HandTemplate(cfg["template"])
    mA = mujoco.MjModel.from_xml_path(cfg["template"])
    mB = mujoco.MjModel.from_xml_string(tmpl.build(tmpl.x0))
    dA, dB = mujoco.MjData(mA), mujoco.MjData(mB)
    mujoco.mj_forward(mA, dA)
    mujoco.mj_forward(mB, dB)
    same = (mA.nbody, mA.ngeom, mA.nsite) == (mB.nbody, mB.ngeom, mB.nsite)
    err = max(float(np.max(np.abs(x - y))) for x, y in ((dA.xpos, dB.xpos), (dA.geom_xpos, dB.geom_xpos),
                                                         (dA.site_xpos, dB.site_xpos), (mA.geom_size, mB.geom_size),
                                                         (dA.ten_length, dB.ten_length))) if same else np.inf
    print(f"  최대 차이 {err:.2e} -> {'같음' if err < 1e-6 else '다름!'}")
    ok &= err < 1e-6
    Space(cfg["design_space"], tmpl.x0, cfg.get("fixed") or [])

    print("\n[2] 물체·후보")
    names = ycb3.object_names(cfg)
    cats = ycb3.load_categories(cfg)
    objs = ycb3.load_objects(cfg, names)
    by_cat = {}
    for n in names:
        by_cat.setdefault(cats.get(n, "-"), []).append(n)
    print(f"  물체 {len(names)}종: " + ", ".join(f"{c} {len(v)}" for c, v in sorted(by_cat.items())))
    nc = {}
    for cs in ("train", "val", "test"):
        nc[cs] = {n: len(ycb3.make_candidates(o, cfg["candidates"], tmpl.center_x, cs)) for n, o in objs.items()}
        v = np.array(list(nc[cs].values()))
        print(f"  {cs:5s} 후보 {v.sum():5d}개 (물체당 평균 {v.mean():.1f}, 최대 {v.max()} {max(nc[cs], key=nc[cs].get)})")
    if a.objects:
        sample = list(a.objects)
    elif a.all:
        sample = names
    else:
        sample = [sorted(v)[0] for _, v in sorted(by_cat.items())]
    missing = [n for n in sample if n not in objs]
    if missing:
        sys.exit(f"없는 물체: {missing}")

    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"\n[3] 초기 설계 채점: {len(sample)}종, 작업자 {workers}")
    t0 = time.time()
    pool = mp.get_context("spawn").Pool(workers, initializer=ycb3.init_worker, initargs=(cfg["_path"], "train", sample))
    r = ycb3.evaluate_designs([tmpl.x0], pool, tmpl, sample, cats, cfg, nc["train"])[0]
    pool.close()
    pool.join()
    wall = time.time() - t0
    for o in r["rows"]:
        print(f"    {o['object']:24s} {cats.get(o['object'], '-'):10s} s_o {o['s_o']:.3f}  유지 {o['hold']:.2f}  "
              f"후보 {o['n_feasible']:3d}/{o['n_cand']:3d}  시뮬레이션 {o['n_sim']:4d}  {o['t']:5.1f} s  {o['main_reason']}"
              + (f"  오류: {o['error'].splitlines()[0]}" if o.get("error") else ""))
    print(f"  J {r['J']:.4f} (이 물체들만), 오류 {r['n_error']}종, 걸린 시간 {wall:.0f} s")
    ok &= r["n_error"] == 0

    print("\n[4] 결정성 (같은 설계를 이 프로세스에서 다시)")
    two = [o["object"] for o in sorted(r["rows"], key=lambda o: o["t"])[:2]]
    ycb3.init_worker(cfg["_path"], "train", two)
    r2 = ycb3.evaluate_designs([tmpl.x0], None, tmpl, two, cats, cfg, nc["train"])[0]
    s1 = {o["object"]: o["s_o"] for o in r["rows"]}
    det = all(abs(s1[o["object"]] - o["s_o"]) < 1e-9 for o in r2["rows"])
    print("  " + ", ".join(f"{o['object']} {s1[o['object']]:.5f} / {o['s_o']:.5f}" for o in r2["rows"])
          + f" -> {'같음' if det else '다름!'}")
    ok &= det

    print("\n[5] 시간 추정")
    per_obj = float(np.mean([o["t"] for o in r["rows"]]))
    cpu = per_obj * len(names)
    budget = a.budget or int(cfg["budget"])
    d_wall = cpu / workers
    print(f"  물체당 평균 {per_obj:.1f} s (CPU 1개) -> 설계 하나 {cpu / 60:.1f} 분 CPU, 작업자 {workers}개면 {d_wall:.0f} s")
    print(f"  예산 {budget}이면 run 하나 약 {d_wall * budget / 3600:.1f} - {2.5 * d_wall * budget / 3600:.1f} 시간 "
          f"(잡는 물체가 늘면 외란 시험 때문에 평가가 길어짐 — 사과 실험에서 초기 대비 최대 약 4배)")
    print("  줄이려면: trials.R.train, candidates.approaches, sim.timestep 0.001 (결과가 같은지 먼저 확인), objects 일부")
    print("\n" + ("준비 완료" if ok else "확인 필요 — 위 '없음/다름/오류'를 볼 것"))


if __name__ == "__main__":
    main()
