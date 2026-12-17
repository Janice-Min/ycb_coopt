"""3손가락 그리퍼 사과 파지 최적화 (CMA-ES) — run 하나 = seed 하나.

실행 (ycb_coopt 폴더에서):
  python hand3/run_opt_hand3.py --seed 0
  python hand3/run_opt_hand3.py --seed 0 --budget 1200 --workers 11
  python hand3/run_opt_hand3.py --seed 0 --resume          # 끊긴 run 이어서
  python hand3/run_opt_hand3.py --seed 0 --no-test         # 끝난 뒤 시험 평가 생략

하는 일:
  1) 초기 설계(템플릿)를 평가 0번으로 채점 → init.json
  2) CMA-ES ([0,1] 정규화 공간, 경계 처리 cma 내장)로 평가 budget번까지. 세대마다 cma_state.pkl 저장
  3) 학습 J 최고 설계 → best.json, best_hand.xml (그대로 MuJoCo에서 열 수 있는 손 XML)
  4) 시험 세트(시행 R.test회, 다른 섭동 seed)로 초기 설계와 최고 설계를 다시 채점 → test_eval.json

결과 폴더: hand3/runs/<물체>/seedXX/
  evals.csv       평가마다 J, 자세별 점수, 설계 변수
  init.json       초기 설계 점수와 후보별 결과
  best.json       최고 설계 변수·점수·후보별 결과 (평가가 끝날 때마다 갱신)
  best_hand.xml   최고 설계 손 XML
  progress.png    평가별 J와 최고값 곡선
  test_eval.json  시험 세트 결과
  run_meta.json   설정 해시, 버전, 시간
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import pickle
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cma          # noqa: E402
import mujoco       # noqa: E402
import numpy as np  # noqa: E402

from h3 import eval3                                # noqa: E402
from h3.apple import ObjectData                     # noqa: E402
from h3.design import NAMES, HandTemplate, Space    # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_hand3.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None, help="설계 평가 수 (기본: 설정 파일)")
    ap.add_argument("--workers", type=int, default=None, help="기본: CPU 수 - 1")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: runs/<물체>/seedXX)")
    return ap.parse_args()


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=conv)
    os.replace(tmp, path)


def csv_header(obj):
    head = ["eval", "gen", "J", "J_grasp", "best_J", "valid", "reason", "size", "n_sim", "n_feasible"]
    head += [f"P{i}_{k}" for i in range(len(obj.poses)) for k in ("topk", "cov")]
    return head + ["time_s"] + NAMES


def csv_row(i, gen, r, best_J, d, dt, obj):
    row = [i, gen, r["J"], r["J_grasp"], best_J, int(r["valid"]), r["reason"], r["size"], r["n_sim"], r["n_feasible"]]
    pp = {p["pose"]: p for p in r["per_pose"]}
    for k in range(len(obj.poses)):
        row += [pp.get(k, {}).get("topk", 0.0), pp.get(k, {}).get("cov", 0.0)]
    return row + [round(dt, 2)] + [round(d[n], 4) for n in NAMES]


def plot_progress(csv_path, png_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    e = np.array([int(r["eval"]) for r in rows])
    J = np.array([float(r["J"]) for r in rows])
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    ok = J > -0.1
    ax.scatter(e[ok], J[ok], s=7, color="#9aa7b4", label="evaluation J", lw=0)
    ax.plot(e, np.maximum.accumulate(J), color="#c0392b", lw=1.8, label="best so far")
    ax.axhline(J[0], color="#2c3e50", lw=0.8, ls="--", label=f"initial design {J[0]:.3f}")
    ax.set_xlabel("evaluation")
    ax.set_ylabel("J")
    ax.set_ylim(bottom=min(0.0, float(J[ok].min()) if ok.any() else 0.0))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)


def summary(r):
    return {k: v for k, v in r.items() if k != "rows"}


def main():
    a = parse()
    cfg = eval3.load_config(a.config)
    budget = int(a.budget or cfg["budget"])
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    tmpl = HandTemplate(cfg["template"])
    obj = ObjectData(cfg["object_name"], cfg["objects_pkl"], cfg.get("natural_pkl"))
    cands = eval3.make_candidates(obj, cfg["candidates"], tmpl.center_x)
    space = Space(cfg["design_space"], tmpl.x0, cfg.get("fixed") or [])
    out = a.out or os.path.join(cfg["runs_dir"], cfg["object_name"], f"seed{a.seed:02d}")
    os.makedirs(out, exist_ok=True)
    paths = {k: os.path.join(out, v) for k, v in dict(
        csv="evals.csv", state="cma_state.pkl", best="best.json", init="init.json", xml="best_hand.xml",
        png="progress.png", test="test_eval.json", meta="run_meta.json").items()}
    chash = eval3.config_hash(cfg)
    print(f"[run] {out}\n      물체 {obj.name} (자세 {obj.pose_source}), 후보 {len(cands)}개, 활성 변수 {len(space.active)}개, "
          f"예산 {budget}, 작업자 {workers}, 설정 해시 {chash}")

    pool = mp.get_context("spawn").Pool(workers, initializer=eval3.init_worker, initargs=(cfg["_path"], "train"))
    t_start = time.time()
    state = None
    if a.resume and os.path.exists(paths["state"]):
        with open(paths["state"], "rb") as f:
            state = pickle.load(f)
        if state["config_hash"] != chash:
            sys.exit(f"설정이 바뀌었음 (저장 {state['config_hash']} / 지금 {chash}) — 새 폴더로 실행하거나 설정을 되돌릴 것")
        es, n_eval, gen, best = state["es"], state["n_eval"], state["gen"], state["best"]
        np.random.set_state(state["np_rng"])
        print(f"[resume] 평가 {n_eval}번, 세대 {gen}, 최고 J {best['J']:.4f}부터")
    else:
        for p in (paths["csv"],):
            if os.path.exists(p):
                os.remove(p)
        with open(paths["csv"], "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(csv_header(obj))
        # 평가 0: 초기 설계
        t0 = time.time()
        r0 = eval3.evaluate_designs([tmpl.x0], pool, tmpl, obj, cands, cfg)[0]
        dt = time.time() - t0
        jdump(dict(design=tmpl.x0, **r0), paths["init"])
        best = dict(J=r0["J"], design=dict(tmpl.x0), eval=0, result=r0)
        with open(paths["csv"], "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(csv_row(0, 0, r0, best["J"], tmpl.x0, dt, obj))
        print(f"[eval 0] 초기 설계 J = {r0['J']:.4f}  ({dt:.1f} s, 시뮬레이션 {r0['n_sim']}회)")
        n_eval, gen = 1, 0
        opts = dict(bounds=[0.0, 1.0], seed=a.seed + 1, verbose=-9)
        if cfg["cmaes"].get("popsize"):
            opts["popsize"] = int(cfg["cmaes"]["popsize"])
        es = cma.CMAEvolutionStrategy(space.to_z(tmpl.x0).tolist(), float(cfg["cmaes"]["sigma0"]), opts)
    jdump(dict(config=cfg["_path"], config_hash=chash, seed=a.seed, budget=budget, workers=workers,
               active=space.active, fixed=space.fixed, bounds=space.bounds, x0=tmpl.x0, n_cand=len(cands),
               candidates=[c["label"] for c in cands], poses=[dict(d=p["d"], pi=p["pi"]) for p in obj.poses],
               mujoco=mujoco.__version__, cma=cma.__version__, python=platform.python_version(),
               started=time.strftime("%Y-%m-%d %H:%M:%S")), paths["meta"])

    while n_eval < budget:
        Z = es.ask()
        left = budget - n_eval
        Zuse = Z if len(Z) <= left else Z[:left]
        designs = [space.from_z(z) for z in Zuse]
        t0 = time.time()
        res = eval3.evaluate_designs(designs, pool, tmpl, obj, cands, cfg)
        dt = (time.time() - t0) / max(1, len(designs))
        gen += 1
        with open(paths["csv"], "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for d, r in zip(designs, res):
                if r["J"] > best["J"]:
                    best = dict(J=r["J"], design=d, eval=n_eval, result=r)
                    jdump(dict(design=d, eval=n_eval, gen=gen, **r), paths["best"])
                    with open(paths["xml"], "w", encoding="utf-8") as fx:
                        fx.write(tmpl.build(d))
                w.writerow(csv_row(n_eval, gen, r, best["J"], d, dt, obj))
                n_eval += 1
        if len(Zuse) == len(Z):
            es.tell(Z, [-r["J"] for r in res])
        Js = [r["J"] for r in res]
        n_bad = sum(1 for r in res if not r["valid"])
        print(f"[gen {gen:3d}] 평가 {n_eval:4d}/{budget}  세대 최고 {max(Js):.4f}  중앙 {np.median(Js):.4f}  "
              f"전체 최고 {best['J']:.4f} (평가 {best['eval']})  sigma {es.sigma:.3f}  위반 {n_bad}  "
              f"{dt * len(designs):.0f} s", flush=True)
        with open(paths["state"] + ".tmp", "wb") as f:
            pickle.dump(dict(es=es, n_eval=n_eval, gen=gen, best=best, np_rng=np.random.get_state(),
                             config_hash=chash), f)
        os.replace(paths["state"] + ".tmp", paths["state"])
        plot_progress(paths["csv"], paths["png"])
    pool.close()
    pool.join()
    if best["eval"] == 0:
        jdump(dict(design=tmpl.x0, eval=0, gen=0, **best["result"]), paths["best"])
        with open(paths["xml"], "w", encoding="utf-8") as fx:
            fx.write(tmpl.build(tmpl.x0))
    print(f"[done] 최고 J {best['J']:.4f} (평가 {best['eval']}), {(time.time() - t_start) / 60:.1f} 분")
    for n in NAMES:
        print(f"   {n:18s} {tmpl.x0[n]:8.2f} -> {best['design'][n]:8.2f}")

    if not a.no_test:
        print("[test] 시험 세트로 초기 설계와 최고 설계를 다시 채점 ...")
        tpool = mp.get_context("spawn").Pool(workers, initializer=eval3.init_worker, initargs=(cfg["_path"], "test"))
        tcfg = dict(cfg)
        rt = eval3.evaluate_designs([tmpl.x0, best["design"]], tpool, tmpl, obj, cands, tcfg, keep_trials=True)
        tpool.close()
        tpool.join()
        jdump(dict(R=cfg["trials"]["R"]["test"], seed=cfg["trials"]["seed"]["test"],
                   init=dict(design=tmpl.x0, **rt[0]), best=dict(design=best["design"], **rt[1])), paths["test"])
        for name, r in (("초기", rt[0]), ("최고", rt[1])):
            sr = [x for x in r["rows"] if x["feasible"]]
            n_succ = sum(x.get("succ", 0) for x in sr)
            n_tr = sum(x.get("n_tr", 0) for x in sr)
            print(f"   {name}: 시험 J {r['J']:.4f}, 성공 시행 {n_succ}/{n_tr}")


if __name__ == "__main__":
    main()
