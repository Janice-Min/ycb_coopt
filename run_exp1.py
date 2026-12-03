"""실험 1: 기구학 4변수 CMA-ES (sym = 1-N 나란한, nonsym = 1-S 엇갈린).

    python run_exp1.py --layout sym    --seeds 0 1 2 3 4
    python run_exp1.py --layout nonsym --seeds 0 1 2 3 4
    python run_exp1.py --layout sym --seeds 0 --budget 16 --objects apple banana   # 빠른 확인
    python run_exp1.py --layout sym --seeds 0 1 2 3 4 --resume                      # 끊긴 데서 이어서

seed마다 runs/exp1/<layout>/seedNN/ 에 저장:
    evals.csv        설계 평가 기록 (세대, 변수, J, C_env, C_any, 시뮬레이션 수, 시간)
    per_object.csv   설계 × 물체 결과 (s_o, 최고 파지, 실패 원인)
    cma_state.pkl    이어서 하기용
    best.json        train J 최고 설계
    best_gripper.xml 최고 설계 그리퍼 (템플릿 원통 물체 포함, viewer로 열어 보기용)
    test_eval.json / test_per_object.csv   최고 설계를 시험 자세 세트로 평가 (--no-test면 생략)
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import pickle
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from coopt import evaluate as ev  # noqa: E402
from coopt.config import (DESIGN_KEYS, config_hash, describe, design_to_K, design_to_x,  # noqa: E402
                          load_config, x_to_design)
from coopt.gripper import GripperTemplate  # noqa: E402

OBJ_COLS = ["eval_id", "object", "s_o", "f_o", "n_sim", "n_feasible", "n_pred_env", "best_label",
            "best_depth_mm", "best_kind", "best_reason", "best_roll_deg", "overshoot_deg", "t", "error"]


def included_objects(cfg, only=None):
    path = os.path.join(os.path.dirname(cfg["_config_path"]), "objects.csv")
    if not os.path.exists(path):
        raise SystemExit("objects.csv가 없습니다. 먼저 prepare_objects.py를 실행하세요.")
    with open(path, encoding="utf-8-sig") as f:
        names = [r["name"] for r in csv.DictReader(f) if r["include"].strip() == "1"]
    if only:
        missing = set(only) - set(names)
        if missing:
            print(f"경고: objects.csv에서 포함되지 않았거나 없는 물체: {sorted(missing)}")
        names = [n for n in names if n in set(only)]
    if not names:
        raise SystemExit("평가할 물체가 없습니다.")
    return names


def make_pool(cfg, layout, cand_set, workers):
    if workers <= 1:
        ev.init_worker(cfg, layout, cand_set)
        return None
    return mp.get_context("spawn").Pool(workers, initializer=ev.init_worker,
                                        initargs=(cfg, layout, cand_set))


def obj_row(eval_id, r):
    out = {k: r.get(k, "") for k in OBJ_COLS}
    out["eval_id"] = eval_id
    out["error"] = (r.get("error") or "").splitlines()[0][:200] if r.get("error") else ""
    return out


def append_csv(path, rows, cols):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerows(rows)


def eval_cols():
    return (["eval_id", "gen"] + [f"x{i}" for i in range(4)] + DESIGN_KEYS +
            ["L_p_mm", "L_d_mm", "J", "C_env", "C_any", "coverage", "f_mean", "n_sim", "n_error", "cpu_s"])


def run_seed(cfg, layout, seed, budget, names, pool, out_dir, resume):
    import cma
    os.makedirs(out_dir, exist_ok=True)
    space = cfg["design_space"]
    cc = cfg["cmaes"]
    st_path = os.path.join(out_dir, "cma_state.pkl")
    ev_path = os.path.join(out_dir, "evals.csv")
    po_path = os.path.join(out_dir, "per_object.csv")
    if resume and os.path.exists(st_path):
        with open(st_path, "rb") as f:
            st = pickle.load(f)
        es, n_eval, gen, best = st["es"], st["n_eval"], st["gen"], st["best"]
        print(f"  이어서: {n_eval}개 평가됨, {gen}세대")
    else:
        for p in (st_path, ev_path, po_path):
            if os.path.exists(p):
                os.remove(p)
        x0 = design_to_x(cfg["x0"], space)
        es = cma.CMAEvolutionStrategy(list(x0), cc["sigma0"],
                                      {"bounds": [0, 1], "popsize": cc["popsize"],
                                       "seed": 1000 + seed, "verbose": -9})
        n_eval, gen, best = 0, 0, None
        with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
            json.dump(dict(experiment="exp1", layout=layout, seed=seed, budget=budget,
                           config_hash=config_hash(cfg), config=cfg["_config_path"], objects=names,
                           n_objects=len(names), x0=cfg["x0"], design_space=space, cmaes=cc,
                           versions=dict(python=platform.python_version(), numpy=np.__version__,
                                         mujoco=__import__("mujoco").__version__, cma=cma.__version__),
                           started=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=1, ensure_ascii=False)
    n_gen = math.ceil(budget / cc["popsize"])
    while gen < n_gen:
        t0 = time.time()
        X = es.ask()
        designs = [(n_eval + i, x_to_design(x, space)) for i, x in enumerate(X)]
        res = ev.evaluate_designs(pool, designs, names, cfg)
        fit = [-res[did][0]["J"] for did, _ in designs]
        es.tell(X, fit)
        rows, orows = [], []
        for (did, des), x in zip(designs, X):
            summ, per = res[did]
            K = design_to_K(des)
            row = dict(eval_id=did, gen=gen, **{f"x{i}": round(float(v), 5) for i, v in enumerate(x)},
                       **{k: round(des[k], 4) for k in DESIGN_KEYS},
                       L_p_mm=round(K["L_p"] * 1000, 3), L_d_mm=round(K["L_d"] * 1000, 3),
                       **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in summ.items()})
            rows.append(row)
            orows += [obj_row(did, r) for r in per]
            if best is None or summ["J"] > best["J"]:
                best = dict(eval_id=did, gen=gen, design=des, J=summ["J"], C_env=summ["C_env"],
                            C_any=summ["C_any"], coverage=summ["coverage"])
        append_csv(ev_path, rows, eval_cols())
        append_csv(po_path, orows, OBJ_COLS)
        n_eval += len(designs)
        gen += 1
        with open(st_path, "wb") as f:
            pickle.dump(dict(es=es, n_eval=n_eval, gen=gen, best=best), f)
        gJ = max(r["J"] for r in rows)
        errs = sum(r["n_error"] for r in rows)
        print(f"  gen {gen:3d}/{n_gen}  평가 {n_eval:4d}  세대 최고 J {gJ:.4f}  전체 최고 J {best['J']:.4f} "
              f"(env {best['C_env']}, any {best['C_any']}/{len(names)})  sigma {es.sigma:.3f}  "
              f"{time.time()-t0:.0f}s" + (f"  오류 {errs}" if errs else ""), flush=True)
    best["layout"] = layout
    best["seed"] = seed
    best["describe"] = describe(best["design"])
    with open(os.path.join(out_dir, "best.json"), "w", encoding="utf-8") as f:
        json.dump(best, f, indent=1, ensure_ascii=False)
    t = GripperTemplate(cfg["templates"][layout], layout)
    with open(os.path.join(out_dir, "best_gripper.xml"), "w", encoding="utf-8") as f:
        f.write(t.build_xml(design_to_K(best["design"]), cfg["sim"], keep_object=True))
    return best


def test_eval(cfg, layout, seeds, names, workers, run_root):
    pool = make_pool(cfg, layout, "test", workers)
    try:
        for seed in seeds:
            d = os.path.join(run_root, f"seed{seed:02d}")
            bp = os.path.join(d, "best.json")
            if not os.path.exists(bp):
                continue
            with open(bp, encoding="utf-8") as f:
                best = json.load(f)
            t0 = time.time()
            summ, per = ev.evaluate_designs(pool, [(0, best["design"])], names, cfg)[0]
            summ.update(layout=layout, seed=seed, design=best["design"], J_train=best["J"],
                        wall_s=round(time.time() - t0, 1))
            with open(os.path.join(d, "test_eval.json"), "w", encoding="utf-8") as f:
                json.dump(summ, f, indent=1, ensure_ascii=False)
            p = os.path.join(d, "test_per_object.csv")
            if os.path.exists(p):
                os.remove(p)
            append_csv(p, [obj_row(0, r) for r in per], OBJ_COLS)
            print(f"  seed {seed}: 시험 J {summ['J']:.4f} (env {summ['C_env']}, any {summ['C_any']}/{len(names)})"
                  f"  학습 J {best['J']:.4f}")
    finally:
        if pool:
            pool.close()
            pool.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_exp1.yaml")
    ap.add_argument("--layout", required=True, choices=["sym", "nonsym"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--budget", type=int, help="seed당 설계 평가 수 (기본: config cmaes.budget)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--objects", nargs="*", help="이 물체들만 (빠른 확인용)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--tag", default="", help="결과 폴더 이름 뒤에 붙임 (예: 빠른 확인 _quick)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    budget = args.budget or cfg["cmaes"]["budget"]
    names = included_objects(cfg, args.objects)
    run_root = os.path.join(cfg["runs_dir"], "exp1", args.layout + args.tag)
    print(f"실험 1 / {args.layout} / seeds {args.seeds} / 예산 {budget} / 물체 {len(names)}개 / "
          f"workers {args.workers} / config {config_hash(cfg)}")
    print(f"결과: {run_root}")
    pool = make_pool(cfg, args.layout, "train", args.workers)
    try:
        for seed in args.seeds:
            print(f"\n== seed {seed}")
            t0 = time.time()
            best = run_seed(cfg, args.layout, seed, budget, names, pool,
                            os.path.join(run_root, f"seed{seed:02d}"), args.resume)
            print(f"  최고: J {best['J']:.4f}, env {best['C_env']}, any {best['C_any']} — {best['describe']} "
                  f"({(time.time()-t0)/60:.1f} min)")
    finally:
        if pool:
            pool.close()
            pool.join()
    if not args.no_test:
        print("\n== 시험 자세 세트로 최고 설계 평가")
        test_eval(cfg, args.layout, args.seeds, names, args.workers, run_root)


if __name__ == "__main__":
    main()
