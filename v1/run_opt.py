"""CMA-ES 최적화: 실험 1 (기구학), 2 (패드, 실험 1 결과 고정), 3 (기구학 + 패드 동시). sym·nonsym 모두.

    python run_opt.py --exp 1 --layout sym    --seeds 0 1 2 3 4
    python run_opt.py --exp 2 --layout sym    --seeds 0 1 2 3 4      # 실험 1 같은 seed의 best.json 필요
    python run_opt.py --exp 3 --layout sym    --seeds 0 1 2 3 4
    (nonsym도 같은 방식)  끊기면 같은 명령에 --resume

seed마다 runs/exp<N>/<layout>/seedNN/:
    evals.csv, per_object.csv, cma_state.pkl, run_meta.json, best.json, best_gripper.xml,
    test_eval.json, test_per_object.csv
실험 2는 CMA 전에 대조군을 평가해 같은 evals.csv에 gen = -1로 적고 controls.json에도 저장
(실험 1 설계 + 패드 없음 / 평평한 패드 두께 스윕 / 시작 패드). 대조군 평가 수는 실험 2 예산에 포함.
실험 2의 best.json은 대조군까지 포함한 최고 → 순차 방법(1→2)의 최종 설계.
"""
import argparse
import json
import math
import os
import pickle
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from coopt import evaluate as ev  # noqa: E402
from coopt.config import (KIN_KEYS, cmaes_setting, config_hash, describe, design_to_K,  # noqa: E402
                          flat_pad, load_config, pad_keys, pad_x0, space, var_keys, vals_to_x,
                          x_to_vals)
from coopt.gripper import GripperTemplate  # noqa: E402
from coopt.runutil import (OBJ_COLS, append_csv, close_pool, included_objects, make_pool,  # noqa: E402
                           obj_row, run_dir)

SUMMARY_COLS = ["J", "C_env", "C_any", "coverage", "f_mean", "n_sim", "n_error", "cpu_s"]


def eval_cols(cfg, n_x):
    return (["eval_id", "gen", "label"] + [f"x{i}" for i in range(n_x)] + KIN_KEYS + pad_keys(cfg) +
            ["pad_gen", "L_p_mm", "L_d_mm"] + SUMMARY_COLS)


def base_design(cfg, exp, layout, seed, tag):
    """CMA가 바꾸지 않는 부분."""
    if exp == 2:
        p = os.path.join(run_dir(cfg, 1, layout, seed, tag), "best.json")
        if not os.path.exists(p):
            raise SystemExit(f"실험 2는 실험 1 결과가 필요합니다: {p}")
        with open(p, encoding="utf-8") as f:
            b = json.load(f)
        return {k: b["design"][k] for k in KIN_KEYS}, p
    return {}, None


def x0_design(cfg, exp, base):
    d = dict(base)
    if exp in (1, 3):
        d.update({k: float(cfg["x0"][k]) for k in KIN_KEYS})
    if exp in (2, 3):
        d.update(pad_x0(cfg))
    return d


def log_rows(designs, res, gen, keys, X):
    rows, orows, out = [], [], []
    for (did, des, label), x in zip(designs, X):
        summ, per = res[did]
        K = design_to_K(des)
        row = dict(eval_id=did, gen=gen, label=label)
        row.update(des)
        row.update(L_p_mm=round(K["L_p"] * 1000, 3), L_d_mm=round(K["L_d"] * 1000, 3),
                   pad_gen=des.get("pad_gen", ""))
        if x is not None:
            row.update({f"x{i}": round(float(v), 5) for i, v in enumerate(x)})
        row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in summ.items()})
        for k in list(des):
            if isinstance(des[k], float):
                row[k] = round(des[k], 4)
        rows.append(row)
        orows += [obj_row(did, r) for r in per]
        out.append((did, des, summ, label))
    return rows, orows, out


def run_seed(cfg, exp, layout, seed, names, pool, out_dir, resume, tag, popsize=None, budget=None):
    import cma
    os.makedirs(out_dir, exist_ok=True)
    keys = var_keys(exp, cfg)
    sp = space(cfg)
    pop0, bud0 = cmaes_setting(cfg, exp)
    popsize, budget = popsize or pop0, budget or bud0
    st_path = os.path.join(out_dir, "cma_state.pkl")
    ev_path = os.path.join(out_dir, "evals.csv")
    po_path = os.path.join(out_dir, "per_object.csv")
    cols = eval_cols(cfg, len(keys))
    base, base_src = base_design(cfg, exp, layout, seed, tag)

    def better(b, des, summ, did, gen, label):
        if b is None or summ["J"] > b["J"]:
            return dict(eval_id=did, gen=gen, label=label, design=des, J=summ["J"], C_env=summ["C_env"],
                        C_any=summ["C_any"], coverage=summ["coverage"])
        return b

    if resume and os.path.exists(st_path):
        with open(st_path, "rb") as f:
            st = pickle.load(f)
        es, n_eval, gen, best = st["es"], st["n_eval"], st["gen"], st["best"]
        print(f"  이어서: {n_eval}개 평가됨, {gen}세대")
    else:
        for p in (st_path, ev_path, po_path, os.path.join(out_dir, "controls.json")):
            if os.path.exists(p):
                os.remove(p)
        x0 = vals_to_x(x0_design(cfg, exp, base), keys, sp)
        es = cma.CMAEvolutionStrategy(list(x0), cfg["cmaes"]["sigma0"],
                                      {"bounds": [0, 1], "popsize": popsize, "seed": 1000 + seed,
                                       "verbose": -9})
        n_eval, gen, best = 0, 0, None
        with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
            json.dump(dict(experiment=f"exp{exp}", layout=layout, seed=seed, budget=budget, popsize=popsize,
                           variables=keys, base_design=base, base_from=base_src,
                           config_hash=config_hash(cfg), config=cfg["_config_path"], objects=names,
                           n_objects=len(names), pad=cfg["pad"] if exp > 1 else None,
                           versions=dict(python=platform.python_version(), numpy=np.__version__,
                                         mujoco=__import__("mujoco").__version__, cma=cma.__version__),
                           started=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=1, ensure_ascii=False)
        # 실험 2 대조군 (예산에 포함)
        if exp == 2:
            ctrl = [(0, dict(base), "ctrl_no_pad")]
            for h in cfg["pad"]["flat_sweep_mm"]:
                ctrl.append((len(ctrl), dict(base, **flat_pad(h)), f"ctrl_flat_{h:g}mm"))
            ctrl.append((len(ctrl), x0_design(cfg, 2, base), "ctrl_start_pad"))
            res = ev.evaluate_designs(pool, [(i, d) for i, d, _ in ctrl], names, cfg)
            rows, orows, out = log_rows(ctrl, res, -1, keys, [None] * len(ctrl))
            append_csv(ev_path, rows, cols)
            append_csv(po_path, orows, OBJ_COLS)
            for did, des, summ, label in out:
                best = better(best, des, summ, did, -1, label)
            n_eval = len(ctrl)
            with open(os.path.join(out_dir, "controls.json"), "w", encoding="utf-8") as f:
                json.dump([dict(label=l_, design=d_, **s_) for _, d_, s_, l_ in out], f, indent=1,
                          ensure_ascii=False)
            print("  대조군: " + ", ".join(f"{l_} J {s_['J']:.3f}" for _, _, s_, l_ in out))
    n_gen_total = gen + math.ceil(max(0, budget - n_eval) / popsize)
    while n_eval < budget:
        t0 = time.time()
        X = es.ask()
        designs = []
        for i, x in enumerate(X):
            d = dict(base)
            d.update(x_to_vals(x, keys, sp))
            designs.append((n_eval + i, d, "cma"))
        res = ev.evaluate_designs(pool, [(i, d) for i, d, _ in designs], names, cfg)
        es.tell(X, [-res[i][0]["J"] for i, _, _ in designs])
        rows, orows, out = log_rows(designs, res, gen, keys, X)
        for did, des, summ, label in out:
            best = better(best, des, summ, did, gen, label)
        append_csv(ev_path, rows, cols)
        append_csv(po_path, orows, OBJ_COLS)
        n_eval += len(designs)
        gen += 1
        with open(st_path, "wb") as f:
            pickle.dump(dict(es=es, n_eval=n_eval, gen=gen, best=best), f)
        gJ = max(r["J"] for r in rows)
        errs = sum(r["n_error"] for r in rows)
        print(f"  gen {gen:3d}/{n_gen_total}  평가 {n_eval:4d}/{budget}  세대 최고 J {gJ:.4f}  "
              f"전체 최고 J {best['J']:.4f} (env {best['C_env']}, any {best['C_any']}/{len(names)})  "
              f"sigma {es.sigma:.3f}  {time.time()-t0:.0f}s" + (f"  오류 {errs}" if errs else ""), flush=True)
    best.update(experiment=f"exp{exp}", layout=layout, seed=seed, describe=describe(best["design"]))
    with open(os.path.join(out_dir, "best.json"), "w", encoding="utf-8") as f:
        json.dump(best, f, indent=1, ensure_ascii=False)
    t = GripperTemplate(cfg["templates"][layout], layout)
    with open(os.path.join(out_dir, "best_gripper.xml"), "w", encoding="utf-8") as f:
        f.write(ev.gripper_xml(best["design"], cfg, keep_object=True, tmpl=t))
    return best


def test_eval(cfg, exp, layout, seeds, names, workers, tag):
    pool = make_pool(cfg, layout, "test", workers)
    try:
        for seed in seeds:
            d = run_dir(cfg, exp, layout, seed, tag)
            bp = os.path.join(d, "best.json")
            if not os.path.exists(bp):
                continue
            with open(bp, encoding="utf-8") as f:
                best = json.load(f)
            t0 = time.time()
            summ, per = ev.evaluate_designs(pool, [(0, best["design"])], names, cfg)[0]
            summ.update(experiment=f"exp{exp}", layout=layout, seed=seed, design=best["design"],
                        J_train=best["J"], wall_s=round(time.time() - t0, 1))
            with open(os.path.join(d, "test_eval.json"), "w", encoding="utf-8") as f:
                json.dump(summ, f, indent=1, ensure_ascii=False)
            p = os.path.join(d, "test_per_object.csv")
            if os.path.exists(p):
                os.remove(p)
            append_csv(p, [obj_row(0, r) for r in per], OBJ_COLS)
            print(f"  seed {seed}: 시험 J {summ['J']:.4f} (env {summ['C_env']}, any {summ['C_any']}/{len(names)})"
                  f"  학습 J {best['J']:.4f}")
    finally:
        close_pool(pool)


def main(argv=None, exp_default=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_exp1.yaml")
    ap.add_argument("--exp", type=int, choices=[1, 2, 3], default=exp_default, required=exp_default is None)
    ap.add_argument("--layout", required=True, choices=["sym", "nonsym"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--budget", type=int, help="seed당 설계 평가 수 (기본: 실험별 config 값)")
    ap.add_argument("--popsize", type=int)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--objects", nargs="*", help="이 물체들만 (빠른 확인용)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--tag", default="", help="결과 폴더 이름 뒤에 붙임 (실험 1·2·3 모두 같은 tag로)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    names = included_objects(cfg, args.objects)
    pop, bud = cmaes_setting(cfg, args.exp)
    pop, bud = args.popsize or pop, args.budget or bud
    print(f"실험 {args.exp} / {args.layout} / 변수 {len(var_keys(args.exp, cfg))}개 / seeds {args.seeds} / "
          f"예산 {bud} / popsize {pop} / 물체 {len(names)}개 / workers {args.workers} / "
          f"패드 {cfg['pad']['generator'] if args.exp > 1 else '-'} / config {config_hash(cfg)}")
    print(f"결과: {os.path.dirname(run_dir(cfg, args.exp, args.layout, 0, args.tag))}")
    pool = make_pool(cfg, args.layout, "train", args.workers)
    try:
        for seed in args.seeds:
            print(f"\n== seed {seed}")
            t0 = time.time()
            best = run_seed(cfg, args.exp, args.layout, seed, names, pool,
                            run_dir(cfg, args.exp, args.layout, seed, args.tag), args.resume, args.tag,
                            popsize=pop, budget=bud)
            print(f"  최고: J {best['J']:.4f}, env {best['C_env']}, any {best['C_any']} ({best['label']}) — "
                  f"{best['describe']} ({(time.time()-t0)/60:.1f} min)")
    finally:
        close_pool(pool)
    if not args.no_test:
        print("\n== 시험 자세 세트로 최고 설계 평가")
        test_eval(cfg, args.exp, args.layout, args.seeds, names, args.workers, args.tag)


if __name__ == "__main__":
    main()
