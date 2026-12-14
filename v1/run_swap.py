"""Swap 분석: 실험 1·2·3의 기구학(K)과 패드(P)를 바꿔 끼워 시험 세트로 평가.

    python run_swap.py --layout sym    --seeds 0 1 2 3 4
    python run_swap.py --layout nonsym --seeds 0 1 2 3 4

seed마다 8칸: 기구학 {K1 = 실험 1 최고, K3 = 실험 3 최고} × 패드 {없음, 평평(실험 2 대조군 최고 두께), P2, P3}
상호작용 I = [J(K3,P3) − J(K3,없음)] − [J(K1,P3) − J(K1,없음)]
  I > 0: K3는 '패드를 전제로 한' 기구학 (기구학과 패드가 결합) → 동시 최적화가 이득을 보는 원인
이미 있는 시험 결과(K1+없음 = 실험 1, K1+P2 = 실험 2, K3+P3 = 실험 3)는 다시 쓰고 나머지만 평가.
결과: runs/swap/<layout>/swap.csv, swap_summary.json, swap.png
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from coopt import evaluate as ev  # noqa: E402
from coopt.config import KIN_KEYS, load_config  # noqa: E402
from coopt.runutil import append_csv, close_pool, included_objects, make_pool, run_dir  # noqa: E402

PADS = ("none", "flat", "P2", "P3")


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def pad_part(design):
    return {k: v for k, v in design.items() if k[:2] in ("p_", "d_") or k == "pad_gen"}


def same(a, b):
    ka = set(a) | set(b)
    return all(abs(float(a.get(k, np.nan)) - float(b.get(k, np.nan))) < 1e-9 if k != "pad_gen"
               else a.get(k) == b.get(k) for k in ka)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_exp1.yaml")
    ap.add_argument("--layout", required=True, choices=["sym", "nonsym"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--objects", nargs="*")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    names = included_objects(cfg, args.objects)
    out = os.path.join(cfg["runs_dir"], "swap" + args.tag, args.layout)
    os.makedirs(out, exist_ok=True)

    jobs, known, cells = [], {}, {}
    for seed in args.seeds:
        d = {e: run_dir(cfg, e, args.layout, seed, args.tag) for e in (1, 2, 3)}
        if not all(os.path.exists(os.path.join(d[e], "best.json")) for e in (1, 2, 3)):
            print(f"seed {seed}: 실험 1·2·3 결과가 모두 있어야 합니다 — 건너뜀")
            continue
        b = {e: jload(os.path.join(d[e], "best.json"))["design"] for e in (1, 2, 3)}
        ctrl = jload(os.path.join(d[2], "controls.json"))
        flat = max((c for c in ctrl if c["label"].startswith("ctrl_flat")), key=lambda c: c["J"])
        K = {"K1": {k: b[1][k] for k in KIN_KEYS}, "K3": {k: b[3][k] for k in KIN_KEYS}}
        P = {"none": {}, "flat": pad_part(flat["design"]), "P2": pad_part(b[2]), "P3": pad_part(b[3])}
        tests = {e: os.path.join(d[e], "test_eval.json") for e in (1, 2, 3)}
        for kn, kv in K.items():
            for pn in PADS:
                des = dict(kv, **P[pn])
                cells[(seed, kn, pn)] = des
                hit = None
                for e in (1, 2, 3):
                    if os.path.exists(tests[e]):
                        t = jload(tests[e])
                        if same(t["design"], des):
                            hit = t
                if hit:
                    known[(seed, kn, pn)] = hit
                else:
                    jobs.append(((seed, kn, pn), des))
        print(f"seed {seed}: 평평 대조군 최고 {flat['label']}, P2 {'없음' if not P['P2'] else '있음'}")
    print(f"평가할 칸 {len(jobs)}개 (재사용 {len(known)}개), 시험 세트, 물체 {len(names)}개")
    pool = make_pool(cfg, args.layout, "test", args.workers)
    t0 = time.time()
    try:
        res = ev.evaluate_designs(pool, [(i, des) for i, (_, des) in enumerate(jobs)], names, cfg)
    finally:
        close_pool(pool)
    for i, (key, _) in enumerate(jobs):
        known[key] = res[i][0]
    print(f"평가 {time.time()-t0:.0f}s")

    rows = []
    for (seed, kn, pn), s in sorted(known.items()):
        rows.append(dict(seed=seed, K=kn, pad=pn, J=round(s["J"], 5), C_env=s["C_env"], C_any=s["C_any"]))
    p = os.path.join(out, "swap.csv")
    if os.path.exists(p):
        os.remove(p)
    append_csv(p, rows, ["seed", "K", "pad", "J", "C_env", "C_any"])
    seeds = sorted({r["seed"] for r in rows})
    Jm = {(r["seed"], r["K"], r["pad"]): r["J"] for r in rows}
    inter = {s: Jm[(s, "K3", "P3")] - Jm[(s, "K3", "none")] - (Jm[(s, "K1", "P3")] - Jm[(s, "K1", "none")])
             for s in seeds}
    med = {f"{kn}+{pn}": float(np.median([Jm[(s, kn, pn)] for s in seeds])) for kn in ("K1", "K3") for pn in PADS}
    summ = dict(layout=args.layout, seeds=seeds, median_J=med,
                interaction_I={str(k): round(v, 5) for k, v in inter.items()},
                median_I=float(np.median(list(inter.values()))) if inter else None,
                strongest_coupling_seeds=[s for s in seeds if Jm[(s, "K3", "none")] < Jm[(s, "K1", "none")]
                                          and Jm[(s, "K3", "P3")] > Jm[(s, "K1", "P2")]])
    with open(os.path.join(out, "swap_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1, ensure_ascii=False)
    print(f"\n시험 J 중앙값 ({args.layout}, seed {seeds})")
    print(f"{'':4s}" + "".join(f"{pn:>9s}" for pn in PADS))
    for kn in ("K1", "K3"):
        print(f"{kn:4s}" + "".join(f"{med[f'{kn}+{pn}']:9.4f}" for pn in PADS))
    print(f"상호작용 I: {summ['interaction_I']} (중앙값 {summ['median_I']})")
    print(f"결합이 가장 강한 경우(K3 패드 없이 더 나쁜데 K3+P3 > K1+P2) seed: {summ['strongest_coupling_seeds']}")
    try:
        import logging
        import matplotlib
        matplotlib.use("Agg")
        logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
        import matplotlib.pyplot as plt
        M = np.array([[med[f"{kn}+{pn}"] for pn in PADS] for kn in ("K1", "K3")])
        fig, ax = plt.subplots(figsize=(5, 2.6))
        im = ax.imshow(M, cmap="viridis")
        for i in range(2):
            for j in range(4):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="w", fontsize=9)
        ax.set_xticks(range(4), PADS)
        ax.set_yticks(range(2), ["K1", "K3"])
        ax.set_title(f"{args.layout}: test J median")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "swap.png"), dpi=150)
        plt.close(fig)
    except Exception as e:
        print("그림 생략:", e)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
