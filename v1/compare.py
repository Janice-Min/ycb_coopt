"""2×2 비교: 배치(sym, nonsym) × 방법(순차 1→2, 동시 3).

    python compare.py
    python compare.py --tag _quick

runs/exp1·2·3/<layout>/seedNN/ 를 읽어 runs/compare/ 에 저장:
    summary.csv     배치·방법·seed별: 최종 학습 J, 시험 J, C_env, C_any, E_target, AUC, 평가 수
    stats.json      배치마다 순차 vs 동시 (효과·효율 판정), 방법마다 sym vs nonsym
    per_object.csv  물체 × 배치 × 방법: 시험 세트 seed 평균 점수
    curves_<layout>.png, final.png
순차의 최종 설계 = 실험 2 best.json (대조군 '패드 없음' = 실험 1 최고 설계 포함).
순차의 학습 곡선 = 실험 1 평가들 뒤에 실험 2 평가들을 이어 붙인 best-so-far.
"""
import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from coopt.config import load_config  # noqa: E402
from coopt.runutil import read_csv, run_dir  # noqa: E402

LAYOUTS = ("sym", "nonsym")
METHODS = ("seq", "sim")
MLABEL = {"seq": "순차 (실험 1→2)", "sim": "동시 (실험 3)"}


def jload(p):
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load(cfg, tag):
    data = {}
    for lay in LAYOUTS:
        seeds = set()
        for e in (1, 2, 3):
            root = os.path.dirname(run_dir(cfg, e, lay, 0, tag))
            if os.path.isdir(root):
                seeds |= {int(d[4:]) for d in os.listdir(root) if d.startswith("seed")}
        for seed in sorted(seeds):
            d = {e: run_dir(cfg, e, lay, seed, tag) for e in (1, 2, 3)}
            J = {e: [float(r["J"]) for r in sorted(read_csv(os.path.join(d[e], "evals.csv")),
                                                   key=lambda r: int(r["eval_id"]))] for e in (1, 2, 3)}
            b = {e: jload(os.path.join(d[e], "best.json")) for e in (1, 2, 3)}
            t = {e: jload(os.path.join(d[e], "test_eval.json")) for e in (1, 2, 3)}
            to = {e: read_csv(os.path.join(d[e], "test_per_object.csv")) for e in (1, 2, 3)}
            if b[2] is not None:
                data[(lay, "seq", seed)] = dict(curve=J[1] + J[2], n1=len(J[1]), best=b[2], test=t[2],
                                                test_obj=to[2])
            if b[3] is not None:
                data[(lay, "sim", seed)] = dict(curve=J[3], n1=0, best=b[3], test=t[3], test_obj=to[3])
    return data


def efficiency(mE):
    """E_target 중앙값이 20 % 이상 적은 쪽. 둘 다 목표에 못 가면 판정 안 함."""
    a, b = mE["seq"], mE["sim"]
    if np.isinf(a) and np.isinf(b):
        return "둘 다 목표 미도달"
    if a <= 0.8 * b:
        return "seq"
    if b <= 0.8 * a:
        return "sim"
    return "차이 없음"


def bsf(c):
    return np.maximum.accumulate(c) if len(c) else np.array([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_exp1.yaml")
    ap.add_argument("--tag", default="")
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = os.path.join(cfg["runs_dir"], "compare" + args.tag)
    os.makedirs(out, exist_ok=True)
    data = load(cfg, args.tag)
    if not data:
        raise SystemExit("실험 2 또는 3 결과가 없습니다.")
    from scipy.stats import mannwhitneyu

    n_obj = None
    for v in data.values():
        if v["test_obj"]:
            n_obj = len(v["test_obj"])
    rows, stats = [], {"n_objects": n_obj, "layouts": {}, "methods": {}}
    for lay in LAYOUTS:
        runs = {m: [(k[2], v) for k, v in data.items() if k[0] == lay and k[1] == m] for m in METHODS}
        allJ = [max(v["curve"]) for m in METHODS for _, v in runs[m] if v["curve"]]
        if not allJ:
            continue
        target = 0.95 * max(allJ)
        B = max(len(v["curve"]) for m in METHODS for _, v in runs[m])
        for m in METHODS:
            for seed, v in runs[m]:
                c = bsf(np.array(v["curve"]))
                hit = np.where(c >= target)[0]
                cc = np.r_[c, np.full(max(0, B - len(c)), c[-1] if len(c) else 0)]
                v["E_target"] = int(hit[0] + 1) if len(hit) else float("inf")
                v["AUC"] = float(cc[:B].mean())
                t = v["test"] or {}
                rows.append(dict(layout=lay, method=m, seed=seed, n_evals=len(v["curve"]),
                                 J_train=round(v["best"]["J"], 5), J_test=round(t.get("J", np.nan), 5),
                                 C_env_test=t.get("C_env", ""), C_any_test=t.get("C_any", ""),
                                 E_target=v["E_target"], AUC=round(v["AUC"], 5),
                                 best_label=v["best"].get("label", ""), design=v["best"].get("describe", "")))
        st = dict(target_J=round(target, 5))
        g = {m: [v for _, v in runs[m] if v["test"]] for m in METHODS}
        if all(len(g[m]) >= 2 for m in METHODS) and n_obj:
            Js = {m: np.array([v["test"]["J"] for v in g[m]]) for m in METHODS}
            Es = {m: np.array([v["E_target"] for v in g[m]]) for m in METHODS}
            As = {m: np.array([v["AUC"] for v in g[m]]) for m in METHODS}
            dJ = float(np.median(Js["sim"]) - np.median(Js["seq"]))
            pJ = float(mannwhitneyu(Js["sim"], Js["seq"], alternative="two-sided").pvalue)
            pA = float(mannwhitneyu(As["seq"], As["sim"], alternative="two-sided").pvalue)
            mE = {m: float(np.median(Es[m])) for m in METHODS}
            st.update(J_test={m: Js[m].tolist() for m in METHODS},
                      median_J_test={m: float(np.median(Js[m])) for m in METHODS},
                      sim_minus_seq_objects=round(dJ * n_obj, 2), p_J=round(pJ, 4),
                      median_E_target=mE, AUC={m: As[m].tolist() for m in METHODS}, p_AUC=round(pA, 4),
                      effective=("sim" if dJ * n_obj >= 1 and pJ < args.alpha else
                                 "seq" if -dJ * n_obj >= 1 and pJ < args.alpha else "차이 없음"),
                      efficient=efficiency(mE))
        stats["layouts"][lay] = st
    for m in METHODS:
        Js = {lay: np.array([v["test"]["J"] for k, v in data.items() if k[0] == lay and k[1] == m and v["test"]])
              for lay in LAYOUTS}
        if all(len(Js[lay]) >= 2 for lay in LAYOUTS) and n_obj:
            d = float(np.median(Js["nonsym"]) - np.median(Js["sym"]))
            p = float(mannwhitneyu(Js["nonsym"], Js["sym"], alternative="two-sided").pvalue)
            stats["methods"][m] = dict(nonsym_minus_sym_objects=round(d * n_obj, 2), p=round(p, 4),
                                       median={lay: float(np.median(Js[lay])) for lay in LAYOUTS})
    import csv
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1, ensure_ascii=False, default=str)

    # 물체별
    objs = sorted({r["object"] for v in data.values() for r in v["test_obj"]})
    prow = []
    for o in objs:
        r_ = dict(object=o)
        for lay in LAYOUTS:
            for m in METHODS:
                vals = [float(r["s_o"]) for k, v in data.items() if k[0] == lay and k[1] == m
                        for r in v["test_obj"] if r["object"] == o]
                r_[f"{lay}_{m}"] = round(float(np.mean(vals)), 3) if vals else ""
        prow.append(r_)
    if prow:
        with open(os.path.join(out, "per_object.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(prow[0].keys()))
            w.writeheader()
            w.writerows(prow)

    # 출력
    print(f"{'layout':7s} {'method':5s} {'seed':>4s} {'evals':>5s} {'J_train':>8s} {'J_test':>8s} {'env':>4s} {'any':>4s} {'E_tgt':>6s}")
    for r in rows:
        print(f"{r['layout']:7s} {r['method']:5s} {r['seed']:4d} {r['n_evals']:5d} {r['J_train']:8.4f} "
              f"{r['J_test']:8.4f} {str(r['C_env_test']):>4s} {str(r['C_any_test']):>4s} {str(r['E_target']):>6s}")
    for lay, st in stats["layouts"].items():
        if "effective" in st:
            print(f"\n[{lay}] 시험 J 중앙값 순차 {st['median_J_test']['seq']:.4f} / 동시 {st['median_J_test']['sim']:.4f} "
                  f"(동시−순차 {st['sim_minus_seq_objects']:+.1f}개 물체, p {st['p_J']:.3f}) → 효과: {st['effective']}; "
                  f"E_target 중앙값 순차 {st['median_E_target']['seq']} / 동시 {st['median_E_target']['sim']} → 효율: {st['efficient']}")
    for m, st in stats["methods"].items():
        print(f"[{MLABEL[m]}] nonsym−sym {st['nonsym_minus_sym_objects']:+.1f}개 물체, p {st['p']:.3f}")

    # 그림
    try:
        import matplotlib
        matplotlib.use("Agg")
        logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        col = {"seq": "#1f77b4", "sim": "#d62728"}
        for lay in LAYOUTS:
            fig, ax = plt.subplots(figsize=(7, 4))
            n1s = []
            for m in METHODS:
                cs = []
                for k, v in data.items():
                    if k[0] == lay and k[1] == m and v["curve"]:
                        c = bsf(np.array(v["curve"]))
                        cs.append(c)
                        ax.plot(np.arange(1, len(c) + 1), c, color=col[m], alpha=0.25, lw=1)
                        if m == "seq":
                            n1s.append(v["n1"])
                if cs:
                    n = min(map(len, cs))
                    ax.plot(np.arange(1, n + 1), np.median([c[:n] for c in cs], axis=0), color=col[m], lw=2.2,
                            label=MLABEL[m])
            if n1s:
                ax.axvline(np.median(n1s), color="gray", ls="--", lw=1)
                ax.text(np.median(n1s), ax.get_ylim()[0], " 실험 1→2", color="gray", va="bottom", fontsize=8)
            ax.set_title(lay)
            ax.set_xlabel("누적 설계 평가 수")
            ax.set_ylabel("최고 J (학습 후보)")
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"curves_{lay}.png"), dpi=150)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        xt = []
        for i, (lay, m) in enumerate([(lay, m) for lay in LAYOUTS for m in METHODS]):
            v = [d_["test"]["J"] for k, d_ in data.items() if k[0] == lay and k[1] == m and d_["test"]]
            ax.scatter(np.full(len(v), i) + np.linspace(-0.08, 0.08, max(len(v), 1))[:len(v)], v, color=col[m], s=40)
            if v:
                ax.hlines(np.median(v), i - 0.2, i + 0.2, color=col[m], lw=2)
            xt.append(f"{lay}\n{MLABEL[m]}")
        ax.set_xticks(range(len(xt)), xt, fontsize=8)
        ax.set_ylabel("시험 J (seed별 최종 설계)")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "final.png"), dpi=150)
        plt.close(fig)
    except Exception as e:
        print("그림 생략:", e)
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
