"""[Stage 2-2] 분석: 효과·효율·배치·민감도·범주·교대 기구학 이동 (설계 문서 '분석 계획' 그대로).

실행 (ycb_coopt 폴더에서, select_final.py 다음)
    python v2/compare_v2.py
    python v2/compare_v2.py --layouts sym --seeds 0-4          # 중간 결과 (seed 0-4만)

옵션
    --layouts   sym nonsym 중 (기본 둘 다)
    --methods   seq alt sim 중 (기본 셋 다)
    --seeds     0-9
    --tag       run 폴더 이름 뒤 tag
    --out       결과 폴더 (기본 v2/runs/compare)
    --n-objects J를 물체 수로 바꿀 때 곱하는 수 (기본 = run의 물체 수, 보통 78)

판정 (config analysis)
    효과: 비교 3쌍(동시−순차, 동시−교대, 교대−순차). Hodges–Lehmann 차이 × 물체 수,
          seed 재표집 bootstrap 95 % CI(n_boot), Mann–Whitney 양측 + Holm 보정
          → 차이 ≥ min_objects, CI 하한 > 0, 보정 p < alpha 이면 "앞선다"
    효율: 고정 예산(analysis.budgets + B) best-so-far 중앙값과 CI,
          도달 평가 수 = X가 Y의 최종 학습 J 중앙값에 처음 닿은 평가 번호 (seed별, 못 닿으면 ∞)
          → 중앙값 ≤ efficiency_ratio × B 이면 "더 효율적". 보조: AUC(예산 전체 best-so-far 평균)
    배치: 방법마다 sym − nonsym (HL, CI, Mann–Whitney, 방법 3개에 Holm)
    민감도: w_tip × k 조합마다 방법별 시험 J 중앙값과 순위가 주 설정과 같은지, 범주 균형 J_cat
결과 (--out)
    summary.csv, effect.csv, efficiency.csv, layout.csv, sensitivity.csv, category.csv, alt_moves.csv,
    per_object.csv, stats.json, curves_<layout>.png, report.md
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import coopt_v2  # noqa: E402,F401  (v1 폴더의 coopt를 찾아 sys.path에 넣음 — coopt_v2/__init__.py)

import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from coopt_v2.config2 import KIN_KEYS, load_config2  # noqa: E402
from coopt_v2.runutil2 import (METHOD_NAME, METHODS, append_csv, parse_seeds, read_csv,  # noqa: E402
                               read_json, run_dir2, write_json)

PAIRS = [("sim", "seq"), ("sim", "alt"), ("alt", "seq")]


def hl(x, y):
    """Hodges–Lehmann: 모든 쌍 차이 x_i − y_j의 중앙값."""
    return float(np.median(np.subtract.outer(np.asarray(x), np.asarray(y))))


def boot_ci(x, y, n_boot, rng, stat=hl):
    x, y = np.asarray(x), np.asarray(y)
    vals = [stat(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def boot_median_ci(x, n_boot, rng):
    x = np.asarray(x)
    vals = [np.median(rng.choice(x, len(x))) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mw(x, y):
    if len(x) < 2 or len(y) < 2 or (np.ptp(np.r_[x, y]) == 0):
        return float("nan")
    return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)


def holm(ps):
    idx = [i for i, p in enumerate(ps) if p == p]
    order = sorted(idx, key=lambda i: ps[i])
    m, out, run = len(order), [float("nan")] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        out[i] = run
    return out


def verdict(diff_obj, lo_obj, hi_obj, p_adj, ac, a, b):
    if p_adj == p_adj and p_adj < ac["alpha"]:
        if diff_obj >= ac["min_objects"] and lo_obj > 0:
            return f"{a} 앞섬"
        if diff_obj <= -ac["min_objects"] and hi_obj < 0:
            return f"{b} 앞섬"
    return "차이 없음"


def bsf_curve(run_dir):
    rows = sorted(read_csv(os.path.join(run_dir, "evals.csv")), key=lambda r: int(r["eval_id"]))
    return np.maximum.accumulate(np.array([float(r["J"]) for r in rows])) if rows else np.zeros(0)


def best_at_phase_end(run_dir, phase):
    rows = sorted(read_csv(os.path.join(run_dir, "evals.csv")), key=lambda r: int(r["eval_id"]))
    last = max((i for i, r in enumerate(rows) if r["phase"] == phase), default=None)
    if last is None:
        return None
    best = max(rows[:last + 1], key=lambda r: float(r["J"]))
    return {k: float(best[k]) for k in KIN_KEYS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_v2.yaml"))
    ap.add_argument("--layouts", nargs="+", default=["sym", "nonsym"], choices=["sym", "nonsym"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--seeds", nargs="+", default=["0-9"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--out")
    ap.add_argument("--n-objects", type=float)
    args = ap.parse_args()
    cfg = load_config2(args.config)
    ac = cfg["analysis"]
    out = args.out or os.path.join(cfg["runs_dir"], "compare")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    nb = int(ac["n_boot"])
    seeds = parse_seeds(args.seeds)

    # ---- 읽기
    data = {}   # (layout, method) → [run dict]
    for lay in args.layouts:
        for m in args.methods:
            for s in seeds:
                d = run_dir2(cfg, lay, m, s, args.tag)
                p = os.path.join(d, "test_eval.json")
                if not os.path.exists(p):
                    continue
                te = read_json(p)
                data.setdefault((lay, m), []).append(dict(seed=s, dir=d, test=te, curve=bsf_curve(d)))
    if not data:
        raise SystemExit("test_eval.json이 있는 run이 없습니다 (select_final.py 먼저).")
    n_obj = args.n_objects or next(iter(data.values()))[0]["test"]["n_objects"]
    rep = ["# v2 비교 결과", "", f"물체 {n_obj:g}개 기준 (차이는 J × 물체 수 = 물체 수 환산)", ""]
    stats = {}

    # ---- summary
    srows = []
    for (lay, m), runs in sorted(data.items()):
        for r in runs:
            te = r["test"]
            row = dict(layout=lay, method=m, seed=r["seed"], J_test=te["J"], J_val=te["J_val"], J_train=te["J_train"],
                       gap=te["J_train"] - te["J"], C_any=te["C_any"], C_half=te["C_half"], J_cat=te["J_cat"])
            row.update({k: te["design"][k] for k in KIN_KEYS})
            srows.append(row)
    write_rows(os.path.join(out, "summary.csv"), srows)

    # ---- 효과 (RQ1)
    erows = []
    for lay in args.layouts:
        rep += [f"## {lay}", "", "### 효과 (시험 J)", "",
                "| 방법 | seed 수 | 시험 J 중앙값 | 물체 수 | 학습−시험 간극 중앙값 |", "| --- | --- | --- | --- | --- |"]
        for m in args.methods:
            runs = data.get((lay, m), [])
            if runs:
                J = [r["test"]["J"] for r in runs]
                gap = [r["test"]["J_train"] - r["test"]["J"] for r in runs]
                rep.append(f"| {METHOD_NAME[m]} | {len(J)} | {np.median(J):.4f} | {np.median(J)*n_obj:.1f} | "
                           f"{np.median(gap)*n_obj:.1f}개 |")
        res, ps = [], []
        for a, b in PAIRS:
            if (lay, a) not in data or (lay, b) not in data:
                continue
            x = [r["test"]["J"] for r in data[(lay, a)]]
            y = [r["test"]["J"] for r in data[(lay, b)]]
            lo, hi = boot_ci(x, y, nb, rng)
            res.append(dict(layout=lay, a=a, b=b, n_a=len(x), n_b=len(y), hl_obj=hl(x, y) * n_obj,
                            ci_lo_obj=lo * n_obj, ci_hi_obj=hi * n_obj, p=mw(x, y)))
            ps.append(res[-1]["p"])
        for r_, pa in zip(res, holm(ps)):
            r_["p_holm"] = pa
            r_["verdict"] = verdict(r_["hl_obj"], r_["ci_lo_obj"], r_["ci_hi_obj"], pa, ac,
                                    METHOD_NAME[r_["a"]], METHOD_NAME[r_["b"]])
        erows += res
        if res:
            rep += ["", "| 비교 | 차이 (물체 수, HL) | 95 % CI | p | Holm p | 판정 |", "| --- | --- | --- | --- | --- | --- |"]
            rep += [f"| {METHOD_NAME[r_['a']]} − {METHOD_NAME[r_['b']]} | {r_['hl_obj']:+.1f} | "
                    f"[{r_['ci_lo_obj']:+.1f}, {r_['ci_hi_obj']:+.1f}] | {r_['p']:.3f} | {r_['p_holm']:.3f} | "
                    f"{r_['verdict']} |" for r_ in res]
        stats.setdefault(lay, {})["effect"] = res

        # ---- 효율 (RQ2)
        curves = {m: [r["curve"] for r in data.get((lay, m), []) if len(r["curve"])] for m in args.methods}
        Bs = [len(c) for cs in curves.values() for c in cs]
        if Bs:
            B = min(Bs)
            budgets = sorted({b for b in ac["budgets"] if b < B} | {B})
            rep += ["", "### 효율 (학습 J best-so-far)", "",
                    "| 방법 | " + " | ".join(f"{b}번째" for b in budgets) + " | AUC |",
                    "| --- | " + " | ".join("---" for _ in budgets) + " | --- |"]
            eff_rows = []
            for m, cs in curves.items():
                if not cs:
                    continue
                cells = []
                for b in budgets:
                    v = [c[b - 1] for c in cs]
                    lo, hi = boot_median_ci(v, nb, rng)
                    cells.append(f"{np.median(v):.3f} [{lo:.3f}, {hi:.3f}]")
                    eff_rows.append(dict(layout=lay, method=m, kind="fixed_budget", budget=b,
                                         median=float(np.median(v)), ci_lo=lo, ci_hi=hi))
                auc = [float(np.mean(c[:B])) for c in cs]
                eff_rows.append(dict(layout=lay, method=m, kind="auc", budget=B, median=float(np.median(auc))))
                rep.append(f"| {METHOD_NAME[m]} | " + " | ".join(cells) + f" | {np.median(auc):.3f} |")
            rep += ["", "도달 평가 수: X가 Y의 최종 학습 J 중앙값에 처음 닿은 평가 번호 (seed별 중앙값, 못 닿은 seed 수)", "",
                    "| X → Y의 최종값 | 목표 J | 중앙값 | 못 닿음 | 판정 |", "| --- | --- | --- | --- | --- |"]
            for a, b in PAIRS + [(y, x) for x, y in PAIRS]:
                if not curves.get(a) or not curves.get(b):
                    continue
                target = float(np.median([c[B - 1] for c in curves[b]]))
                reach = [int(np.argmax(c[:B] >= target)) + 1 if (c[:B] >= target).any() else np.inf for c in curves[a]]
                med = float(np.median(reach))
                v = (f"{METHOD_NAME[a]}가 더 효율적" if med <= ac["efficiency_ratio"] * B else "—")
                eff_rows.append(dict(layout=lay, method=a, kind=f"reach_{b}", budget=B, median=med,
                                     n_not_reached=int(np.sum(np.isinf(reach))), target=target, verdict=v))
                rep.append(f"| {METHOD_NAME[a]} → {METHOD_NAME[b]} | {target:.3f} | "
                           f"{'∞' if np.isinf(med) else f'{med:.0f}'} / {B} | {int(np.sum(np.isinf(reach)))} | {v} |")
            write_rows(os.path.join(out, f"efficiency_{lay}.csv"), eff_rows)
            stats[lay]["efficiency"] = eff_rows
            plot_curves(curves, B, lay, os.path.join(out, f"curves_{lay}.png"))

        # ---- 민감도
        main_k, main_w = f"k{cfg['score']['k']}", f"w{cfg['score']['w_tip']:g}"
        sens, rank_main = [], None
        combos = [(kk, ww) for kk in next(iter(data.values()))[0]["test"]["J_table"]
                  for ww in next(iter(data.values()))[0]["test"]["J_table"][kk]]
        for kk, ww in combos + [("J_cat", "")]:
            med = {}
            for m in args.methods:
                runs = data.get((lay, m), [])
                if runs:
                    vals = [r["test"]["J_cat"] if kk == "J_cat" else r["test"]["J_table"][kk][ww] for r in runs]
                    med[m] = float(np.median(vals))
            order = " > ".join(METHOD_NAME[m] for m in sorted(med, key=lambda m: -med[m]))
            if kk == main_k and ww == main_w:
                rank_main = order
            sens.append(dict(layout=lay, setting=f"{kk} {ww}".strip(), order=order,
                             **{f"median_{m}": v for m, v in med.items()}))
        for s_ in sens:
            s_["same_as_main"] = int(s_["order"] == rank_main)
        write_rows(os.path.join(out, f"sensitivity_{lay}.csv"), sens)
        rep += ["", f"### 민감도 (주 설정 {main_k} {main_w}: {rank_main})", "",
                "| 설정 | 순위 | 주 설정과 같음 |", "| --- | --- | --- |"]
        rep += [f"| {s_['setting']} | {s_['order']} | {'예' if s_['same_as_main'] else '아니오'} |" for s_ in sens]

        # ---- 범주
        crow = []
        cats = sorted({c for runs in data.values() for r in runs for c in r["test"].get("categories", {})})
        for m in args.methods:
            runs = data.get((lay, m), [])
            if runs:
                row = dict(layout=lay, method=m)
                for c in cats:
                    v = [r["test"]["categories"][c]["mean"] for r in runs if c in r["test"].get("categories", {})]
                    row[c] = round(float(np.median(v)), 4) if v else ""
                crow.append(row)
        if crow:
            write_rows(os.path.join(out, f"category_{lay}.csv"), crow)
            rep += ["", "### 범주별 평균 s_o (seed 중앙값)", "", "| 방법 | " + " | ".join(cats) + " |",
                    "| --- | " + " | ".join("---" for _ in cats) + " |"]
            rep += [f"| {METHOD_NAME[r_['method']]} | " + " | ".join(f"{r_[c]}" for c in cats) + " |" for r_ in crow]

        # ---- 교대: 라운드별 기구학 이동
        mv = []
        for r in data.get((lay, "alt"), []):
            k1, k2 = best_at_phase_end(r["dir"], "K1"), best_at_phase_end(r["dir"], "K2")
            if k1 and k2:
                mv.append(dict(layout=lay, seed=r["seed"], **{f"d_{k}": k2[k] - k1[k] for k in KIN_KEYS},
                               **{f"K1_{k}": k1[k] for k in KIN_KEYS}))
        if mv:
            write_rows(os.path.join(out, f"alt_moves_{lay}.csv"), mv)
            rep += ["", "### 교대: K1 끝 → K2 끝 기구학 변화 (seed 중앙값)", ""]
            rep += [f"- {k}: {np.median([x['d_'+k] for x in mv]):+.2f}" for k in KIN_KEYS]
        rep.append("")

    write_rows(os.path.join(out, "effect.csv"), erows)

    # ---- 배치 (RQ0)
    lrows = []
    if len(args.layouts) == 2:
        ps = []
        for m in args.methods:
            if ("sym", m) in data and ("nonsym", m) in data:
                x = [r["test"]["J"] for r in data[("sym", m)]]
                y = [r["test"]["J"] for r in data[("nonsym", m)]]
                lo, hi = boot_ci(x, y, nb, rng)
                lrows.append(dict(method=m, hl_obj=hl(x, y) * n_obj, ci_lo_obj=lo * n_obj, ci_hi_obj=hi * n_obj,
                                  p=mw(x, y)))
                ps.append(lrows[-1]["p"])
        for r_, pa in zip(lrows, holm(ps)):
            r_["p_holm"] = pa
            r_["verdict"] = verdict(r_["hl_obj"], r_["ci_lo_obj"], r_["ci_hi_obj"], pa, ac, "sym", "nonsym")
        if lrows:
            write_rows(os.path.join(out, "layout.csv"), lrows)
            rep += ["## 배치 (sym − nonsym)", "", "| 방법 | 차이 (물체 수) | 95 % CI | p | Holm p | 판정 |",
                    "| --- | --- | --- | --- | --- | --- |"]
            rep += [f"| {METHOD_NAME[r_['method']]} | {r_['hl_obj']:+.1f} | [{r_['ci_lo_obj']:+.1f}, "
                    f"{r_['ci_hi_obj']:+.1f}] | {r_['p']:.3f} | {r_['p_holm']:.3f} | {r_['verdict']} |" for r_ in lrows]
    stats["layout"] = lrows

    # ---- 물체별
    po = {}
    for (lay, m), runs in data.items():
        for r in runs:
            for row in read_csv(os.path.join(r["dir"], "test_per_object.csv")):
                po.setdefault(row["object"], {}).setdefault(f"{lay}_{m}", []).append(float(row["s_o"]))
    cols = sorted({k for v in po.values() for k in v})
    write_rows(os.path.join(out, "per_object.csv"),
               [dict(object=o, **{c: round(float(np.mean(v[c])), 4) if c in v else "" for c in cols})
                for o, v in sorted(po.items())])
    write_json(os.path.join(out, "stats.json"), stats)
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"\n저장: {out}")


def write_rows(path, rows):
    if os.path.exists(path):
        os.remove(path)
    if rows:
        cols = []
        for r in rows:
            cols += [k for k in r if k not in cols]
        append_csv(path, rows, cols)


def plot_curves(curves, B, lay, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, cs in curves.items():
        if not cs:
            continue
        A = np.array([c[:B] for c in cs])
        x = np.arange(1, B + 1)
        ax.plot(x, np.median(A, axis=0), label=f"{m} (n={len(cs)})")
        ax.fill_between(x, np.percentile(A, 25, axis=0), np.percentile(A, 75, axis=0), alpha=0.2)
    ax.set_xlabel("design evaluations")
    ax.set_ylabel("best-so-far training J (median, IQR)")
    ax.set_title(f"{lay}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
