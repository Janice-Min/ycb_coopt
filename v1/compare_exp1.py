"""실험 1만으로 본 sym vs nonsym 비교 (패드 없음). 2×2 전체 비교는 compare.py.

    python compare_exp1.py
    python compare_exp1.py --min-objects 3 --alpha 0.05

runs/exp1/{sym,nonsym}/seedNN/ 의 best.json, test_eval.json, evals.csv, test_per_object.csv를 읽어
runs/exp1/compare/ 에 저장:
    summary.csv            seed별 학습·시험 J, C_env, C_any, 설계값
    layout_decision.json   판정 규칙과 결과 (실험 2·3 시작 전에 확정)
    per_object_test.csv    물체 × 배치: 시험 세트에서 env / tip / 실패 seed 수
    curves.png, final.png, objects.png
판정 규칙(설계 문서 4절): nonsym이 시험 J 중앙값으로 물체 --min-objects개 이상 높고
    Mann–Whitney U p < --alpha 이면 nonsym, 아니면 sym.
    (설계 문서의 "평평한 패드" 조건(b)는 패드 코드가 준비되면 추가)
"""
import argparse
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from coopt.config import load_config  # noqa: E402

LAYOUTS = ("sym", "nonsym")
LABEL = {"sym": "1-N sym (나란한)", "nonsym": "1-S nonsym (엇갈린)"}


def read_csv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_runs(root):
    runs = {}
    for lay in LAYOUTS:
        runs[lay] = []
        for d in sorted(glob.glob(os.path.join(root, lay, "seed*"))):
            item = dict(seed=int(os.path.basename(d)[4:]), dir=d)
            for k, fn in (("best", "best.json"), ("test", "test_eval.json")):
                p = os.path.join(d, fn)
                if os.path.exists(p):
                    with open(p, encoding="utf-8") as f:
                        item[k] = json.load(f)
            p = os.path.join(d, "evals.csv")
            item["evals"] = read_csv(p) if os.path.exists(p) else []
            p = os.path.join(d, "test_per_object.csv")
            item["test_obj"] = read_csv(p) if os.path.exists(p) else []
            if "best" in item:
                runs[lay].append(item)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_exp1.yaml")
    ap.add_argument("--min-objects", type=float, default=3)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = os.path.join(cfg["runs_dir"], "exp1")
    out = os.path.join(root, "compare" + args.tag)
    os.makedirs(out, exist_ok=True)
    runs = load_runs(root)

    # ---- seed별 요약
    rows = []
    for lay in LAYOUTS:
        for it in runs[lay]:
            b, t = it["best"], it.get("test", {})
            rows.append(dict(layout=lay, seed=it["seed"], J_train=round(b["J"], 5), C_env_train=b["C_env"],
                             C_any_train=b["C_any"], J_test=round(t.get("J", np.nan), 5),
                             C_env_test=t.get("C_env", ""), C_any_test=t.get("C_any", ""),
                             n_evals=len(it["evals"]),
                             **{k: round(v, 3) for k, v in b["design"].items()}))
    if not rows:
        raise SystemExit(f"결과가 없습니다: {root}")
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{'layout':7s} {'seed':>4s} {'J_train':>8s} {'J_test':>8s} {'env':>4s} {'any':>4s}  설계")
    for r in rows:
        print(f"{r['layout']:7s} {r['seed']:4d} {r['J_train']:8.4f} {r['J_test']:8.4f} {str(r['C_env_test']):>4s} "
              f"{str(r['C_any_test']):>4s}  L {r['L_total_mm']:.1f} ρ {r['ratio']:.3f} G {r['G_mm']:.1f} θ {r['th_open_deg']:.1f}")

    # ---- 배치 판정
    n_obj = None
    for lay in LAYOUTS:
        for it in runs[lay]:
            if it["test_obj"]:
                n_obj = len(it["test_obj"])
    Jt = {lay: np.array([it["test"]["J"] for it in runs[lay] if "test" in it]) for lay in LAYOUTS}
    dec = dict(rule=f"nonsym 선택 조건: 시험 J 중앙값 차이 ≥ {args.min_objects}개 물체 (= {args.min_objects}/N) "
                    f"그리고 Mann-Whitney U p < {args.alpha}. 아니면 sym.",
               n_objects=n_obj, J_test={k: v.tolist() for k, v in Jt.items()},
               note="설계 문서의 조건 (b) 평평한 패드 비교는 패드 코드 준비 후 추가")
    if all(len(v) >= 2 for v in Jt.values()) and n_obj:
        from scipy.stats import mannwhitneyu
        diff = float(np.median(Jt["nonsym"]) - np.median(Jt["sym"]))
        p = float(mannwhitneyu(Jt["nonsym"], Jt["sym"], alternative="two-sided").pvalue)
        diff_obj = diff * n_obj
        choose = "nonsym" if (diff_obj >= args.min_objects and p < args.alpha) else "sym"
        dec.update(median_diff_J=round(diff, 5), median_diff_objects=round(diff_obj, 2), p_value=round(p, 4),
                   chosen=choose)
        print(f"\n시험 J 중앙값: sym {np.median(Jt['sym']):.4f}, nonsym {np.median(Jt['nonsym']):.4f} "
              f"→ 차이 {diff_obj:+.1f}개 물체, p = {p:.3f} → 선택: {choose}")
        if min(len(v) for v in Jt.values()) < 5:
            print("  (seed가 5개 미만이라 검정력이 낮음)")
    else:
        dec["chosen"] = None
        print("\n두 배치 모두 시험 결과가 2개 이상 있어야 판정합니다.")
    with open(os.path.join(out, "layout_decision.json"), "w", encoding="utf-8") as f:
        json.dump(dec, f, indent=1, ensure_ascii=False)

    # ---- 물체 × 배치 (시험)
    objs = sorted({r["object"] for lay in LAYOUTS for it in runs[lay] for r in it["test_obj"]})
    tab = []
    for o in objs:
        row = dict(object=o)
        for lay in LAYOUTS:
            ks = [r["best_kind"] if float(r["s_o"]) > 0 else "fail" for it in runs[lay]
                  for r in it["test_obj"] if r["object"] == o]
            row[f"{lay}_env"] = sum(k == "env" for k in ks)
            row[f"{lay}_tip"] = sum(k == "tip" for k in ks)
            row[f"{lay}_fail"] = sum(k == "fail" for k in ks)
            reasons = [r["best_reason"] for it in runs[lay] for r in it["test_obj"]
                       if r["object"] == o and r["best_reason"]]
            row[f"{lay}_reasons"] = ";".join(sorted(set(reasons)))
        tab.append(row)
    if tab:
        with open(os.path.join(out, "per_object_test.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(tab[0].keys()))
            w.writeheader()
            w.writerows(tab)

    # ---- 그림
    try:
        import logging
        import matplotlib
        matplotlib.use("Agg")
        logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        col = {"sym": "#1f77b4", "nonsym": "#d62728"}
        fig, ax = plt.subplots(figsize=(7, 4))
        for lay in LAYOUTS:
            curves = []
            for it in runs[lay]:
                J = np.maximum.accumulate([float(r["J"]) for r in it["evals"]])
                curves.append(J)
                ax.plot(np.arange(1, len(J) + 1), J, color=col[lay], alpha=0.25, lw=1)
            if curves:
                n = min(map(len, curves))
                ax.plot(np.arange(1, n + 1), np.median([c[:n] for c in curves], axis=0), color=col[lay],
                        lw=2.2, label=LABEL[lay])
        ax.set_xlabel("설계 평가 수")
        ax.set_ylabel("최고 J (학습 후보)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "curves.png"), dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 4))
        for i, lay in enumerate(LAYOUTS):
            v = Jt[lay]
            ax.scatter(np.full(len(v), i) + np.linspace(-0.08, 0.08, max(len(v), 1))[:len(v)], v,
                       color=col[lay], s=40)
            if len(v):
                ax.hlines(np.median(v), i - 0.2, i + 0.2, color=col[lay], lw=2)
        ax.set_xticks([0, 1], [LABEL[k] for k in LAYOUTS])
        ax.set_ylabel("시험 J (seed별 최고 설계)")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "final.png"), dpi=150)
        plt.close(fig)

        if tab:
            n_seed = {lay: max(1, len([it for it in runs[lay] if it["test_obj"]])) for lay in LAYOUTS}
            M = np.array([[(r[f"{lay}_env"] + 0.2 * r[f"{lay}_tip"]) / n_seed[lay] for lay in LAYOUTS] for r in tab])
            fig, ax = plt.subplots(figsize=(3.6, max(3, 0.18 * len(tab) + 1)))
            im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks([0, 1], ["sym", "nonsym"])
            ax.set_yticks(range(len(tab)), [r["object"] for r in tab], fontsize=7)
            fig.colorbar(im, ax=ax, label="seed 평균 점수 (env 1, tip 0.2)")
            fig.tight_layout()
            fig.savefig(os.path.join(out, "objects.png"), dpi=150)
            plt.close(fig)
    except Exception as e:
        print("그림 생략:", e)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
