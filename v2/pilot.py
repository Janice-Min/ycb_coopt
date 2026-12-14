"""[Stage P] 파일럿: 결정성 → 평가 1회 비용 → R·k 정하기(순위 안정성) → 가능한 예산 B.

실행 (ycb_coopt 폴더에서, prepare_v2.py 다음)
    python v2/pilot.py --layouts sym nonsym --workers 12 --cores 12 --days 14
    python v2/pilot.py --layouts sym --objects apple mug banana --n-random 2      # 빠른 확인

옵션
    --layouts     sym nonsym 중
    --v1-runs     v1 결과 폴더 (기본 ../v1/runs). 배치마다 v1 최종 설계 10개(실험 2·3 × seed 0-4)를 씀
    --n-random    배치마다 무작위 설계 수 (기본 4, 전체 범위에서 균일)
    --R-max       기준 시행 수 (기본 10)
    --k-max       계산할 최대 k (기본 3)
    --extra-max   지금 k에서 시험해 볼 최대 extra_grasps (기본 3)
    --workers     병렬 프로세스 수
    --cores       본 실행에 쓸 코어 수 (예산 표 계산용, 기본 = workers)
    --days        본 실행에 쓸 수 있는 날 수 (기본 14)
    --objects     이 물체들만 (빠른 확인용)

하는 일 (배치마다)
    1) 결정성: 첫 설계를 학습 설정으로 두 번 평가해 J가 같은지
    2) 비용: 모든 설계를 지금 config(학습 R, k)로 평가 → 평가 1회 CPU초 (중앙값)
    3) R·k: 모든 설계를 R = R_max, 조기 종료 없이, 자세마다 max(k_max + 1, k + extra_max)개 파지로 평가해
       시행 기록 저장
       → R ∈ {3, 5, R_max} × k ∈ {1..k_max} × 조기 종료 여부의 J를 기록으로 다시 계산 (공통 난수라 정확)
       → 같은 k의 (R_max, 조기 종료 없음) 대비 Spearman 순위 상관, 그 설정의 시뮬레이션 수
       권장: 지금 k에서 ρ ≥ 0.95인 가장 작은 R (조기 종료 포함)
       extra_grasps: 지금 k에서 k + 1 … k + extra_max개를 시뮬레이션할 때의 J 중앙값과 순위 상관
       (예측 순위가 실제 동역학과 어긋나면 더 많이 시뮬레이션할수록 J가 오름. 오름이 작고 ρ ≥ 0.95면 1로 충분)
    4) 예산: 평가 1회 CPU초 × 60 run(2 배치 × 3 방법 × 10 seed) × B × 1.05(검증·시험) ≤ 코어 × 날 → 가능한 B
결과: v2/runs/pilot/pilot_<layout>.csv (설계 × 설정 J), pilot_report.md
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
import coopt_v2  # noqa: E402,F401  (v1 폴더의 coopt를 찾아 sys.path에 넣음 — coopt_v2/__init__.py)

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from coopt_v2 import eval2 as ev  # noqa: E402
from coopt_v2.config2 import (all_objects, keys_for, load_config2, space2, to_layout_keys,  # noqa: E402
                              x_to_vals)
from coopt_v2.runutil2 import append_csv, close_pool, make_pool2  # noqa: E402


def pilot_designs(cfg, layout, v1_runs, n_random):
    out = []
    for exp in (2, 3):
        for s in range(5):
            p = os.path.join(v1_runs, f"exp{exp}", layout, f"seed{s:02d}", "best.json")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    d = json.load(f)["design"]
                out.append((f"v1_exp{exp}_s{s}", to_layout_keys(d, cfg, layout)))
    rng = np.random.default_rng(12345)
    keys, sp = keys_for(cfg, layout, "all"), space2(cfg, layout)
    for i in range(n_random):
        out.append((f"random{i}", x_to_vals(rng.random(len(keys)), keys, sp)))
    return out


def sims_used(recs, R_use, n_consider, early):
    n = 0
    for r in recs:
        for p in r["poses"]:
            for g in p["grasps"][:n_consider]:
                ks = g["ks"][:R_use]
                n += 2 if (early and ks[:2] == "FF") else len(ks)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_v2.yaml"))
    ap.add_argument("--layouts", nargs="+", default=["sym", "nonsym"], choices=["sym", "nonsym"])
    ap.add_argument("--v1-runs", default=os.path.join(coopt_v2.V1_DIR, "runs"))
    ap.add_argument("--n-random", type=int, default=4)
    ap.add_argument("--R-max", type=int, default=10)
    ap.add_argument("--k-max", type=int, default=3)
    ap.add_argument("--extra-max", type=int, default=3)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--cores", type=int)
    ap.add_argument("--days", type=float, default=14.0)
    ap.add_argument("--objects", nargs="*")
    args = ap.parse_args()
    cfg = load_config2(args.config)
    names = all_objects(cfg, args.objects)
    out_dir = os.path.join(cfg["runs_dir"], "pilot")
    os.makedirs(out_dir, exist_ok=True)
    k_main, R_train = int(cfg["score"]["k"]), int(cfg["trials"]["R"]["train"])
    Rs = sorted({3, 5, args.R_max})
    rep = [f"# 파일럿 결과 ({time.strftime('%Y-%m-%d %H:%M')})", "",
           f"물체 {len(names)}개, 지금 설정: 학습 R = {R_train}, k = {k_main}, 조기 종료 {cfg['trials']['early_stop']}", ""]
    cpu_per_eval = []
    for layout in args.layouts:
        designs = pilot_designs(cfg, layout, args.v1_runs, args.n_random)
        print(f"\n== {layout}: 설계 {len(designs)}개")
        rep += [f"## {layout} (설계 {len(designs)}개)", ""]
        # 1) 결정성 + 2) 비용 (지금 학습 설정)
        pool = make_pool2(cfg, layout, "train", args.workers)
        try:
            t0 = time.time()
            res = ev.evaluate_designs2(pool, list(enumerate(d for _, d in designs)), names, cfg)
            again = ev.evaluate_designs2(pool, [(0, designs[0][1])], names, cfg)[0][0]["J"]
            wall = time.time() - t0
        finally:
            close_pool(pool)
        same = abs(again - res[0][0]["J"]) < 1e-12
        cpu = [res[i][0]["cpu_s"] * len(all_objects(cfg)) / len(names) for i in range(len(designs))]
        cpu_per_eval += cpu
        print(f"  결정성: {'같음' if same else '다름!'} ({res[0][0]['J']:.6f} / {again:.6f})")
        print(f"  평가 1회 CPU초 (78종 환산) 중앙값 {np.median(cpu):.0f}, 범위 {min(cpu):.0f}–{max(cpu):.0f}  "
              f"(벽시계 {wall/60:.1f} min)")
        rep += [f"- 결정성: {'같은 설계를 두 번 평가해 J가 같음' if same else '**J가 다름 — 확인 필요**'}",
                f"- 평가 1회 CPU초(78종 환산): 중앙값 {np.median(cpu):.0f}, 범위 {min(cpu):.0f}–{max(cpu):.0f}", ""]
        # 3) R·k
        n_g = max(args.k_max + 1, k_main + args.extra_max)
        ov = dict(R=args.R_max, early_stop=False, n_grasps=n_g, stop_when_k_perfect=False, store_trials=True)
        pool = make_pool2(cfg, layout, "train", args.workers, overrides=ov)
        try:
            full = ev.evaluate_designs2(pool, list(enumerate(d for _, d in designs)), names, cfg)
        finally:
            close_pool(pool)
        recs = {i: full[i][1] for i in range(len(designs))}
        table, rows = [], []
        for k in range(1, args.k_max + 1):
            ref = [ev.rescore_J(recs[i], cfg, len(names), k=k, w_tip=cfg["score"]["w_tip"], R=args.R_max,
                                R_use=args.R_max, n_consider=k + 1) for i in recs]
            for R in Rs:
                for early in (False, True):
                    if R == args.R_max and not early:
                        rho, Js = 1.0, ref
                    else:
                        Js = [ev.rescore_J(recs[i], cfg, len(names), k=k, w_tip=cfg["score"]["w_tip"], R=R,
                                           R_use=R, n_consider=k + 1, early_stop=early) for i in recs]
                        rho = float(spearmanr(ref, Js).correlation)
                    nsim = sum(sims_used(recs[i], R, k + 1, early) for i in recs) / len(recs)
                    table.append(dict(k=k, R=R, early=early, rho=rho, sims=nsim))
                    for i, (lab, _) in enumerate(designs):
                        rows.append(dict(layout=layout, design=lab, k=k, R=R, early_stop=int(early), J=round(Js[i], 5)))
        p = os.path.join(out_dir, f"pilot_{layout}.csv")
        if os.path.exists(p):
            os.remove(p)
        append_csv(p, rows, ["layout", "design", "k", "R", "early_stop", "J"])
        rep += [f"R·k별 순위 상관 (기준: 같은 k, R = {args.R_max}, 조기 종료 없음)과 설계당 시뮬레이션 수", "",
                "| k | R | 조기 종료 | Spearman ρ | 시뮬레이션 수/설계 |", "| --- | --- | --- | --- | --- |"]
        rep += [f"| {t['k']} | {t['R']} | {'예' if t['early'] else '아니오'} | {t['rho']:.3f} | {t['sims']:.0f} |"
                for t in table]
        ok = [t for t in table if t["k"] == k_main and t["early"] and t["rho"] >= 0.95]
        rec_R = min((t["R"] for t in ok), default=args.R_max)
        rep += ["", f"권장(k = {k_main}, 조기 종료): ρ ≥ 0.95인 가장 작은 R = **{rec_R}**", ""]
        print(f"  권장 R (k = {k_main}): {rec_R}")
        # extra_grasps: 자세마다 몇 개를 시뮬레이션할지
        w = cfg["score"]["w_tip"]
        ref = [ev.rescore_J(recs[i], cfg, len(names), k=k_main, w_tip=w, R=args.R_max, R_use=args.R_max,
                            n_consider=k_main + args.extra_max) for i in recs]
        rep += [f"extra_grasps (k = {k_main}, R = {args.R_max}, 기준: 자세마다 {k_main + args.extra_max}개 시뮬레이션)", "",
                "| extra_grasps | 시뮬레이션 파지 수 | J 중앙값 (물체 수) | Spearman ρ | 시뮬레이션 수/설계 (R 학습값, 조기 종료) |",
                "| --- | --- | --- | --- | --- |"]
        rec_e = args.extra_max
        for e in range(1, args.extra_max + 1):
            Js = [ev.rescore_J(recs[i], cfg, len(names), k=k_main, w_tip=w, R=args.R_max, R_use=args.R_max,
                               n_consider=k_main + e) for i in recs]
            rho = 1.0 if e == args.extra_max else float(spearmanr(ref, Js).correlation)
            nsim = sum(sims_used(recs[i], R_train, k_main + e, cfg["trials"]["early_stop"]) for i in recs) / len(recs)
            rep.append(f"| {e} | {k_main + e} | {np.median(Js) * len(all_objects(cfg)):.1f} | {rho:.3f} | {nsim:.0f} |")
            if rho >= 0.95 and e < rec_e:
                rec_e = e
        rep += ["", f"권장 extra_grasps: ρ ≥ 0.95인 가장 작은 값 = **{rec_e}**", ""]
        print(f"  권장 extra_grasps (k = {k_main}): {rec_e}")
    # 4) 예산
    cores = args.cores or args.workers
    c = float(np.median(cpu_per_eval))
    B_max = cores * args.days * 86400 / (60 * c * 1.05)
    rep += ["## 예산", "",
            f"평가 1회 CPU초 중앙값 {c:.0f} (지금 학습 설정), 코어 {cores}, {args.days:g}일 →",
            f"60 run × B 평가가 끝나려면 B ≤ **{B_max:.0f}** (검증·시험 5 % 포함).",
            "R을 바꾸면 비용이 시뮬레이션 수에 거의 비례해 줄어듦 (위 표의 시뮬레이션 수 비율 참고).",
            "", "R, k, B를 정하면 config_v2.yaml에 적고 커밋한 뒤 본 실행을 시작한다."]
    with open(os.path.join(out_dir, "pilot_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    print(f"\n예산: B ≤ {B_max:.0f} (코어 {cores}, {args.days:g}일)\n저장: {out_dir}/pilot_report.md")


if __name__ == "__main__":
    main()
