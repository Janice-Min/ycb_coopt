"""[Stage 2-4] 강건성 (RQ4): 최종 설계를 다른 조건에서 다시 평가해 방법 순위가 유지되는지.

실행 (ycb_coopt 폴더에서, select_final.py 다음)
    python v2/robustness.py --layout sym --mode big        # 큰 섭동 (config robustness)
    python v2/robustness.py --layout sym --mode same       # 지금 환경에서 같은 시험을 다시 → 저장된 test_eval과 비교
    python v2/robustness.py --layout sym --mode v1         # v1 최종 설계(v1/runs/exp2·exp3)를 v2 시험 세트로

모드
    big   시험 세트, 섭동을 config robustness 값으로 (±5 mm, ±10°, μ 0.6–1.4, 질량 0.1–0.5 kg)
    same  시험 세트, 같은 설정. MuJoCo 버전 민감도를 보려면 다른 버전을 깐 가상환경에서 이 모드를 실행
          (예: pip install mujoco==3.3.7 환경에서 만든 결과를 mujoco 최신 환경에서 --mode same)
    v1    v1 최종 설계 (실험 2 = 순차, 실험 3 = 동시, seed 0-4)를 v2 시험 세트로 평가 → v2 설계와 같은 기준 비교

옵션
    --layout, --methods, --seeds, --workers, --objects, --tag
    --R          시험 시행 수 (기본 config trials.R.test)
    --v1-runs    v1 결과 폴더 (기본 ../v1/runs)

결과: v2/runs/robustness/<layout>_<mode>.csv (run마다 원래 시험 J, 새 J), <layout>_<mode>.json
      (방법별 중앙값, 원래 J와 새 J의 Spearman 순위 상관, 방법 순위)
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import coopt_v2  # noqa: E402,F401  (v1 폴더의 coopt를 찾아 sys.path에 넣음 — coopt_v2/__init__.py)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from coopt_v2 import eval2 as ev  # noqa: E402
from coopt_v2.config2 import all_objects, load_config2, to_layout_keys  # noqa: E402
from coopt_v2.runutil2 import (METHOD_NAME, METHODS, append_csv, close_pool, make_pool2,  # noqa: E402
                               parse_seeds, read_json, run_dir2, write_json)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_v2.yaml"))
    ap.add_argument("--layout", required=True, choices=["sym", "nonsym"])
    ap.add_argument("--mode", required=True, choices=["big", "same", "v1"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--seeds", nargs="+", default=["0-9"])
    ap.add_argument("--R", type=int)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--objects", nargs="*")
    ap.add_argument("--tag", default="")
    ap.add_argument("--v1-runs", default=os.path.join(coopt_v2.V1_DIR, "runs"))
    args = ap.parse_args()
    cfg = load_config2(args.config)
    names = all_objects(cfg, args.objects)
    lay = args.layout
    ov = {"store_trials": False}
    if args.R:
        ov["R"] = args.R
    if args.mode == "big":
        rb = cfg["robustness"]
        ov.update(pos_mm=float(rb["pos_mm"]), rot_deg=float(rb["rot_deg"]), mu=list(rb["mu"]),
                  mass_kg=list(rb["mass_kg"]))
    items = []   # (이름, 방법, seed, 설계, 원래 J 또는 None)
    if args.mode == "v1":
        for exp, m in ((2, "seq"), (3, "sim")):
            for s in range(5):
                p = os.path.join(args.v1_runs, f"exp{exp}", lay, f"seed{s:02d}", "best.json")
                if os.path.exists(p):
                    with open(p, encoding="utf-8") as f:
                        b = json.load(f)
                    items.append((f"v1_{m}_s{s}", f"v1_{m}", s, to_layout_keys(b["design"], cfg, lay), None))
    for m in args.methods:
        for s in parse_seeds(args.seeds):
            d = run_dir2(cfg, lay, m, s, args.tag)
            p = os.path.join(d, "test_eval.json")
            if os.path.exists(p):
                te = read_json(p)
                items.append((f"{m}_s{s}", m, s, te["design"], te["J"]))
    if not items:
        raise SystemExit("평가할 설계가 없습니다.")
    print(f"{lay} / {args.mode}: 설계 {len(items)}개, 물체 {len(names)}개, MuJoCo {mujoco.__version__}, 설정 변경 {ov}")
    pool = make_pool2(cfg, lay, "test", args.workers, overrides=ov)
    try:
        res = ev.evaluate_designs2(pool, [(i, it[3]) for i, it in enumerate(items)], names, cfg)
    finally:
        close_pool(pool)
    rows = []
    for i, (lab, m, s, _, J0) in enumerate(items):
        rows.append(dict(name=lab, method=m, seed=s, J_test=J0, J_new=round(res[i][0]["J"], 5),
                         C_any_new=res[i][0]["C_any"]))
        print(f"  {lab:14s} 원래 {'' if J0 is None else f'{J0:.4f}'}  새 {res[i][0]['J']:.4f}")
    out = os.path.join(cfg["runs_dir"], "robustness")
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, f"{lay}_{args.mode}.csv")
    if os.path.exists(p):
        os.remove(p)
    append_csv(p, rows, ["name", "method", "seed", "J_test", "J_new", "C_any_new"])
    groups = sorted({r["method"] for r in rows})
    med = {g: float(np.median([r["J_new"] for r in rows if r["method"] == g])) for g in groups}
    paired = [(r["J_test"], r["J_new"]) for r in rows if r["J_test"] is not None]
    rho = float(spearmanr(*zip(*paired)).correlation) if len(paired) >= 3 else None
    summ = dict(layout=lay, mode=args.mode, overrides=ov, mujoco=mujoco.__version__, n_objects=len(names),
                median_new=med, order_new=" > ".join(METHOD_NAME.get(g, g) for g in sorted(med, key=lambda g: -med[g])),
                spearman_test_vs_new=rho,
                max_abs_change_obj=(max(abs(a - b) for a, b in paired) * len(names) if paired else None))
    write_json(os.path.join(out, f"{lay}_{args.mode}.json"), summ)
    print("\n방법별 새 J 중앙값: " + ", ".join(f"{METHOD_NAME.get(g, g)} {v:.4f}" for g, v in med.items()))
    if rho is not None:
        print(f"원래 시험 J와 새 J의 순위 상관 {rho:.3f}, 가장 큰 변화 물체 {summ['max_abs_change_obj']:.1f}개")
    print(f"저장: {p}")


if __name__ == "__main__":
    main()
