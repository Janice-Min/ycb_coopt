"""설계 하나(또는 기준 설계)를 물체 전체로 평가 — Stage 0 기준선, 질량 비교, 시간 측정용.

    python evaluate_design.py --layout sym --x0                         # design0009 기구학 (기준선)
    python evaluate_design.py --layout nonsym --x0 --set test
    python evaluate_design.py --layout sym --design runs/exp1/sym/seed00/best.json --set test
    python evaluate_design.py --layout sym --x0 --mass 0.1               # 질량 바꿔 보기
    python evaluate_design.py --layout sym --x0 --objects apple --detail # 후보별 상세 (예측 접촉점 포함)
    python evaluate_design.py --layout sym --x0 --flat 6                 # design0009 + 평평한 패드 6 mm
    python evaluate_design.py --layout nonsym --design runs/exp3/nonsym/seed00/best.json --no-pad

결과: runs/eval/<이름>/summary.json, per_object.csv (+ --detail이면 detail.json)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coopt import evaluate as ev  # noqa: E402
from coopt.config import config_hash, describe, flat_pad, load_config  # noqa: E402
from coopt.runutil import OBJ_COLS, append_csv, close_pool, included_objects, make_pool, obj_row  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_exp1.yaml")
    ap.add_argument("--layout", required=True, choices=["sym", "nonsym"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--x0", action="store_true", help="config의 x0 (design0009 기구학)")
    g.add_argument("--design", help="best.json 경로")
    g.add_argument("--values", nargs=4, type=float, metavar=("L_TOTAL_MM", "RATIO", "G_MM", "TH_OPEN_DEG"))
    ap.add_argument("--flat", type=float, help="평평한 패드(mm)를 붙여서 평가 (기구학은 그대로)")
    ap.add_argument("--no-pad", action="store_true", help="설계에 패드가 있어도 떼고 평가")
    ap.add_argument("--set", default="train", choices=["train", "test"])
    ap.add_argument("--mass", type=float)
    ap.add_argument("--objects", nargs="*")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--name", help="결과 폴더 이름")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.mass:
        cfg["object"]["mass"] = args.mass
    if args.x0:
        design, tag = dict(cfg["x0"]), "x0"
    elif args.design:
        with open(args.design, encoding="utf-8") as f:
            design = json.load(f)["design"]
        tag = os.path.basename(os.path.dirname(os.path.abspath(args.design)))
    else:
        design = dict(zip(["L_total_mm", "ratio", "G_mm", "th_open_deg"], args.values))
        tag = "values"
    if args.no_pad:
        design = {k: v for k, v in design.items() if not (k[:2] in ("p_", "d_") or k == "pad_gen")}
        tag += "_nopad"
    if args.flat is not None:
        design = {k: v for k, v in design.items() if not (k[:2] in ("p_", "d_") or k == "pad_gen")}
        design.update(flat_pad(args.flat))
        tag += f"_flat{args.flat:g}"
    names = included_objects(cfg, args.objects)
    name = args.name or f"{args.layout}_{tag}_{args.set}_m{cfg['object']['mass']:g}"
    out = os.path.join(cfg["runs_dir"], "eval", name)
    os.makedirs(out, exist_ok=True)
    print(f"{args.layout} / {describe(design)} / {args.set} / 질량 {cfg['object']['mass']} kg / 물체 {len(names)}개")
    pool = make_pool(cfg, args.layout, args.set, args.workers)
    t0 = time.time()
    try:
        summ, per = ev.evaluate_designs(pool, [(0, design)], names, cfg, detail=args.detail)[0]
    finally:
        close_pool(pool)
    wall = time.time() - t0
    summ.update(layout=args.layout, design=design, set=args.set, mass=cfg["object"]["mass"],
                wall_s=round(wall, 1), config_hash=config_hash(cfg),
                overshoot_max_deg=max((r["overshoot_deg"] for r in per), default=0.0))
    reasons = {}
    for r in per:
        reasons[r["best_reason"] or r["best_kind"]] = reasons.get(r["best_reason"] or r["best_kind"], 0) + 1
    summ["best_outcome_counts"] = reasons
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1, ensure_ascii=False)
    p = os.path.join(out, "per_object.csv")
    if os.path.exists(p):
        os.remove(p)
    append_csv(p, [obj_row(0, r) for r in per], OBJ_COLS)
    if args.detail:
        with open(os.path.join(out, "detail.json"), "w", encoding="utf-8") as f:
            json.dump(per, f, indent=1, ensure_ascii=False, default=str)
    print(f"J {summ['J']:.4f} | env {summ['C_env']} | any {summ['C_any']} / {len(names)} | "
          f"시뮬레이션 {summ['n_sim']} | CPU {summ['cpu_s']:.0f}s | 벽시계 {wall:.0f}s | "
          f"관절 한계 넘침 최대 {summ['overshoot_max_deg']}°")
    print("물체별 최고 결과:", reasons)
    for r in per:
        if r["error"]:
            print(f"  오류 {r['object']}: {r['error'].splitlines()[0]}")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
