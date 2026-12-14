"""[Stage 2-1] 최종 설계 고르기와 시험: 학습 상위 10개 → 검증 세트 → 최종 설계 → 시험 세트 1회.

실행 (ycb_coopt 폴더에서 — v1/, v2/가 들어 있는 폴더)
    python v2/select_final.py --layout sym                         # 세 방법 × seed 0-9 중 있는 run 전부
    python v2/select_final.py --layout nonsym --methods alt --seeds 0-4
    python v2/select_final.py --layout sym --skip-test             # 최종 설계만 고르고 시험은 나중에
    python v2/select_final.py --layout sym --redo                  # 이미 한 run도 다시

옵션
    --layout     sym | nonsym
    --methods    seq alt sim 중 (기본 셋 다)
    --seeds      0-9 처럼 (기본 0-9, 없는 run은 건너뜀)
    --workers    병렬 프로세스 수
    --objects    이 물체들만 (빠른 확인용; run을 만들 때와 같은 물체로)
    --skip-test  검증 선택만
    --redo       final.json / test_eval.json이 있어도 다시
    --tag        run 폴더 이름 뒤 tag

하는 일 (run마다)
    1) evals.csv에서 학습 J 높은 순으로, 정규화 공간 거리 min_dist(0.05) 안의 설계는 하나로 보고 서로 다른 top_n(10)개
    2) 검증 세트(새 후보 + 새 섭동, R = trials.R.val)로 평가 → J_val 최고 = 최종 설계 (동점이면 J_train 높은 쪽)
    3) 최종 설계만 시험 세트(R = trials.R.test, 자세마다 eval_grasps개)로 평가
       k ∈ report_k, w_tip ∈ report_w_tip 조합의 J를 저장된 시행 기록으로 다시 계산 (추가 시뮬레이션 없음)
결과 (run 폴더)
    final.json, final_gripper.xml, select_val.csv (후보 10개의 J_train, J_val)
    test_eval.json (J, J 표, 범주 균형 J_cat, 범주별 평균), test_per_object.csv, test_trials.jsonl (물체별 시행 기록)
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
import coopt_v2  # noqa: E402,F401  (v1 폴더의 coopt를 찾아 sys.path에 넣음 — coopt_v2/__init__.py)

import numpy as np  # noqa: E402

from coopt.gripper import GripperTemplate  # noqa: E402
from coopt_v2 import eval2 as ev  # noqa: E402
from coopt_v2.config2 import all_objects, describe2, design_vector, load_config2  # noqa: E402
from coopt_v2.runutil2 import (METHODS, OBJ_COLS2, J_by_category, append_csv, close_pool,  # noqa: E402
                               design_from_row, load_categories, make_pool2, obj_row2, parse_seeds,
                               read_csv, read_json, run_dir2, write_json, write_jsonl)


def top_distinct(rows, cfg, layout, n, min_dist):
    rows = sorted(rows, key=lambda r: -float(r["J"]))
    picked, vecs = [], []
    for r in rows:
        d = design_from_row(r, cfg, layout)
        v = design_vector(d, cfg, layout)
        if all(np.linalg.norm(v - u) / np.sqrt(len(v)) >= min_dist for u in vecs):
            picked.append((r, d))
            vecs.append(v)
        if len(picked) >= n:
            break
    return picked


def select_runs(cfg, layout, runs, names, workers):
    pool = make_pool2(cfg, layout, "val", workers)
    try:
        for (method, seed, d) in runs:
            t0 = time.time()
            rows = read_csv(os.path.join(d, "evals.csv"))
            sc = cfg["select"]
            picked = top_distinct(rows, cfg, layout, int(sc["top_n"]), float(sc["min_dist"]))
            res = ev.evaluate_designs2(pool, [(i, des) for i, (_, des) in enumerate(picked)], names, cfg)
            table = []
            for i, (r, des) in enumerate(picked):
                s = res[i][0]
                table.append(dict(rank=i, eval_id=int(r["eval_id"]), phase=r["phase"], J_train=float(r["J"]),
                                  J_val=s["J"], C_any_val=s["C_any"], design=des))
            best = max(table, key=lambda t: (t["J_val"], t["J_train"]))
            final = dict(layout=layout, method=method, seed=seed, eval_id=best["eval_id"], phase=best["phase"],
                         J_train=best["J_train"], J_val=best["J_val"], design=best["design"],
                         describe=describe2(best["design"]),
                         candidates=[{k: v for k, v in t.items() if k != "design"} for t in table])
            write_json(os.path.join(d, "final.json"), final)
            p = os.path.join(d, "select_val.csv")
            if os.path.exists(p):
                os.remove(p)
            append_csv(p, [{k: v for k, v in t.items() if k != "design"} for t in table],
                       ["rank", "eval_id", "phase", "J_train", "J_val", "C_any_val"])
            t = GripperTemplate(cfg["templates"][layout], layout)
            with open(os.path.join(d, "final_gripper.xml"), "w", encoding="utf-8") as f:
                f.write(ev.gripper_xml2(best["design"], cfg, layout, keep_object=True, tmpl=t))
            print(f"  {method} seed {seed}: 후보 {len(table)}개 → 최종 평가 {best['eval_id']} "
                  f"(J_train {best['J_train']:.4f}, J_val {best['J_val']:.4f})  {time.time()-t0:.0f}s", flush=True)
    finally:
        close_pool(pool)


def test_runs(cfg, layout, runs, names, workers):
    cats = load_categories(cfg)
    R = int(cfg["trials"]["R"]["test"])
    pool = make_pool2(cfg, layout, "test", workers)
    try:
        for (method, seed, d) in runs:
            t0 = time.time()
            fin = read_json(os.path.join(d, "final.json"))
            summ, per = ev.evaluate_designs2(pool, [(0, fin["design"])], names, cfg)[0]
            recs = [dict(object=r["object"], s_o=r["s_o"], f_o=r["f_o"], poses=r.get("poses", [])) for r in per]
            jt = {f"k{k}": {f"w{w:g}": ev.rescore_J(recs, cfg, len(names), k=k, w_tip=w, R=R)
                            for w in cfg["score"]["report_w_tip"]} for k in cfg["score"]["report_k"]}
            J_cat, cat_table = J_by_category(per, cats)
            out = dict(summ, layout=layout, method=method, seed=seed, design=fin["design"],
                       J_train=fin["J_train"], J_val=fin["J_val"], J_table=jt, J_cat=J_cat,
                       categories={c: dict(mean=m, n=n) for c, (m, n) in cat_table.items()},
                       n_objects=len(names), wall_s=round(time.time() - t0, 1))
            write_json(os.path.join(d, "test_eval.json"), out)
            p = os.path.join(d, "test_per_object.csv")
            if os.path.exists(p):
                os.remove(p)
            append_csv(p, [obj_row2(0, r) for r in per], OBJ_COLS2)
            write_jsonl(os.path.join(d, "test_trials.jsonl"), recs)
            print(f"  {method} seed {seed}: 시험 J {summ['J']:.4f} (물체 {summ['J']*len(names):.1f}개 환산, "
                  f"any {summ['C_any']}, J_cat {J_cat:.4f})  학습 {fin['J_train']:.4f} / 검증 {fin['J_val']:.4f}  "
                  f"{time.time()-t0:.0f}s", flush=True)
    finally:
        close_pool(pool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_v2.yaml"))
    ap.add_argument("--layout", required=True, choices=["sym", "nonsym"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--seeds", nargs="+", default=["0-9"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--objects", nargs="*")
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config2(args.config)
    names = all_objects(cfg, args.objects)
    runs = []
    for m in args.methods:
        for s in parse_seeds(args.seeds):
            d = run_dir2(cfg, args.layout, m, s, args.tag)
            if os.path.exists(os.path.join(d, "best.json")):
                runs.append((m, s, d))
    if not runs:
        raise SystemExit("끝난 run(best.json)이 없습니다.")
    todo = [r for r in runs if args.redo or not os.path.exists(os.path.join(r[2], "final.json"))]
    print(f"{args.layout}: run {len(runs)}개, 검증 선택할 run {len(todo)}개, 물체 {len(names)}개")
    if todo:
        select_runs(cfg, args.layout, todo, names, args.workers)
    if not args.skip_test:
        todo = [r for r in runs if args.redo or not os.path.exists(os.path.join(r[2], "test_eval.json"))]
        print(f"\n시험 세트 평가: run {len(todo)}개")
        if todo:
            test_runs(cfg, args.layout, todo, names, args.workers)


if __name__ == "__main__":
    main()
