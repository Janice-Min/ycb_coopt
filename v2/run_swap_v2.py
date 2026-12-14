"""[Stage 2-3] 결합 분석 (swap): 세 방법의 기구학 × 패드를 바꿔 끼워 시험 세트로 평가.

실행 (ycb_coopt 폴더에서, select_final.py 다음)
    python v2/run_swap_v2.py --layout sym --seeds 0-9
    python v2/run_swap_v2.py --layout nonsym --seeds 0-4 --R 5 --workers 12

옵션
    --layout    sym | nonsym
    --seeds     seed마다 순차·교대·동시 세 run의 final.json이 모두 있어야 함
    --R         시험 시행 수 (기본 5: 칸이 15개라 비용을 줄임. 10이면 test_eval과 같은 설정)
    --workers   병렬 프로세스 수
    --objects   이 물체들만 (빠른 확인용)
    --tag       run 폴더 이름 뒤 tag

칸 (seed마다 15개)
    기구학 {K_S, K_A, K_C} (순차·교대·동시 최종 설계의 기구학)
    × 패드 {none: 패드 없음, flat: 순차 run의 평평 대조군 중 최고, P_S, P_A, P_C (각 최종 설계의 패드)}
    최종 설계에 패드가 없으면 그 방법의 패드 = none
상호작용 (물체 수 환산, 양수 = 결합)
    I  = [J(K_C, P_C) − J(K_C, none)] − [J(K_S, P_C) − J(K_S, none)]
    I2 = [J(K_C, P_C) − J(K_C, P_S)]  − [J(K_S, P_C) − J(K_S, P_S)]
    가장 강한 증거: J(K_C, none) < J(K_S, none) 이면서 J(K_C, P_C) > J(K_S, P_S)
결과: v2/runs/swap/<layout>/swap.csv (seed, K, P, J, C_any), swap_summary.json
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import coopt_v2  # noqa: E402,F401  (v1 폴더의 coopt를 찾아 sys.path에 넣음 — coopt_v2/__init__.py)

import numpy as np  # noqa: E402

from coopt_v2 import eval2 as ev  # noqa: E402
from coopt_v2.config2 import (KIN_KEYS, all_objects, flat_pad2, has_pad, load_config2,  # noqa: E402
                              to_layout_keys)
from coopt_v2.runutil2 import (append_csv, close_pool, make_pool2, parse_seeds, read_json,  # noqa: E402
                               run_dir2, write_json)

KS = {"seq": "K_S", "alt": "K_A", "sim": "K_C"}
PS = {"seq": "P_S", "alt": "P_A", "sim": "P_C"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_v2.yaml"))
    ap.add_argument("--layout", required=True, choices=["sym", "nonsym"])
    ap.add_argument("--seeds", nargs="+", default=["0-9"])
    ap.add_argument("--R", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--objects", nargs="*")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config2(args.config)
    names = all_objects(cfg, args.objects)
    lay = args.layout
    out = os.path.join(cfg["runs_dir"], "swap", lay + args.tag)
    os.makedirs(out, exist_ok=True)
    csv_p = os.path.join(out, "swap.csv")
    if os.path.exists(csv_p):
        os.remove(csv_p)
    pool = make_pool2(cfg, lay, "test", args.workers, overrides=dict(R=args.R, store_trials=False))
    summ = []
    try:
        for seed in parse_seeds(args.seeds):
            fin = {}
            for m in KS:
                p = os.path.join(run_dir2(cfg, lay, m, seed, args.tag), "final.json")
                if os.path.exists(p):
                    fin[m] = to_layout_keys(read_json(p)["design"], cfg, lay)
            if len(fin) < 3:
                print(f"seed {seed}: 세 방법의 final.json이 다 없어서 건너뜀 ({sorted(fin)})")
                continue
            ph = read_json(os.path.join(run_dir2(cfg, lay, "seq", seed, args.tag), "phases.json"))
            flats = [c for c in ph[1]["controls"] if c["label"].startswith("ctrl_flat")]
            best_flat = max(flats, key=lambda c: c["J"])["label"]
            h = float(best_flat.split("_")[2].replace("mm", ""))
            pads = {"none": {}, "flat": flat_pad2(cfg, lay, h)}
            for m, d in fin.items():
                pads[PS[m]] = {k: v for k, v in d.items() if k not in KIN_KEYS} if has_pad(d) else {}
            cells = []
            for m, d in fin.items():
                kin = {k: d[k] for k in KIN_KEYS}
                for pn, pd in pads.items():
                    cells.append((KS[m], pn, {**kin, **pd}))
            res = ev.evaluate_designs2(pool, [(i, c[2]) for i, c in enumerate(cells)], names, cfg)
            J = {(k, p): res[i][0]["J"] for i, (k, p, _) in enumerate(cells)}
            append_csv(csv_p, [dict(seed=seed, K=k, P=p, J=round(J[(k, p)], 5), C_any=res[i][0]["C_any"])
                               for i, (k, p, _) in enumerate(cells)], ["seed", "K", "P", "J", "C_any"])
            I = (J[("K_C", "P_C")] - J[("K_C", "none")]) - (J[("K_S", "P_C")] - J[("K_S", "none")])
            I2 = (J[("K_C", "P_C")] - J[("K_C", "P_S")]) - (J[("K_S", "P_C")] - J[("K_S", "P_S")])
            strong = J[("K_C", "none")] < J[("K_S", "none")] and J[("K_C", "P_C")] > J[("K_S", "P_S")]
            summ.append(dict(seed=seed, I=I, I2=I2, strongest=bool(strong), flat=best_flat))
            print(f"seed {seed}: I {I*len(names):+.1f}개, I2 {I2*len(names):+.1f}개, 가장 강한 증거 {strong}  "
                  f"(K_C+P_C {J[('K_C','P_C')]:.3f}, K_S+P_S {J[('K_S','P_S')]:.3f})", flush=True)
    finally:
        close_pool(pool)
    if summ:
        n = len(names)
        s = dict(layout=lay, R=args.R, n_objects=n, seeds=[x["seed"] for x in summ],
                 I_median_obj=float(np.median([x["I"] for x in summ]) * n),
                 I2_median_obj=float(np.median([x["I2"] for x in summ]) * n),
                 I_positive=int(sum(x["I"] > 0 for x in summ)), I2_positive=int(sum(x["I2"] > 0 for x in summ)),
                 strongest_seeds=[x["seed"] for x in summ if x["strongest"]], per_seed=summ)
        write_json(os.path.join(out, "swap_summary.json"), s)
        print(f"\nI 중앙값 {s['I_median_obj']:+.1f}개 ({s['I_positive']}/{len(summ)} 양수), "
              f"I2 중앙값 {s['I2_median_obj']:+.1f}개 ({s['I2_positive']}/{len(summ)} 양수), "
              f"가장 강한 증거 seed {s['strongest_seeds']}\n저장: {out}")


if __name__ == "__main__":
    main()
