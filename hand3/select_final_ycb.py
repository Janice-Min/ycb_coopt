"""여러 seed의 YCB run을 모아 최종 설계를 고르고 시험한다 (v2 select_final과 같은 절차).

실행 (ycb_coopt 폴더에서):
  python hand3/select_final_ycb.py --seeds 0-9 --workers 11
  python hand3/select_final_ycb.py --seeds 0-4 --summary-only        # seed 요약표만 (시뮬레이션 없음, 몇 초)
  python hand3/select_final_ycb.py --seeds 0 1 2 --top 5 --out hand3/runs_ycb/final_s012

하는 일:
  1) seed마다 evals.csv → seed별 최고 학습 J와 그 설계 → 변수가 seed마다 얼마나 퍼지는지 (범위 끝에 붙은 것 표시)
  2) 모든 seed의 유효 평가를 학습 J 순으로, 정규화 거리 min_dist 안은 하나로 보고 상위 top_n개
  3) 검증 세트(학습 후보를 섭동한 후보, 시행 R.val회, 섭동 seed val)로 다시 채점 → 검증 J 최고 = 최종 설계
     (여러 seed 중에서 고르는 데 시험 세트를 쓰면 시험 점수가 낙관적이 되므로 검증 세트로 고름)
  4) 시험 세트(R.test회, seed test)로 초기 설계와 최종 설계를 한 번만 채점
  run마다 설정 해시(run_meta.json)가 지금 설정과 같아야 한다.

결과 (기본 runs_ycb/final/):
  select_report.md       seed 요약, 변수 퍼짐, 검증 순위, 시험 결과 (범주별, 못 잡는 물체)
  seeds.csv              seed별 최고 설계
  val.csv                검증 후보와 학습·검증 J
  final.json             최종 설계, 학습·검증·시험 요약, 시험 물체별 결과(시행 기록 포함)
  final_hand.xml         최종 설계 손 XML
  test_per_object.csv    물체별 시험 s_o·유지 성공률 (초기 vs 최종)
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from h3 import ycb3                               # noqa: E402
from h3.design import NAMES, HandTemplate         # noqa: E402
from run_opt_hand3 import jdump                   # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_ycb.yaml"))
    ap.add_argument("--seeds", nargs="+", required=True, help="예: 0-9 / 0 1 2 / 0-4 7")
    ap.add_argument("--runs", default=None, help="seedXX 폴더들이 있는 곳 (기본: 설정의 runs_dir)")
    ap.add_argument("--top", type=int, default=None, help="검증할 설계 수 (기본: select.top_n)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--summary-only", action="store_true", help="seed 요약만 (검증·시험 안 함)")
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def parse_seeds(vals):
    out = []
    for v in vals:
        for part in str(v).split(","):
            if "-" in part:
                a, b = part.split("-")
                out += list(range(int(a), int(b) + 1))
            elif part.strip():
                out.append(int(part))
    return sorted(set(out))


def read_run(path):
    with open(os.path.join(path, "evals.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(path, "run_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    for r in rows:
        r["design"] = {n: float(r[n]) for n in NAMES}
        for k in ("J", "J_obj", "J_cat"):
            r[k] = float(r[k])
        r["valid"] = int(r["valid"])
        r["eval"] = int(r["eval"])
        r["C_half"] = int(r["C_half"])
    return rows, meta


def zvec(d, bounds):
    return np.array([(d[n] - bounds[n][0]) / (bounds[n][1] - bounds[n][0]) for n in NAMES])


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    a = parse()
    cfg = ycb3.load_config(a.config)
    runs = a.runs or cfg["runs_dir"]
    seeds = parse_seeds(a.seeds)
    out = a.out or os.path.join(runs, "final")
    os.makedirs(out, exist_ok=True)
    tmpl = HandTemplate(cfg["template"])
    bounds = {n: tuple(cfg["design_space"][n]) for n in NAMES}

    # ---- 1) seed 요약
    per_seed, all_rows, names, chash = [], [], None, None
    for s in seeds:
        p = os.path.join(runs, f"seed{s:02d}")
        if not os.path.exists(os.path.join(p, "evals.csv")):
            print(f"[skip] {p}: evals.csv 없음")
            continue
        rows, meta = read_run(p)
        h_now = ycb3.config_hash(cfg, meta["objects"])
        if meta["config_hash"] != h_now:
            sys.exit(f"{p}: 설정 해시가 다름 (run {meta['config_hash']} / 지금 {h_now}) — 같은 설정으로 돌린 run만 모을 것")
        if names is None:
            names, chash = meta["objects"], meta["config_hash"]
        elif meta["objects"] != names:
            sys.exit(f"{p}: 물체 목록이 다른 run과 다름")
        valid = [r for r in rows if r["valid"]]
        b = max(valid, key=lambda r: r["J"])
        per_seed.append(dict(seed=s, n=len(rows), best=b))
        all_rows += [dict(r, seed=s) for r in valid]
    if not per_seed:
        sys.exit("모을 run이 없음")
    cats = ycb3.load_categories(cfg)
    print(f"[seeds] {len(per_seed)}개, 물체 {len(names)}종, 설정 해시 {chash}")
    with open(os.path.join(out, "seeds.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "n_evals", "best_eval", "train_J", "J_obj", "J_cat", "C_half"] + NAMES)
        for ps in per_seed:
            b = ps["best"]
            w.writerow([ps["seed"], ps["n"], b["eval"], b["J"], b["J_obj"], b["J_cat"], b["C_half"]]
                       + [round(b["design"][n], 3) for n in NAMES])
    Jb = np.array([ps["best"]["J"] for ps in per_seed])
    D = np.array([[ps["best"]["design"][n] for n in NAMES] for ps in per_seed])
    spread = []
    for j, n in enumerate(NAMES):
        lo, hi = bounds[n]
        edge = int(np.sum((D[:, j] - lo < 0.02 * (hi - lo)) | (hi - D[:, j] < 0.02 * (hi - lo))))
        spread.append([n, f"{tmpl.x0[n]:.1f}", f"{D[:, j].mean():.1f}", f"{D[:, j].std():.1f}",
                       f"{D[:, j].min():.1f}", f"{D[:, j].max():.1f}", f"{lo:g}-{hi:g}", f"{edge}/{len(D)}"])
    rep = [f"# 3손가락 YCB 최종 선택 보고서\n\n설정 해시 `{chash}`, 물체 {len(names)}종, seed {[p['seed'] for p in per_seed]}, "
           f"{time.strftime('%Y-%m-%d %H:%M')}\n",
           "## seed별 최고 학습 J\n",
           md_table(["seed", "평가 수", "최고 평가", "학습 J", "J_obj", "J_cat", "C_half"],
                    [[p["seed"], p["n"], p["best"]["eval"], f"{p['best']['J']:.4f}", f"{p['best']['J_obj']:.4f}",
                      f"{p['best']['J_cat']:.4f}", p["best"]["C_half"]] for p in per_seed]),
           f"\n학습 J: 중앙 {np.median(Jb):.4f}, 최소 {Jb.min():.4f}, 최대 {Jb.max():.4f}\n",
           "## 변수 퍼짐 (seed별 최고 설계)\n",
           "std가 작고 seed마다 같은 값이면 결론으로 쓸 수 있는 변수, 크면 점수에 덜 중요한 변수. "
           "'범위 끝'은 범위의 2 % 안에 붙은 seed 수.\n",
           md_table(["변수", "초기", "평균", "std", "최소", "최대", "범위", "범위 끝"], spread)]
    if a.summary_only:
        open(os.path.join(out, "select_report.md"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
        print(f"[저장] {out}/select_report.md (요약만)")
        return

    # ---- 2) 검증 후보
    top_n = a.top or int(cfg["select"]["top_n"])
    min_d = float(cfg["select"]["min_dist"])
    picked = []
    for r in sorted(all_rows, key=lambda r: -r["J"]):
        z = zvec(r["design"], bounds)
        if all(np.linalg.norm(z - zvec(p["design"], bounds)) >= min_d for p in picked):
            picked.append(r)
        if len(picked) >= top_n:
            break
    print(f"[val] 학습 J 상위 {len(picked)}개 (거리 {min_d} 안은 하나로)를 검증 세트로 채점")
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    objs = ycb3.load_objects(cfg, names)

    def ncands(cs):
        return {n: len(ycb3.make_candidates(o, cfg["candidates"], tmpl.center_x, cs)) for n, o in objs.items()}

    t0 = time.time()
    pool = mp.get_context("spawn").Pool(workers, initializer=ycb3.init_worker, initargs=(cfg["_path"], "val", names))
    vres = ycb3.evaluate_designs([p["design"] for p in picked], pool, tmpl, names, cats, cfg, ncands("val"))
    pool.close()
    pool.join()
    for p, v in zip(picked, vres):
        p["val"] = v
    final = max(picked, key=lambda p: (p["val"]["J"], p["J"]))
    with open(os.path.join(out, "val.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank_train", "seed", "eval", "train_J", "val_J", "val_J_obj", "val_J_cat", "val_C_half", "final"]
                   + NAMES)
        for i, p in enumerate(picked):
            v = p["val"]
            w.writerow([i + 1, p["seed"], p["eval"], p["J"], v["J"], v["J_obj"], v["J_cat"], v["C_half"],
                        int(p is final)] + [round(p["design"][n], 3) for n in NAMES])
    print(f"[val] {time.time() - t0:.0f} s — 최종: seed {final['seed']} 평가 {final['eval']} "
          f"(학습 J {final['J']:.4f}, 검증 J {final['val']['J']:.4f})")

    # ---- 3) 시험 (한 번)
    t0 = time.time()
    pool = mp.get_context("spawn").Pool(workers, initializer=ycb3.init_worker, initargs=(cfg["_path"], "test", names))
    tres = ycb3.evaluate_designs([tmpl.x0, final["design"]], pool, tmpl, names, cats, cfg, ncands("test"), keep=True)
    pool.close()
    pool.join()
    ti, tf = tres
    print(f"[test] {time.time() - t0:.0f} s — 초기 J {ti['J']:.4f} (C_half {ti['C_half']}), "
          f"최종 J {tf['J']:.4f} (C_half {tf['C_half']}) / {len(names)}종")
    jdump(dict(config_hash=chash, seeds=[p["seed"] for p in per_seed], objects=names,
               final=dict(seed=final["seed"], eval=final["eval"], design=final["design"], train_J=final["J"],
                          val={k: v for k, v in final["val"].items() if k != "rows"}, test=tf),
               init=dict(design=tmpl.x0, test=ti)), os.path.join(out, "final.json"))
    with open(os.path.join(out, "final_hand.xml"), "w", encoding="utf-8") as fx:
        fx.write(tmpl.build(final["design"]))
    bi = {o["object"]: o for o in ti["rows"]}
    bf = {o["object"]: o for o in tf["rows"]}
    with open(os.path.join(out, "test_per_object.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["object", "category", "init_s_o", "init_hold", "final_s_o", "final_hold", "final_main_reason"])
        for n in names:
            w.writerow([n, cats.get(n, "-"), bi[n]["s_o"], bi[n]["hold"], bf[n]["s_o"], bf[n]["hold"],
                        bf[n]["main_reason"]])

    cat_rows = [[c, tf["category"][c]["n"], f"{ti['category'].get(c, {}).get('mean', 0):.3f}",
                 f"{tf['category'][c]['mean']:.3f}"] for c in tf["category"]]
    miss = sorted([n for n in names if bf[n]["hold"] < 0.5], key=lambda n: bf[n]["s_o"])
    rep += ["\n## 검증 (학습 J 상위, 섭동한 후보·다른 섭동 seed)\n",
            md_table(["학습 순위", "seed", "평가", "학습 J", "검증 J", "검증 C_half", "최종"],
                     [[i + 1, p["seed"], p["eval"], f"{p['J']:.4f}", f"{p['val']['J']:.4f}", p["val"]["C_half"],
                       "**v**" if p is final else ""] for i, p in enumerate(picked)]),
            "\n## 시험 (한 번)\n",
            md_table(["", "J", "J_obj", "J_cat", "C_any", "C_half", "C_full"],
                     [[name, f"{r['J']:.4f}", f"{r['J_obj']:.4f}", f"{r['J_cat']:.4f}", r["C_any"], r["C_half"],
                       r["C_full"]] for name, r in (("초기 설계", ti), ("최종 설계", tf))]),
            "\n범주별 시험 s_o 평균\n", md_table(["범주", "물체 수", "초기", "최종"], cat_rows),
            "\n## 최종 설계 변수\n",
            md_table(["변수", "초기", "최종"], [[n, f"{tmpl.x0[n]:.2f}", f"{final['design'][n]:.2f}"] for n in NAMES]),
            f"\n## 최종 설계가 유지 성공률 0.5 미만인 물체 ({len(miss)}종)\n",
            md_table(["물체", "범주", "s_o", "유지", "주요 실패 이유"],
                     [[n, cats.get(n, "-"), f"{bf[n]['s_o']:.3f}", f"{bf[n]['hold']:.2f}", bf[n]["main_reason"]]
                      for n in miss]) if miss else "없음"]
    open(os.path.join(out, "select_report.md"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
    print(f"[저장] {out}/ (select_report.md, final.json, final_hand.xml, val.csv, test_per_object.csv)")


if __name__ == "__main__":
    main()
