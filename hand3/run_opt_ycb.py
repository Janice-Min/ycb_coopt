"""3손가락 그리퍼 YCB 파지 최적화 (CMA-ES) — run 하나 = seed 하나. 평가는 config_ycb.yaml (물체 78종).

실행 (ycb_coopt 폴더에서):
  python hand3/run_opt_ycb.py --seed 0 --workers 11
  python hand3/run_opt_ycb.py --seed 0 --resume                    # 끊긴 run 이어서
  python hand3/run_opt_ycb.py --seed 0 --budget 600                # 예산 바꾸기 (설정 해시에는 안 들어감)
  python hand3/run_opt_ycb.py --seed 0 --objects apple mug banana --budget 24 --out hand3/runs_ycb/smoke  # 시험용

PowerShell로 seed 여러 개:
  foreach ($s in 0..9) { python hand3/run_opt_ycb.py --seed $s --workers 11 }

하는 일:
  1) 초기 설계(템플릿)를 평가 0번으로 채점 → init.json
  2) CMA-ES ([0,1] 정규화 공간)로 평가 budget번까지. 세대마다 cma_state.pkl 저장
  3) 학습 J 최고 설계 → best.json, best_hand.xml
  최종 설계 선택(검증)과 시험은 select_final_ycb.py에서 seed를 모아 한 번에 한다.

결과 폴더: hand3/runs_ycb/seedXX/
  evals.csv        평가마다 J, J_obj, J_cat, C_any/C_half/C_full, 범주별 평균, 설계 변수
  per_object.csv   평가마다 물체별 s_o, 유지 성공률, 주요 실패 이유
  init.json / best.json   설계 변수·요약·물체별 결과 (자세별 파지 점수 포함)
  best_hand.xml    최고 설계 손 XML (템플릿 형식)
  progress.png     평가별 J와 최고값
  run_meta.json    설정 해시, 물체 목록, 버전
"""
import argparse
import csv
import multiprocessing as mp
import os
import pickle
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cma          # noqa: E402
import mujoco       # noqa: E402
import numpy as np  # noqa: E402

from h3 import ycb3                                  # noqa: E402
from h3.design import NAMES, HandTemplate, Space     # noqa: E402
from run_opt_hand3 import jdump, plot_progress       # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_ycb.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None, help="기본: CPU 수 - 1")
    ap.add_argument("--objects", nargs="*", default=None, help="설정의 물체 목록 대신 (시험용)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: runs_dir/seedXX)")
    return ap.parse_args()


def cat_names(cats, names):
    return sorted({cats.get(n, "-") for n in names})


def eval_header(cnames):
    return (["eval", "gen", "J", "J_obj", "J_cat", "best_J", "C_any", "C_half", "C_full", "valid", "reason", "size",
             "n_sim", "n_error", "cpu_s", "time_s"] + [f"cat_{c}" for c in cnames] + NAMES)


def eval_row(i, gen, r, best_J, d, dt, cnames):
    return ([i, gen, r["J"], r["J_obj"], r["J_cat"], best_J, r["C_any"], r["C_half"], r["C_full"], int(r["valid"]),
             r["reason"], r["size"], r["n_sim"], r["n_error"], r["cpu_s"], round(dt, 2)]
            + [r["category"].get(c, {}).get("mean", "") for c in cnames] + [round(d[n], 4) for n in NAMES])


def obj_rows(i, r):
    return [[i, o["object"], o["s_o"], o["hold"], o["n_sim"], o["n_feasible"], o["n_cand"], o["main_reason"],
             (o.get("error") or "").splitlines()[0][:120] if o.get("error") else ""] for o in r["rows"]]


def main():
    a = parse()
    cfg = ycb3.load_config(a.config)
    names = ycb3.object_names(cfg, a.objects)
    cats = ycb3.load_categories(cfg)
    cnames = cat_names(cats, names)
    budget = int(a.budget or cfg["budget"])
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    tmpl = HandTemplate(cfg["template"])
    objs = ycb3.load_objects(cfg, names)
    n_cands = {n: len(ycb3.make_candidates(o, cfg["candidates"], tmpl.center_x)) for n, o in objs.items()}
    space = Space(cfg["design_space"], tmpl.x0, cfg.get("fixed") or [])
    out = a.out or os.path.join(cfg["runs_dir"], f"seed{a.seed:02d}")
    os.makedirs(out, exist_ok=True)
    P = {k: os.path.join(out, v) for k, v in dict(
        csv="evals.csv", obj="per_object.csv", state="cma_state.pkl", best="best.json", init="init.json",
        xml="best_hand.xml", png="progress.png", meta="run_meta.json").items()}
    chash = ycb3.config_hash(cfg, names)
    print(f"[run] {out}\n      물체 {len(names)}종, 학습 후보 {sum(n_cands.values())}개, 활성 변수 {len(space.active)}개, "
          f"예산 {budget}, 작업자 {workers}, 설정 해시 {chash}", flush=True)

    pool = mp.get_context("spawn").Pool(workers, initializer=ycb3.init_worker, initargs=(cfg["_path"], "train", names))
    t_start = time.time()

    def evaluate(designs):
        return ycb3.evaluate_designs(designs, pool, tmpl, names, cats, cfg, n_cands)

    def log(i, gen, r, best_J, d, dt):
        with open(P["csv"], "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(eval_row(i, gen, r, best_J, d, dt, cnames))
        with open(P["obj"], "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(obj_rows(i, r))

    if a.resume and os.path.exists(P["state"]):
        with open(P["state"], "rb") as f:
            st = pickle.load(f)
        if st["config_hash"] != chash:
            sys.exit(f"설정 또는 물체 목록이 바뀌었음 (저장 {st['config_hash']} / 지금 {chash}) — 새 폴더로 실행할 것")
        es, n_eval, gen, best = st["es"], st["n_eval"], st["gen"], st["best"]
        np.random.set_state(st["np_rng"])
        print(f"[resume] 평가 {n_eval}번, 세대 {gen}, 최고 J {best['J']:.4f}부터", flush=True)
    else:
        for k in ("csv", "obj"):
            if os.path.exists(P[k]):
                os.remove(P[k])
        with open(P["csv"], "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(eval_header(cnames))
        with open(P["obj"], "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["eval", "object", "s_o", "hold", "n_sim", "n_feasible", "n_cand", "main_reason",
                                    "error"])
        t0 = time.time()
        r0 = evaluate([tmpl.x0])[0]
        dt = time.time() - t0
        jdump(dict(design=tmpl.x0, eval=0, **r0), P["init"])
        best = dict(J=r0["J"], design=dict(tmpl.x0), eval=0)
        log(0, 0, r0, r0["J"], tmpl.x0, dt)
        print(f"[eval 0] 초기 설계 J = {r0['J']:.4f}  C_any/half/full {r0['C_any']}/{r0['C_half']}/{r0['C_full']} "
              f"of {len(names)}  ({dt:.0f} s, 시뮬레이션 {r0['n_sim']}회, 오류 {r0['n_error']})", flush=True)
        if r0["n_error"]:
            print("  오류 물체:", [o["object"] for o in r0["rows"] if o.get("error")])
        jdump(dict(design=tmpl.x0, eval=0, gen=0, **r0), P["best"])
        with open(P["xml"], "w", encoding="utf-8") as fx:
            fx.write(tmpl.build(tmpl.x0))
        n_eval, gen = 1, 0
        opts = dict(bounds=[0.0, 1.0], seed=a.seed + 1, verbose=-9)
        if cfg["cmaes"].get("popsize"):
            opts["popsize"] = int(cfg["cmaes"]["popsize"])
        es = cma.CMAEvolutionStrategy(space.to_z(tmpl.x0).tolist(), float(cfg["cmaes"]["sigma0"]), opts)
    jdump(dict(config=cfg["_path"], config_hash=chash, seed=a.seed, budget=budget, workers=workers,
               objects=names, categories={n: cats.get(n, "-") for n in names}, n_cands=n_cands,
               active=space.active, fixed=space.fixed, bounds=space.bounds, x0=tmpl.x0,
               mujoco=mujoco.__version__, cma=cma.__version__, python=platform.python_version(),
               started=time.strftime("%Y-%m-%d %H:%M:%S")), P["meta"])

    while n_eval < budget:
        Z = es.ask()
        Zuse = Z if len(Z) <= budget - n_eval else Z[: budget - n_eval]
        designs = [space.from_z(z) for z in Zuse]
        t0 = time.time()
        res = evaluate(designs)
        dt = (time.time() - t0) / max(1, len(designs))
        gen += 1
        for d, r in zip(designs, res):
            if r["J"] > best["J"]:
                best = dict(J=r["J"], design=d, eval=n_eval)
                jdump(dict(design=d, eval=n_eval, gen=gen, **r), P["best"])
                with open(P["xml"], "w", encoding="utf-8") as fx:
                    fx.write(tmpl.build(d))
            log(n_eval, gen, r, best["J"], d, dt)
            n_eval += 1
        if len(Zuse) == len(Z):
            es.tell(Z, [-r["J"] for r in res])
        Js = [r["J"] for r in res]
        rb = max(res, key=lambda r: r["J"])
        print(f"[gen {gen:3d}] 평가 {n_eval:4d}/{budget}  세대 최고 {max(Js):.4f} (C_half {rb['C_half']})  "
              f"중앙 {np.median(Js):.4f}  전체 최고 {best['J']:.4f} (평가 {best['eval']})  sigma {es.sigma:.3f}  "
              f"위반 {sum(1 for r in res if not r['valid'])}  오류 {sum(r['n_error'] for r in res)}  "
              f"{dt * len(designs):.0f} s", flush=True)
        with open(P["state"] + ".tmp", "wb") as f:
            pickle.dump(dict(es=es, n_eval=n_eval, gen=gen, best=best, np_rng=np.random.get_state(),
                             config_hash=chash), f)
        os.replace(P["state"] + ".tmp", P["state"])
        plot_progress(P["csv"], P["png"])
    pool.close()
    pool.join()
    print(f"[done] 최고 J {best['J']:.4f} (평가 {best['eval']}), {(time.time() - t_start) / 60:.1f} 분")
    for n in NAMES:
        print(f"   {n:18s} {tmpl.x0[n]:8.2f} -> {best['design'][n]:8.2f}")
    print("다음: seed를 모두 돌린 뒤 python hand3/select_final_ycb.py --seeds 0-9")


if __name__ == "__main__":
    main()
