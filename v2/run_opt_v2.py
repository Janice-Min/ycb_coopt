"""[Stage 1] 최적화 run: (배치, 방법, seed) 하나 = 설계 평가 정확히 B번 → 최고 설계 저장.

실행 (ycb_coopt 폴더에서 — v1/, v2/가 들어 있는 폴더)
    python v2/run_opt_v2.py --layout sym --method sim --seeds 0-4
    python v2/run_opt_v2.py --layout nonsym --method alt --seeds 5 6 7 --workers 12
    python v2/run_opt_v2.py --layout sym --method seq --seeds 0 --budget 48 --objects apple mug   # 빠른 확인
    끊겼으면 같은 명령에 --resume (이미 한 평가는 다시 하지 않음)

옵션
    --layout     sym | nonsym
    --method     seq (순차: K 패드 없이 → P) | alt (교대: K → P → K → P) | sim (동시: K + P)
    --seeds      0 1 2 또는 0-9
    --budget     설계 평가 수 B (기본 config budget, 모든 방법이 정확히 B)
    --workers    병렬 프로세스 수 (기본 CPU 수 - 1)
    --objects    이 물체들만 (빠른 확인용. 본 실행은 빼서 78종 전부)
    --resume     evals.csv에 있는 평가를 그대로 쓰고 이어서 (CMA-ES를 같은 seed로 다시 돌려 같은 설계를 만듦)
    --tag        결과 폴더 이름 뒤에 붙임 (예: _quick)

방법별 단계 (B = 800일 때, config methods)
    seq: K 270 (패드 없음, design0009에서 시작) → P 530 (K 고정, 대조군 7개 먼저: 패드 없음, 평평 2/4/6/8/10 mm, 시작 패드)
    alt: K1 135 → P1 265 → K2 135 → P2 265 (모든 단계 패드 붙음, design0009 + 평평 5 mm에서 시작)
    sim: K + P 800 (alt와 같은 시작점)
    단계마다 새 CMA-ES를 지금까지의 최고 설계에서 시작 (sigma0, 교대 2라운드부터 sigma0_late)
    IPOP식 재시작: stall_gens 세대 동안 최고 J가 tol도 안 오르거나 sigma < min_sigma
                   → popsize × popsize_factor, 지금까지의 최고 설계에서 sigma0로 다시 시작
    정확한 예산: 남은 예산이 popsize보다 적으면 남은 수만 평가하고 끝냄 (그 세대는 tell 안 함)

결과 (v2/runs/<layout>/<method>/seedNN/)
    evals.csv        평가마다: 단계, 라운드, 재시작, 세대, 설계 값, 정규화 벡터 v0..., J, C_any, C_half, C_full, ...
    per_object.csv   평가 × 물체: s_o, 자세별 s, 시뮬레이션 수, 최고 파지, 주된 실패 원인
    best.json        학습 J 최고 설계 (→ select_final.py가 검증으로 최종 설계를 고름)
    best_gripper.xml 그 설계의 그리퍼 MJCF (패드 포함)
    phases.json      단계별 시작·끝 J, 평가 수, 재시작·popsize 기록
    run_meta.json    설정 해시, 버전, 물체 목록, 단계 계획
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
import coopt_v2  # noqa: E402,F401  (v1 폴더의 coopt를 찾아 sys.path에 넣음 — coopt_v2/__init__.py)

import numpy as np  # noqa: E402

from coopt.gripper import GripperTemplate  # noqa: E402
from coopt_v2 import eval2 as ev  # noqa: E402
from coopt_v2.config2 import (KIN_KEYS, all_objects, config_hash2, describe2, design_to_K,  # noqa: E402
                              design_vector, flat_pad2, keys_for, load_config2, pad_keys2, phase_plan,
                              space2, start_pad2, vals_to_x, x0_design2, x_to_vals)
from coopt_v2.runutil2 import (METHOD_NAME, METHODS, OBJ_COLS2, append_csv, close_pool, make_pool2,  # noqa: E402
                               obj_row2, parse_seeds, read_csv, run_dir2, versions, write_json)

SUMMARY_COLS = ["J", "coverage", "C_any", "C_half", "C_full", "f_mean", "n_sim", "n_error", "cpu_s"]


class Runner:
    """평가 기록·최고 설계·이어하기(재현 캐시) 담당."""

    def __init__(self, cfg, layout, method, seed, names, pool, out_dir, resume):
        self.cfg, self.layout, self.method, self.seed = cfg, layout, method, seed
        self.names, self.pool, self.out = names, pool, out_dir
        self.keys_all = keys_for(cfg, layout, "all")
        self.cols = (["eval_id", "phase", "round", "restart", "gen", "label"] + self.keys_all +
                     ["has_pad", "L_p_mm", "L_d_mm"] + [f"v{i}" for i in range(len(self.keys_all))] + SUMMARY_COLS)
        self.ev_path = os.path.join(out_dir, "evals.csv")
        self.po_path = os.path.join(out_dir, "per_object.csv")
        os.makedirs(out_dir, exist_ok=True)
        self.cache = {}
        if resume:
            for r in read_csv(self.ev_path):
                self.cache[int(r["eval_id"])] = r
            if self.cache:
                print(f"  이어하기: 기록된 평가 {len(self.cache)}개를 다시 쓰고 이어서")
        else:
            for p in (self.ev_path, self.po_path):
                if os.path.exists(p):
                    os.remove(p)
        self.n_eval = 0
        self.best = None

    def _same(self, row, design):
        for k in KIN_KEYS + [k for k in self.keys_all if k in design]:
            if row.get(k, "") == "" or abs(float(row[k]) - float(design[k])) > 1e-3:
                return False
        return (row.get("has_pad") == "1") == any(k in design for k in pad_keys2(self.cfg, self.layout))

    def evaluate(self, items):
        """items: [(design, label, phase, round, restart, gen)] → [J...] (평가 번호 순서대로)."""
        ids = list(range(self.n_eval, self.n_eval + len(items)))
        todo, summ = [], {}
        for i, (des, *_rest) in zip(ids, items):
            row = self.cache.get(i)
            if row is not None:
                if not self._same(row, des):
                    raise SystemExit(f"이어하기 불일치: 평가 {i}의 설계가 기록과 다릅니다. --resume 없이 다시 시작하세요.")
                summ[i] = {k: float(row[k]) for k in ("J", "coverage", "C_any", "C_half", "C_full")}
            else:
                todo.append((i, des))
        if todo:
            res = ev.evaluate_designs2(self.pool, todo, self.names, self.cfg)
            rows, orows = [], []
            for i, des in todo:
                s, per = res[i]
                summ[i] = s
                it = items[i - self.n_eval]
                rows.append(self._row(i, des, s, it))
                orows += [obj_row2(i, r) for r in per]
            append_csv(self.ev_path, rows, self.cols)
            append_csv(self.po_path, orows, OBJ_COLS2)
        out = []
        for i, (des, label, phase, rnd, rs, gen) in zip(ids, items):
            J = float(summ[i]["J"])
            out.append(J)
            if self.best is None or J > self.best["J"] + 1e-12:
                self.best = dict(eval_id=i, phase=phase, round=rnd, label=label, design=dict(des), J=J,
                                 coverage=float(summ[i]["coverage"]), C_any=int(summ[i]["C_any"]),
                                 C_half=int(summ[i]["C_half"]), C_full=int(summ[i]["C_full"]))
        self.n_eval += len(items)
        return out

    def _row(self, i, des, s, it):
        _, label, phase, rnd, rs, gen = it
        K = design_to_K(des)
        row = dict(eval_id=i, phase=phase, round=rnd, restart=rs, gen=gen, label=label,
                   has_pad=int(any(k in des for k in pad_keys2(self.cfg, self.layout))),
                   L_p_mm=round(K["L_p"] * 1000, 3), L_d_mm=round(K["L_d"] * 1000, 3))
        row.update({k: round(float(v), 5) for k, v in des.items()})
        vec = design_vector(des, self.cfg, self.layout)
        row.update({f"v{j}": round(float(v), 5) for j, v in enumerate(vec)})
        row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items() if k in SUMMARY_COLS})
        return row


def run_phase(runner, cfg, layout, phase, which, budget, rnd, pidx, base, sigma0, log, best_track=None):
    """변수 묶음 which만 CMA-ES로 (나머지는 base 고정). CMA는 base에서 시작.
    best_track = (이 단계 최고 설계 dict, 그 J): 재시작 지점 (기본: base와 지금까지의 최고 J).
    반환: (이 단계 끝의 최고 설계, 기록)."""
    import cma
    keys = keys_for(cfg, layout, which)
    sp = space2(cfg, layout)
    rc = cfg["cmaes"]["restart"]
    pop = 4 + int(math.floor(3 * math.log(len(keys))))
    x_start = np.clip(vals_to_x({**x0_fill(cfg, layout, which), **base}, keys, sp), 0, 1)
    if best_track is None:
        x_best, J_best = x_start, (runner.best["J"] if runner.best is not None else -np.inf)
    else:
        x_best = np.clip(vals_to_x({**x0_fill(cfg, layout, which), **best_track[0]}, keys, sp), 0, 1)
        J_best = best_track[1]
    used, restart = 0, 0
    info = dict(phase=phase, which=which, budget=budget,
                start_J=(float(J_best) if np.isfinite(J_best) else None), restarts=[])
    while used < budget:
        es = cma.CMAEvolutionStrategy(list(x_start if restart == 0 else x_best), sigma0, {
            "bounds": [0, 1], "popsize": pop, "verbose": -9,
            # 방법마다 다른 난수 (방법끼리 run이 독립이어야 Mann–Whitney 가정이 맞음)
            "seed": 100000 * (runner.seed + 1) + 10000 * METHODS.index(runner.method) + 100 * pidx + restart + 1})
        info["restarts"].append(dict(restart=restart, popsize=pop, at_eval=runner.n_eval))
        gen, stall, ref = 0, 0, J_best
        while used < budget:
            t0 = time.time()
            X = es.ask()
            n = min(len(X), budget - used)
            items = [({**base, **x_to_vals(x, keys, sp)}, "cma", phase, rnd, restart, gen) for x in X[:n]]
            Js = runner.evaluate(items)
            used += n
            for x, J in zip(X[:n], Js):
                if J > J_best + 1e-12:
                    J_best, x_best = J, np.asarray(x, float)
            log(f"  {phase} gen {gen:3d} (재시작 {restart}, pop {pop})  평가 {runner.n_eval:4d}  "
                f"세대 최고 {max(Js):.4f}  전체 최고 {runner.best['J']:.4f}  sigma {es.sigma:.3f}  {time.time()-t0:.0f}s")
            if n < len(X):
                break
            es.tell(X, [-J for J in Js])
            gen += 1
            if J_best > ref + rc["tol"]:
                ref, stall = J_best, 0
            else:
                stall += 1
            if stall >= rc["stall_gens"] or es.sigma < rc["min_sigma"]:
                restart += 1
                pop = int(pop * rc["popsize_factor"])
                log(f"  {phase}: 재시작 {restart} (정체 {stall}세대, sigma {es.sigma:.3f}) → popsize {pop}")
                break
    info.update(end_J=runner.best["J"], used=used)
    return {**base, **x_to_vals(x_best, keys, sp)}, info


def x0_fill(cfg, layout, which):
    """시작 벡터에 base에 없는 값이 필요할 때 쓰는 기본값."""
    d = x0_design2(cfg, layout, with_pad=True)
    return {k: d[k] for k in keys_for(cfg, layout, which)}


def run_one(cfg, layout, method, seed, names, pool, out_dir, resume, budget):
    plan = phase_plan(cfg, method, budget)
    B = sum(p[2] for p in plan)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    runner = Runner(cfg, layout, method, seed, names, pool, out_dir, resume)
    write_json(os.path.join(out_dir, "run_meta.json"), dict(
        layout=layout, method=method, seed=seed, budget=B, plan=plan, variables=keys_for(cfg, layout, "all"),
        config=cfg["_config_path"], config_hash=config_hash2(cfg), objects=names, n_objects=len(names),
        versions=versions(), started=time.strftime("%Y-%m-%d %H:%M:%S")))
    phases = []
    sc = cfg["cmaes"]
    if method == "seq":
        base = x0_design2(cfg, layout, with_pad=False)                  # K 단계: 패드 없음
        (name, which, bud, rnd) = plan[0]
        best_k, info = run_phase(runner, cfg, layout, name, which, bud, rnd, 0, base, sc["sigma0"], log)
        phases.append(info)
        kin = {k: runner.best["design"][k] for k in KIN_KEYS}
        # P 단계: 대조군 7개 먼저 (예산에 포함)
        (name, which, bud, rnd) = plan[1]
        ctrl = [(dict(kin), "ctrl_no_pad")]
        ctrl += [({**kin, **flat_pad2(cfg, layout, h)}, f"ctrl_flat_{h:g}mm") for h in cfg["pad"]["flat_sweep_mm"]]
        ctrl += [({**kin, **start_pad2(cfg, layout)}, "ctrl_start_pad")]
        ctrl = ctrl[:bud]
        Js = runner.evaluate([(d, lab, name, rnd, -1, -1) for d, lab in ctrl])
        log("  대조군: " + ", ".join(f"{lab} {J:.4f}" for (_, lab), J in zip(ctrl, Js)))
        best_ctrl = max(zip(ctrl, Js), key=lambda t: t[1])
        base_p = {**kin, **start_pad2(cfg, layout)}
        _, info = run_phase(runner, cfg, layout, name, which, bud - len(ctrl), rnd, 1, base_p, sc["sigma0"], log,
                            best_track=(best_ctrl[0][0], best_ctrl[1]))
        info["controls"] = [dict(label=lab, J=J) for (_, lab), J in zip(ctrl, Js)]
        info["best_control"] = dict(label=best_ctrl[0][1], J=best_ctrl[1], design=best_ctrl[0][0])
        phases.append(info)
    else:
        start = x0_design2(cfg, layout, with_pad=True)
        for pidx, (name, which, bud, rnd) in enumerate(plan):
            # 첫 단계는 시작점(design0009 + 평평 5 mm)에서, 다음 단계부터는 지금까지의 최고 설계에서
            base = dict(start) if runner.best is None else dict(runner.best["design"])
            sigma0 = sc["sigma0"] if rnd == 1 else sc.get("sigma0_late", sc["sigma0"])
            _, info = run_phase(runner, cfg, layout, name, which, bud, rnd, pidx, base, sigma0, log)
            phases.append(info)
    assert runner.n_eval == B, (runner.n_eval, B)
    best = dict(runner.best, layout=layout, method=method, seed=seed, budget=B, describe=describe2(runner.best["design"]))
    write_json(os.path.join(out_dir, "best.json"), best)
    write_json(os.path.join(out_dir, "phases.json"), phases)
    t = GripperTemplate(cfg["templates"][layout], layout)
    with open(os.path.join(out_dir, "best_gripper.xml"), "w", encoding="utf-8") as f:
        f.write(ev.gripper_xml2(best["design"], cfg, layout, keep_object=True, tmpl=t))
    with open(os.path.join(out_dir, "log.txt"), "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_v2.yaml"))
    ap.add_argument("--layout", required=True, choices=["sym", "nonsym"])
    ap.add_argument("--method", required=True, choices=["seq", "alt", "sim"])
    ap.add_argument("--seeds", nargs="+", default=["0-4"])
    ap.add_argument("--budget", type=int)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--objects", nargs="*")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config2(args.config)
    names = all_objects(cfg, args.objects)
    seeds = parse_seeds(args.seeds)
    plan = phase_plan(cfg, args.method, args.budget)
    print(f"{args.layout} / {METHOD_NAME[args.method]}({args.method}) / seeds {seeds} / 예산 {sum(p[2] for p in plan)} "
          f"({' → '.join(f'{n} {b}' for n, _, b, _ in plan)}) / 물체 {len(names)}개 / workers {args.workers} / "
          f"config {config_hash2(cfg)}")
    pool = make_pool2(cfg, args.layout, "train", args.workers)
    try:
        for seed in seeds:
            out = run_dir2(cfg, args.layout, args.method, seed, args.tag)
            print(f"\n== seed {seed} → {out}")
            t0 = time.time()
            best = run_one(cfg, args.layout, args.method, seed, names, pool, out, args.resume, args.budget)
            print(f"  최고: J {best['J']:.4f} (물체 {best['J']*len(names):.1f}개 환산, any {best['C_any']}) "
                  f"평가 {best['eval_id']} [{best['phase']}] — {best['describe']}  ({(time.time()-t0)/60:.1f} min)")
    finally:
        close_pool(pool)


if __name__ == "__main__":
    main()
