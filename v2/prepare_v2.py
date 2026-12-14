"""[Stage 0] v1 물체 캐시 → 자연 놓임 자세 + 학습·검증·시험 후보 + 물체 범주.

실행 (ycb_coopt 폴더에서 — v1/, v2/가 들어 있는 폴더)
    python v2/prepare_v2.py                          # 78종 전부
    python v2/prepare_v2.py --only apple mug         # 일부만 (기존 캐시에 덮어씀)
    python v2/prepare_v2.py --write-categories       # 범주를 v1/objects.csv의 category 열에도 씀
    python v2/prepare_v2.py --workers 8

옵션
    --config      설정 파일 (기본 v2/config_v2.yaml)
    --only        이 물체들만 처리
    --workers     병렬 프로세스 수 (기본: CPU 수 - 1)
    --write-categories   v1/objects.csv의 category 열을 형상 규칙 결과로 채움 (다른 열은 그대로. v2에서 v1 파일을 고치는 유일한 옵션)

하는 일
    1) 물체마다 낙하 시뮬레이션 natural.n_drops번 → 자연 놓임 자세와 확률 π (coopt_v2/natural.py)
    2) 자세마다 책상 기준 위·45°·옆 접근 학습 후보 (config candidates.approach), 섭동·무작위 검증/시험 후보 (coopt_v2/cands2.py)
    3) OBB 치수·채움 비율로 범주 (config의 categories 규칙)
입력: v1 objects_cache/objects.pkl (v1 prepare_objects.py 결과). YCB 원본 파일은 필요 없음.
결과 (v2/cache/):
    natural.pkl         {물체: {poses: [...], diag: {...}}}
    candidates_v2.pkl   {"train"|"val"|"test": {물체: [후보...]}}
    categories.csv      물체, 범주, 근거, 자세 수, π, 후보 수
    prepare_report.txt
이 단계의 결과와 config_v2.yaml을 함께 커밋한 뒤 파일럿·본 실행을 한다 (범주 규칙은 결과를 보기 전에 확정).
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
import coopt_v2  # noqa: E402,F401  (v1 폴더의 coopt를 찾아 sys.path에 넣음 — coopt_v2/__init__.py)

import numpy as np  # noqa: E402

from coopt.objects import load_pickle, save_pickle  # noqa: E402
from coopt_v2.cands2 import categorize, eval_candidates, train_candidates  # noqa: E402
from coopt_v2.config2 import all_objects, load_config2  # noqa: E402
from coopt_v2.natural import natural_poses  # noqa: E402

_G = {}


def _init(cfg_path):
    _G["cfg"] = load_config2(cfg_path)
    _G["objs"] = load_pickle(os.path.join(_G["cfg"]["v1_cache_dir"], "objects.pkl"))


def _work(args):
    i, name = args
    cfg, o = _G["cfg"], _G["objs"][name]
    t0 = time.time()
    nc, cc = cfg["natural"], cfg["candidates"]
    poses, diag = natural_poses(o, nc, np.random.default_rng([int(nc["seed"]), i]))
    tr = train_candidates(o["surface"], poses, cc)
    va = eval_candidates(o["surface"], poses, tr, cc["val"], cc,
                         np.random.default_rng([int(cc["val"]["seed"]), i]))
    te = eval_candidates(o["surface"], poses, tr, cc["test"], cc,
                         np.random.default_rng([int(cc["test"]["seed"]), i]))
    cat, why = categorize(name, o, cfg["categories"])
    if name in cfg["categories"].get("multi_piece", []):
        why += ", multi_piece"
    return name, dict(poses=poses, diag=diag), dict(train=tr, val=va, test=te), cat, why, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_v2.yaml"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--write-categories", action="store_true")
    args = ap.parse_args()
    cfg = load_config2(args.config)
    names = all_objects(cfg, args.only)
    os.makedirs(cfg["cache_dir"], exist_ok=True)
    nat_p = os.path.join(cfg["cache_dir"], "natural.pkl")
    cand_p = os.path.join(cfg["cache_dir"], "candidates_v2.pkl")
    keep = bool(args.only) and os.path.exists(nat_p) and os.path.exists(cand_p)
    nat = load_pickle(nat_p) if keep else {}
    cands = load_pickle(cand_p) if keep else {"train": {}, "val": {}, "test": {}}
    cats = {}
    cat_p = os.path.join(cfg["cache_dir"], "categories.csv")
    if keep and os.path.exists(cat_p):
        with open(cat_p, encoding="utf-8-sig") as f:
            cats = {r["object"]: r for r in csv.DictReader(f)}
    all_names = all_objects(cfg)
    tasks = [(all_names.index(n), n) for n in names]
    print(f"물체 {len(names)}개, 낙하 {cfg['natural']['n_drops']}번씩, workers {args.workers}")
    if args.workers > 1:
        pool = mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args.config,))
        it = pool.imap_unordered(_work, tasks)
    else:
        _init(args.config)
        pool, it = None, map(_work, tasks)
    report = []
    for name, nv, cv, cat, why, dt in it:
        nat[name] = nv
        for s in ("train", "val", "test"):
            cands[s][name] = cv[s]
        P = nv["poses"]
        cats[name] = dict(object=name, category=cat, basis=why, n_poses=len(P),
                          pi="|".join(f"{p['pi']:.2f}" for p in P),
                          covered_pi=nv["diag"].get("covered_pi", ""),
                          n_train=len(cv["train"]), n_val=len(cv["val"]), n_test=len(cv["test"]))
        line = (f"{name:24s} {cat:10s} 자세 {len(P)} (π {cats[name]['pi']}, 덮음 {cats[name]['covered_pi']}) "
                f"후보 학습 {len(cv['train'])} / 검증 {len(cv['val'])} / 시험 {len(cv['test'])}  {dt:.1f}s")
        report.append(line)
        print(line, flush=True)
    if pool:
        pool.close()
        pool.join()
    save_pickle(nat, nat_p)
    save_pickle(cands, cand_p)
    cols = ["object", "category", "basis", "n_poses", "pi", "covered_pi", "n_train", "n_val", "n_test"]
    with open(cat_p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows([cats[n] for n in all_names if n in cats])
    with open(os.path.join(cfg["cache_dir"], "prepare_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(report)))
    if args.write_categories:
        with open(cfg["objects_csv"], encoding="utf-8-sig") as f:
            rd = csv.DictReader(f)
            fields, rows = rd.fieldnames, list(rd)
        for r in rows:
            if r["name"] in cats:
                r["category"] = cats[r["name"]]["category"]
        with open(cfg["objects_csv"], "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"범주를 {cfg['objects_csv']}의 category 열에 썼습니다.")
    counts = {}
    for c in cats.values():
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    print(f"\n범주: {counts}")
    print(f"저장: {nat_p}\n      {cand_p}\n      {cat_p}")


if __name__ == "__main__":
    main()
