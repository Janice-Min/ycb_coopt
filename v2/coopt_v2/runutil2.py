"""v2 실행 스크립트 공통 도구: 결과 폴더, 작업자 풀, CSV/JSON."""
import json
import multiprocessing as mp
import os
import platform

from coopt.runutil import append_csv, read_csv  # noqa: F401  (다시 내보냄)
from . import eval2 as ev

METHODS = ("seq", "alt", "sim")
METHOD_NAME = {"seq": "순차", "alt": "교대", "sim": "동시"}
OBJ_COLS2 = ["eval_id", "object", "s_o", "s_pose", "f_o", "n_sim", "n_feasible", "best_label", "best_r",
             "best_ks", "main_reason", "t", "error"]


def run_dir2(cfg, layout, method, seed, tag=""):
    return os.path.join(cfg["runs_dir"], layout, method, f"seed{int(seed):02d}{tag}")


def parse_seeds(vals):
    """['0', '1', '5-9'] → [0, 1, 5, 6, 7, 8, 9]"""
    out = []
    for v in vals:
        v = str(v)
        if "-" in v:
            a, b = v.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(v))
    return out


def make_pool2(cfg, layout, cand_set, workers, overrides=None):
    if workers <= 1:
        ev.init_worker2(cfg, layout, cand_set, overrides)
        return None
    return mp.get_context("spawn").Pool(workers, initializer=ev.init_worker2,
                                        initargs=(cfg, layout, cand_set, overrides))


def close_pool(pool):
    if pool:
        pool.close()
        pool.join()


def obj_row2(eval_id, r):
    out = {k: r.get(k, "") for k in OBJ_COLS2}
    out["eval_id"] = eval_id
    out["error"] = (r.get("error") or "").splitlines()[0][:200] if r.get("error") else ""
    return out


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def versions():
    import numpy as np
    out = dict(python=platform.python_version(), numpy=np.__version__,
               mujoco=__import__("mujoco").__version__)
    try:
        out["cma"] = __import__("cma").__version__
    except Exception:
        pass
    return out


def write_jsonl(path, recs):
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_categories(cfg):
    """{물체: 범주} (prepare_v2.py가 만든 cache/categories.csv)."""
    import csv
    p = os.path.join(cfg["cache_dir"], "categories.csv")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8-sig") as f:
        return {r["object"]: r["category"] for r in csv.DictReader(f)}


def J_by_category(per_obj, cats):
    """범주 균형 J: 범주별 평균 s_o의 평균. 반환 (J_cat, {범주: (평균, 물체 수)})."""
    import numpy as np
    by = {}
    for r in per_obj:
        by.setdefault(cats.get(r["object"], "unknown"), []).append(float(r["s_o"]))
    table = {c: (float(np.mean(v)), len(v)) for c, v in sorted(by.items())}
    return (float(np.mean([m for m, _ in table.values()])) if table else 0.0), table


def design_from_row(row, cfg, layout):
    """evals.csv 행 → 설계 dict (패드 없으면 기구학만)."""
    from .config2 import KIN_KEYS, pad_keys2
    d = {k: float(row[k]) for k in KIN_KEYS}
    if str(row.get("has_pad", "0")) == "1":
        d.update({k: float(row[k]) for k in pad_keys2(cfg, layout)})
    return d
