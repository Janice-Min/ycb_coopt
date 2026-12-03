"""실행 스크립트 공통 도구."""
import csv
import multiprocessing as mp
import os

from . import evaluate as ev

OBJ_COLS = ["eval_id", "object", "s_o", "f_o", "n_sim", "n_feasible", "n_pred_env", "best_label",
            "best_depth_mm", "best_kind", "best_reason", "best_roll_deg", "overshoot_deg", "t", "error"]


def included_objects(cfg, only=None):
    path = os.path.join(os.path.dirname(cfg["_config_path"]), "objects.csv")
    if not os.path.exists(path):
        raise SystemExit("objects.csv가 없습니다. 먼저 prepare_objects.py를 실행하세요.")
    with open(path, encoding="utf-8-sig") as f:
        names = [r["name"] for r in csv.DictReader(f) if r["include"].strip() == "1"]
    if only:
        missing = set(only) - set(names)
        if missing:
            print(f"경고: objects.csv에서 포함되지 않았거나 없는 물체: {sorted(missing)}")
        names = [n for n in names if n in set(only)]
    if not names:
        raise SystemExit("평가할 물체가 없습니다.")
    return names


def make_pool(cfg, layout, cand_set, workers):
    if workers <= 1:
        ev.init_worker(cfg, layout, cand_set)
        return None
    return mp.get_context("spawn").Pool(workers, initializer=ev.init_worker,
                                        initargs=(cfg, layout, cand_set))


def close_pool(pool):
    if pool:
        pool.close()
        pool.join()


def obj_row(eval_id, r):
    out = {k: r.get(k, "") for k in OBJ_COLS}
    out["eval_id"] = eval_id
    out["error"] = (r.get("error") or "").splitlines()[0][:200] if r.get("error") else ""
    return out


def append_csv(path, rows, cols):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def run_dir(cfg, exp, layout, seed, tag=""):
    return os.path.join(cfg["runs_dir"], f"exp{exp}", layout + tag, f"seed{seed:02d}")
