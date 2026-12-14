"""YCB 폴더 → 물체 캐시 + 파지 후보(학습/시험) + objects.csv.

    python prepare_objects.py --config config_exp1.yaml
    python prepare_objects.py --config config_exp1.yaml --only apple banana   # 일부만 (빠른 확인)

결과 (cache_dir):
    objects.pkl      물체별 볼록 조각, 질량 특성, 안정 자세
    candidates.pkl   {"train": {이름: [후보...]}, "test": {...}}
    prepare_report.txt
objects.csv (설정 파일 폴더): include 열을 0으로 바꾸면 그 물체는 실험에서 빠짐.
    이미 있으면 include / category / note 열은 유지하고 나머지만 갱신.
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np

from coopt import geometry as geo
from coopt import objects as ob
from coopt.config import load_config
from coopt.gripper import GripperTemplate

KEEP_COLS = ("include", "category", "note")


def read_csv(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig") as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_exp1.yaml")
    ap.add_argument("--only", nargs="*", help="이 물체들만 처리 (기존 캐시에 덮어쓰기)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cc = cfg["candidates"]
    files = ob.list_ycb(cfg["ycb_dir"])
    if not files:
        raise SystemExit(f"YCB 파일(.xml/.urdf)을 찾지 못함: {cfg['ycb_dir']}")
    if args.only:
        files = {k: v for k, v in files.items() if k in set(args.only)}
    print(f"물체 {len(files)}개: {cfg['ycb_dir']}")

    obj_path = os.path.join(cfg["cache_dir"], "objects.pkl")
    cand_path = os.path.join(cfg["cache_dir"], "candidates.pkl")
    objs = ob.load_pickle(obj_path) if (args.only and os.path.exists(obj_path)) else {}
    cands = ob.load_pickle(cand_path) if (args.only and os.path.exists(cand_path)) else {"train": {}, "test": {}}
    templates = {k: GripperTemplate(p, k) for k, p in cfg["templates"].items()}
    report = []

    for i, (name, path) in enumerate(files.items()):
        t0 = time.time()
        rng = np.random.default_rng([cc["seed"], i, len(name)])
        try:
            o = ob.extract(path)
        except Exception as e:
            report.append(f"[FAIL] {name}: 불러오기 실패 — {e}")
            print(report[-1])
            continue
        o["name"] = name
        o["hull_pts"] = np.vstack([ob.piece_points(p) for p in o["pieces"]])
        o["surface"] = ob.sample_surface(o["pieces"], cc["n_surface"], rng)
        ext = geo.obb(o["surface"])[2]
        if ext.max() > 1.0:
            o["flags"].append("too_large(>1 m): 단위(mm?) 확인")
        if ext.min() < 0.004:
            o["flags"].append("thin(<4 mm)")
        try:
            o["rest"] = ob.rest_facets(o["hull_pts"], o["com"])
        except Exception as e:
            o["rest"] = None
            o["flags"].append(f"rest_pose_failed({e})")
        tr, box = geo.make_train_candidates(o["surface"], cc)
        te = geo.make_test_candidates(o["surface"], tr, cc, rng)
        o["obb_ext"] = box["ext"]
        # 두 그리퍼 템플릿에 넣어 컴파일 확인
        compile_err = ""
        for lay, t in templates.items():
            try:
                xml = t.insert_object(t.build_xml(t.K0, cfg["sim"]),
                                      *ob.object_snippet(o, cfg["object"]["mass"], cfg["object"]["friction"]))
                mujoco.MjModel.from_xml_string(xml)
            except Exception as e:
                compile_err = f"{lay}: {e}"
        o["compile_error"] = compile_err
        objs[name] = o
        cands["train"][name] = tr
        cands["test"][name] = te
        line = (f"[{'OK ' if not compile_err else 'ERR'}] {name}: 조각 {len(o['pieces'])}, "
                f"크기 {np.round(np.sort(ext)[::-1]*1000,0)} mm, 원래 질량 {o['mass_orig']:.3f} kg, "
                f"놓일 수 있는 면 {0 if o['rest'] is None else len(o['rest']['d'])}, 후보 학습 {len(tr)} / 시험 {len(te)}, "
                f"{time.time()-t0:.1f}s" + (f", flags {o['flags']}" if o["flags"] else "")
                + (f", 컴파일 오류 {compile_err}" if compile_err else ""))
        report.append(line)
        print(line)

    ob.save_pickle(objs, obj_path)
    ob.save_pickle(cands, cand_path)

    # objects.csv 병합
    csv_path = os.path.join(os.path.dirname(cfg["_config_path"]), "objects.csv")
    old = read_csv(csv_path)
    cols = ["name", "include", "category", "note", "n_pieces", "n_mesh_pieces", "ext1_mm", "ext2_mm",
            "ext3_mm", "mass_orig_kg", "n_stable", "n_train", "n_test", "flags", "compile_error"]
    rows = []
    for name in sorted(objs):
        o = objs[name]
        e = np.sort(o["obb_ext"])[::-1] * 1000
        r = dict(name=name, include="1" if not o["compile_error"] else "0", category="", note="",
                 n_pieces=len(o["pieces"]), n_mesh_pieces=sum(p["type"] == "mesh" for p in o["pieces"]),
                 ext1_mm=f"{e[0]:.1f}", ext2_mm=f"{e[1]:.1f}", ext3_mm=f"{e[2]:.1f}",
                 mass_orig_kg=f"{o['mass_orig']:.4f}", n_stable=0 if o["rest"] is None else len(o["rest"]["d"]),
                 n_train=len(cands["train"][name]), n_test=len(cands["test"][name]),
                 flags="; ".join(o["flags"]), compile_error=o["compile_error"])
        if name in old:
            for k in KEEP_COLS:
                if old[name].get(k, "") != "":
                    r[k] = old[name][k]
        rows.append(r)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(cfg["cache_dir"], "prepare_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    n_in = sum(r["include"] == "1" for r in rows)
    print(f"\n저장: {obj_path}\n      {cand_path}\n      {csv_path} (포함 {n_in}/{len(rows)})")
    print("objects.csv의 include 열로 실험 대상 물체를 정하세요 (최적화 전에 확정).")


if __name__ == "__main__":
    main()
