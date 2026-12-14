"""v2 설정 읽기와 설계 변수 (기구학 4 + 패드: sym 8 / nonsym 손가락별 16).

설계 dict 키
  기구학: L_total_mm, ratio, G_mm, th_open_deg
  패드 (sym, 두 손가락 거울 대칭): p_h0 p_h1 p_h2 p_groove  d_h0 d_h1 d_h2 d_groove
  패드 (nonsym, 손가락별): up_* ud_* (위 손가락 proximal/distal), lp_* ld_* (아래 손가락)
  패드 키가 하나도 없으면 패드 없음. v1 설계(p_*/d_*)는 nonsym에서도 두 손가락에 같은 패드로 읽는다.
"""
import copy
import csv
import hashlib
import json
import os

import numpy as np
import yaml

from . import V1_DIR

from coopt.config import DEFAULTS as V1_DEFAULTS
from coopt.config import KIN_KEYS, design_to_K, vals_to_x, x_to_vals  # noqa: F401  (다시 내보냄)

PARTS = ["h0", "h1", "h2", "groove"]
MIRROR_PADS = ["p", "d"]                       # sym
FINGER_PADS = ["up", "ud", "lp", "ld"]         # nonsym: (upper|lower) × (prox|dist)
FINGER_OF = {"up": ("upper", "p"), "ud": ("upper", "d"), "lp": ("lower", "p"), "ld": ("lower", "d")}


def _fill(base, new):
    for k, v in new.items():
        if k not in base:
            base[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(base[k], dict):
            _fill(base[k], v)


def load_config2(path):
    path = os.path.abspath(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    _fill(cfg, V1_DEFAULTS)
    base = os.path.dirname(path)

    def resolve(p):
        p = os.path.expanduser(str(p))
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))

    for key in ("v1_cache_dir", "cache_dir", "runs_dir", "objects_csv"):
        cfg[key] = resolve(cfg[key])
    cfg["templates"] = {k: resolve(v) for k, v in cfg["templates"].items()}
    cfg["pad"]["shape_e_module"] = resolve(cfg["pad"].get("shape_e_module", os.path.join(V1_DIR, "shape_e_pad.py")))
    cfg["_config_path"] = path
    return cfg


def config_hash2(cfg):
    keys = ["object", "sim", "plan", "score", "trials", "natural", "candidates", "design_space", "x0",
            "pad", "budget", "methods", "cmaes"]
    blob = json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def all_objects(cfg, only=None):
    """objects.csv의 물체 78종 (include 열과 상관없이 모두). only가 있으면 그 물체만."""
    with open(cfg["objects_csv"], encoding="utf-8-sig") as f:
        names = [r["name"] for r in csv.DictReader(f)]
    if only and only != ["all"]:
        missing = sorted(set(only) - set(names))
        if missing:
            raise SystemExit(f"objects.csv에 없는 물체: {missing}")
        names = [n for n in names if n in set(only)]
    return names


# ---------------------------------------------------------------- 변수 공간
def per_finger(cfg, layout):
    return bool(cfg["pad"].get("per_finger", {}).get(layout, False))


def pad_keys2(cfg, layout):
    groups = FINGER_PADS if per_finger(cfg, layout) else MIRROR_PADS
    return [f"{g}_{p}" for g in groups for p in PARTS]


def keys_for(cfg, layout, which):
    """which: 'K' (기구학), 'P' (패드), 'all'."""
    return {"K": list(KIN_KEYS), "P": pad_keys2(cfg, layout),
            "all": list(KIN_KEYS) + pad_keys2(cfg, layout)}[which]


def space2(cfg, layout):
    sp = {k: tuple(cfg["design_space"][k]) for k in KIN_KEYS}
    h, g = tuple(cfg["pad"]["h_mm"]), tuple(cfg["pad"]["groove_mm"])
    for k in pad_keys2(cfg, layout):
        sp[k] = g if k.endswith("groove") else h
    return sp


def flat_pad2(cfg, layout, h):
    return {k: (0.0 if k.endswith("groove") else float(h)) for k in pad_keys2(cfg, layout)}


def start_pad2(cfg, layout):
    x0 = cfg["pad"]["x0"]
    return {k: float(x0[k.split("_", 1)[1]]) for k in pad_keys2(cfg, layout)}


def x0_design2(cfg, layout, with_pad=True):
    d = {k: float(cfg["x0"][k]) for k in KIN_KEYS}
    if with_pad:
        d.update(start_pad2(cfg, layout))
    return d


def has_pad(design):
    return any(k.split("_", 1)[0] in MIRROR_PADS + FINGER_PADS and k.endswith(tuple(PARTS))
               for k in design)


def pad_params2(design, cfg, layout):
    """설계 → {'upper': {'p': {...}, 'd': {...}}, 'lower': {...}} 또는 패드 없음이면 None."""
    def grab(prefix):
        if all(f"{prefix}_{p}" in design for p in PARTS):
            return {p: float(design[f"{prefix}_{p}"]) for p in PARTS}
        return None

    fp = {g: grab(g) for g in FINGER_PADS}
    if all(v is not None for v in fp.values()):
        return {"upper": {"p": fp["up"], "d": fp["ud"]}, "lower": {"p": fp["lp"], "d": fp["ld"]}}
    mp = {g: grab(g) for g in MIRROR_PADS}
    if all(v is not None for v in mp.values()):
        return {"upper": {"p": mp["p"], "d": mp["d"]}, "lower": {"p": mp["p"], "d": mp["d"]}}
    return None


def to_layout_keys(design, cfg, layout):
    """다른 표현의 설계(v1 거울 패드 등)를 이 배치의 키로 바꿈. 패드 없으면 기구학만."""
    out = {k: float(design[k]) for k in KIN_KEYS}
    pp = pad_params2(design, cfg, layout)
    if pp is None:
        return out
    if per_finger(cfg, layout):
        for g, (finger, link) in FINGER_OF.items():
            out.update({f"{g}_{p}": pp[finger][link][p] for p in PARTS})
    else:
        out.update({f"p_{p}": pp["upper"]["p"][p] for p in PARTS})
        out.update({f"d_{p}": pp["upper"]["d"][p] for p in PARTS})
    return out


def design_vector(design, cfg, layout):
    """정규화 공간 [0,1] 벡터 (모든 키). 패드 없음 = 높이 0, groove 0 (물리적으로 같음)."""
    sp = space2(cfg, layout)
    d = to_layout_keys(design, cfg, layout)
    if not has_pad(d):
        d.update({k: 0.0 for k in pad_keys2(cfg, layout)})
    keys = keys_for(cfg, layout, "all")
    return np.clip(vals_to_x(d, keys, sp), 0.0, 1.0)


def describe2(design):
    K = design_to_K(design)
    s = (f"L_p {K['L_p']*1000:.1f} / L_d {K['L_d']*1000:.1f} mm, "
         f"G {design['G_mm']:.1f} mm, th_open {design['th_open_deg']:.1f} deg")
    pk = [k for k in design if k not in KIN_KEYS and k.split("_", 1)[0] in MIRROR_PADS + FINGER_PADS]
    if pk:
        s += " | pad " + ", ".join(f"{k} {design[k]:.2f}" for k in sorted(pk))
    else:
        s += " | 패드 없음"
    return s


# ---------------------------------------------------------------- 예산 나누기
def phase_plan(cfg, method, budget=None):
    """방법 → [(단계 이름, 변수 묶음 'K'|'P'|'all', 예산, 라운드)] (합 = B 정확히).
    순차: K(패드 없음) → P. 교대: (K → P) × rounds. 동시: all."""
    B = int(budget or cfg["budget"])
    if method == "sim":
        return [("ALL", "all", B, 1)]
    if method == "seq":
        bk = int(round(B * cfg["methods"]["seq"]["K_frac"]))
        return [("K", "K", bk, 1), ("P", "P", B - bk, 1)]
    if method == "alt":
        mc = cfg["methods"]["alt"]
        n = int(mc["rounds"])
        per = [B // n + (1 if i < B % n else 0) for i in range(n)]
        out = []
        for i, b in enumerate(per):
            bk = int(round(b * mc["K_frac"]))
            out += [(f"K{i+1}", "K", bk, i + 1), (f"P{i+1}", "P", b - bk, i + 1)]
        return out
    raise ValueError(method)
