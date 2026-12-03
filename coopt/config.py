"""설정 파일 읽기와 실험 1 설계 변수 변환."""
import hashlib
import json
import os

import numpy as np
import yaml

DESIGN_KEYS = ["L_total_mm", "ratio", "G_mm", "th_open_deg"]




def load_config(path):
    path = os.path.abspath(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = os.path.dirname(path)

    def resolve(p):
        p = os.path.expanduser(str(p))
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))

    for key in ("ycb_dir", "cache_dir", "runs_dir"):
        if key in cfg:
            cfg[key] = resolve(cfg[key])
    cfg["templates"] = {k: resolve(v) for k, v in cfg["templates"].items()}
    cfg["_config_path"] = path
    return cfg


def config_hash(cfg):
    keys = ["object", "sim", "plan", "score", "candidates", "design_space", "x0", "cmaes"]
    blob = json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


# ---------- 설계 변수 (실험 1: 4개) ----------
def x_to_design(x, space):
    """정규화 x ∈ [0,1]^4 → 설계 dict (mm, deg)."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    out = {}
    for xi, k in zip(x, DESIGN_KEYS):
        lo, hi = space[k]
        out[k] = float(lo + xi * (hi - lo))
    return out


def design_to_x(design, space):
    return np.array([(design[k] - space[k][0]) / (space[k][1] - space[k][0]) for k in DESIGN_KEYS])


def design_to_K(design):
    """설계 dict → 그리퍼 XML에 쓰는 값 (m, rad)."""
    L = design["L_total_mm"] / 1000.0
    Lp = L * design["ratio"]
    return dict(L_p=Lp, L_d=L - Lp, G=design["G_mm"] / 1000.0,
                th_open=np.radians(design["th_open_deg"]))


def describe(design):
    K = design_to_K(design)
    return (f"L_p {K['L_p']*1000:.1f} / L_d {K['L_d']*1000:.1f} mm, "
            f"G {design['G_mm']:.1f} mm, th_open {design['th_open_deg']:.1f} deg")
