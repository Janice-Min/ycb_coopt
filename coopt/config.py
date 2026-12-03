"""설정 파일 읽기와 설계 변수 변환 (실험 1: 기구학 4, 실험 2: 패드 8, 실험 3: 12)."""
import copy
import hashlib
import json
import math
import os

import numpy as np
import yaml

KIN_KEYS = ["L_total_mm", "ratio", "G_mm", "th_open_deg"]
SIMPLE_PARTS = ["h0", "h1", "h2", "groove"]   # 단순 패드 하나의 변수 (palm 쪽 → 손끝 쪽 높이, 폭 방향 오목함)
DESIGN_KEYS = KIN_KEYS  # (이전 코드 호환)

DEFAULTS = {
    "pad": {
        "generator": "simple",        # simple | shape_e
        "shape_e_module": "shape_e_pad.py",
        "h_mm": [0.0, 10.0],          # 높이 제어값 (capsule 표면 위). min_h_mm 미만이면 그 자리는 패드 없음
        "groove_mm": [-4.0, 4.0],     # 폭 방향: +면 가장자리가 높음(오목, 감싸기), -면 가운데가 높음(볼록)
        "min_h_mm": 1.0,
        "width_mm": 20.0,
        "embed_mm": 3.0,
        "joint1_clear_mm": 3.0,
        "tip_clear_mm": 2.0,
        "chamfer_c_mm": 1.0,
        "n_u": 6,
        "n_v": 3,
        "x0": {"h0": 5.0, "h1": 5.0, "h2": 5.0, "groove": 0.0},
        "flat_sweep_mm": [2.0, 4.0, 6.0, 8.0, 10.0],
        # generator: shape_e 일 때 패드 하나의 변수와 범위 (PCA 계수 a1..ak + 두께 T)
        "shape_e_vars": {"a1": [-2.0, 2.0], "a2": [-2.0, 2.0], "a3": [-2.0, 2.0], "T": [2.0, 10.0]},
        "shape_e_x0": {"a1": 0.0, "a2": 0.0, "a3": 0.0, "T": 5.0},
    },
}


def _fill(base, new):
    for k, v in new.items():
        if k not in base:
            base[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(base[k], dict):
            _fill(base[k], v)


def load_config(path):
    path = os.path.abspath(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    _fill(cfg, DEFAULTS)
    base = os.path.dirname(path)

    def resolve(p):
        p = os.path.expanduser(str(p))
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))

    for key in ("ycb_dir", "cache_dir", "runs_dir"):
        if key in cfg:
            cfg[key] = resolve(cfg[key])
    cfg["templates"] = {k: resolve(v) for k, v in cfg["templates"].items()}
    cfg["pad"]["shape_e_module"] = resolve(cfg["pad"]["shape_e_module"])
    cfg["_config_path"] = path
    return cfg


def config_hash(cfg):
    keys = ["object", "sim", "plan", "score", "candidates", "design_space", "x0", "cmaes", "pad"]
    blob = json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


# ---------- 변수 공간 ----------
def pad_parts(cfg, gen=None):
    """패드 하나의 변수 이름 → 범위 (순서 유지)."""
    gen = gen or cfg["pad"]["generator"]
    if gen == "simple":
        h, g = tuple(cfg["pad"]["h_mm"]), tuple(cfg["pad"]["groove_mm"])
        return {"h0": h, "h1": h, "h2": h, "groove": g}
    return {k: tuple(v) for k, v in cfg["pad"]["shape_e_vars"].items()}


def pad_keys(cfg):
    return [f"{s}_{p}" for s in ("p", "d") for p in pad_parts(cfg)]


def var_keys(exp, cfg):
    return {1: KIN_KEYS, 2: pad_keys(cfg), 3: KIN_KEYS + pad_keys(cfg)}[int(exp)]


def space(cfg):
    sp = {k: tuple(cfg["design_space"][k]) for k in KIN_KEYS}
    for s in ("p", "d"):
        for p, rng in pad_parts(cfg).items():
            sp[f"{s}_{p}"] = rng
    return sp


def x_to_vals(x, keys, sp):
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    return {k: float(sp[k][0] + xi * (sp[k][1] - sp[k][0])) for xi, k in zip(x, keys)}


def vals_to_x(vals, keys, sp):
    return np.array([(vals[k] - sp[k][0]) / (sp[k][1] - sp[k][0]) for k in keys])


def pad_x0(cfg):
    pc = cfg["pad"]
    x0 = pc["x0"] if pc["generator"] == "simple" else pc["shape_e_x0"]
    return {f"{s}_{p}": float(x0[p]) for s in ("p", "d") for p in pad_parts(cfg)}


def flat_pad(h):
    """대조군용 평평한 패드 (생성기와 상관없이 단순 패드로 만듦)."""
    out = {f"{s}_{p}": (0.0 if p == "groove" else float(h)) for s in ("p", "d") for p in SIMPLE_PARTS}
    out["pad_gen"] = "simple"
    return out


def cmaes_setting(cfg, exp):
    """(popsize, budget). 예전 config처럼 숫자 하나면 실험 1 값으로 보고, 2·3은 기본값."""
    cc = cfg["cmaes"]
    n = len(var_keys(exp, cfg))

    def pick(v, default):
        if isinstance(v, dict):
            return v.get(exp, v.get(str(exp), default))
        return v if exp == 1 else default

    pop = pick(cc.get("popsize"), 4 + int(math.floor(3 * math.log(n))))
    bud = pick(cc.get("budget"), {1: 270, 2: 530, 3: 800}[int(exp)])
    return int(pop), int(bud)


# ---------- 설계 dict ----------
def design_to_K(design):
    """설계 dict → 그리퍼 XML에 쓰는 기구학 값 (m, rad)."""
    L = design["L_total_mm"] / 1000.0
    Lp = L * design["ratio"]
    return dict(L_p=Lp, L_d=L - Lp, G=design["G_mm"] / 1000.0,
                th_open=np.radians(design["th_open_deg"]))


def pad_params(design, cfg):
    """설계 dict → (생성기 이름, {"p": {...}, "d": {...}}) 또는 패드 없음이면 None."""
    gen = design.get("pad_gen", cfg["pad"]["generator"])
    parts = list(pad_parts(cfg, gen))
    if not all(f"{s}_{p}" in design for s in ("p", "d") for p in parts):
        return None
    return gen, {s: {p: design[f"{s}_{p}"] for p in parts} for s in ("p", "d")}


def describe(design):
    K = design_to_K(design)
    s = (f"L_p {K['L_p']*1000:.1f} / L_d {K['L_d']*1000:.1f} mm, "
         f"G {design['G_mm']:.1f} mm, th_open {design['th_open_deg']:.1f} deg")
    pk = sorted(k for k in design if k[:2] in ("p_", "d_"))
    if pk:
        s += " | pad " + ", ".join(f"{k} {design[k]:.2f}" for k in pk)
    return s


# ---------- 이전 이름 (실험 1 코드 호환) ----------
def x_to_design(x, design_space):
    return x_to_vals(x, KIN_KEYS, {k: tuple(design_space[k]) for k in KIN_KEYS})


def design_to_x(design, design_space):
    return vals_to_x(design, KIN_KEYS, {k: tuple(design_space[k]) for k in KIN_KEYS})
