"""[먼저 실행] 준비 확인: 패키지·캐시 파일, 템플릿 재현, 초기 설계 1회 평가, 실행 시간 추정.

실행 (ycb_coopt 폴더에서):
  python hand3/check_hand3.py
  python hand3/check_hand3.py --workers 11 --budget 1200

확인하는 것:
  1) 설계 변수 x0(템플릿에서 읽은 값)로 다시 만든 XML이 템플릿과 같은 모델인지
     (body·geom·site 위치, 질량, 관절·텐던·구동기 값, 물체 없이 닫았을 때 관절 각)
  2) 물체(apple) 형상·자연 놓임 자세·후보 수
  3) 초기 설계를 학습 세트로 한 번 채점 + 걸린 시간 → 예산만큼 돌리면 걸릴 시간
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mujoco       # noqa: E402
import numpy as np  # noqa: E402

from h3 import eval3                     # noqa: E402
from h3.apple import ObjectData          # noqa: E402
from h3.design import VARS, HandTemplate, Space  # noqa: E402


def free_close(m, t_end=1.0):
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    while d.time < t_end:
        d.ctrl[:] = m.actuator_ctrlrange[:, 1] * min(1.0, d.time / 0.3)
        mujoco.mj_step(m, d)
    return d.qpos.copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_hand3.yaml"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--budget", type=int, default=None)
    a = ap.parse_args()
    cfg = eval3.load_config(a.config)
    print(f"mujoco {mujoco.__version__} (v1/v2 결과는 3.3.7)")
    for k in ("template", "objects_pkl", "natural_pkl"):
        ok = os.path.exists(cfg[k]) if cfg.get(k) else False
        print(f"  {k:12s} {'OK ' if ok else '없음'} {cfg.get(k)}")
    tmpl = HandTemplate(cfg["template"])

    print("\n[1] 템플릿 재현")
    mA = mujoco.MjModel.from_xml_path(cfg["template"])
    mB = mujoco.MjModel.from_xml_string(tmpl.build(tmpl.x0))
    dA, dB = mujoco.MjData(mA), mujoco.MjData(mB)
    mujoco.mj_forward(mA, dA)
    mujoco.mj_forward(mB, dB)
    checks = [("body 위치", dA.xpos, dB.xpos), ("body 자세", dA.xmat, dB.xmat), ("geom 위치", dA.geom_xpos, dB.geom_xpos),
              ("geom 크기", mA.geom_size, mB.geom_size), ("site 위치", dA.site_xpos, dB.site_xpos),
              ("질량", mA.body_mass, mB.body_mass), ("관절 강성", mA.jnt_stiffness, mB.jnt_stiffness),
              ("텐던 길이", dA.ten_length, dB.ten_length), ("텐던 자연 길이", mA.tendon_lengthspring, mB.tendon_lengthspring),
              ("구동기", mA.actuator_gainprm, mB.actuator_gainprm),
              ("물체 없이 닫은 관절", free_close(mA), free_close(mB))]
    same = (mA.nbody, mA.ngeom, mA.nsite) == (mB.nbody, mB.ngeom, mB.nsite)
    worst = 0.0
    for name, x, y in checks:
        e = float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) if same else np.inf
        worst = max(worst, e)
        print(f"  {name:16s} 최대 차이 {e:.2e}")
    print("  -> " + ("같음" if worst < 1e-6 else "다름! design.py의 템플릿 읽기를 확인"))
    print("\n  초기 설계 x0 (템플릿에서 읽음) / 범위:")
    for n, desc in VARS:
        lo, hi = cfg["design_space"][n]
        print(f"    {n:18s} {tmpl.x0[n]:8.2f}   [{lo:g}, {hi:g}]   {desc}")
    Space(cfg["design_space"], tmpl.x0, cfg.get("fixed") or [])

    print("\n[2] 물체")
    obj = ObjectData(cfg["object_name"], cfg["objects_pkl"], cfg.get("natural_pkl"))
    cands = eval3.make_candidates(obj, cfg["candidates"], tmpl.center_x)
    print(f"  {obj.name}: 크기 {np.round(obj.extent * 1000, 1)} mm, 자연 놓임 자세 {obj.pose_source} "
          f"pi = {[round(p['pi'], 3) for p in obj.poses]}, 후보 {len(cands)}개")

    print("\n[3] 초기 설계 1회 평가 (학습 세트)")
    eval3.init_worker(cfg["_path"], "train")
    t0 = time.time()
    r = eval3.evaluate_designs([tmpl.x0], None, tmpl, obj, cands, cfg)[0]
    dt = time.time() - t0
    print(f"  J = {r['J']:.4f}, 시뮬레이션 {r['n_sim']}회, {dt:.1f} s (작업자 1개)")
    for row in r["rows"]:
        print(f"    {row['label']:24s} s={row['s']:.3f}  깊이 {row.get('depth_mm')} mm, 막은 것 {row.get('blocked_by', row.get('reason'))}")
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    budget = a.budget or cfg["budget"]
    est = dt * 4.5 * budget / workers   # 성공 파지가 늘면 외란 시험 때문에 평가가 4–5배 길어짐 (seed 0 실측)
    print(f"\n  예산 {budget}, 작업자 {workers}개면 대략 {est / 60:.0f}분 (성공 파지가 늘면 평가가 길어지는 것 반영한 거친 값)")
    print("준비 완료" if worst < 1e-6 else "템플릿 재현 실패 — 위 차이를 확인")


if __name__ == "__main__":
    main()
