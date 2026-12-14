"""파지 하나를 MuJoCo viewer로 보기 (책상 위 물체 → 닫기 → 책상 치움 → 유지).

    python view_grasp.py --layout sym --x0 --object apple                     # 그 물체 최고 파지 자동 선택
    python view_grasp.py --layout sym --design runs/exp1/sym/seed00/best.json --object mug
    python view_grasp.py --layout nonsym --x0 --object banana --rank 2        # 예측 순위 3번째 후보
    python view_grasp.py --layout sym --design runs/exp3/sym/seed00/best.json --object mug   # 패드 포함 설계
    python view_grasp.py --layout sym --x0 --flat 6 --object mug             # design0009 + 평평한 패드 6 mm
    python view_grasp.py ... --no-viewer                                       # 화면 없이 결과만
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coopt import evaluate as ev  # noqa: E402
from coopt import geometry as geo  # noqa: E402
from coopt.config import describe, design_to_K, flat_pad, load_config  # noqa: E402
from coopt.sim import Scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_exp1.yaml")
    ap.add_argument("--layout", required=True, choices=["sym", "nonsym"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--x0", action="store_true")
    g.add_argument("--design")
    ap.add_argument("--object", required=True)
    ap.add_argument("--set", default="train", choices=["train", "test"])
    ap.add_argument("--rank", type=int, default=None, help="예측 순위 n번째(0부터) 후보. 없으면 시뮬레이션 최고")
    ap.add_argument("--flat", type=float, help="평평한 패드(mm)를 붙여서 보기")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--slow", type=float, default=1.0, help="1이면 실시간")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.x0:
        design = dict(cfg["x0"])
    else:
        with open(args.design, encoding="utf-8") as f:
            design = json.load(f)["design"]
    if args.flat is not None:
        design.update(flat_pad(args.flat))
    ev.init_worker(cfg, args.layout, args.set)
    print(f"{args.layout} / {describe(design)} / {args.object}")
    res = ev.eval_object((0, design, args.object, True))
    rows = res["rows"]
    feas = sorted([r for r in rows if "eps" in r], key=lambda r: (-r["pred_q"], -r["eps"]))
    if args.rank is not None:
        pick = feas[args.rank]
    else:
        simmed = [r for r in rows if "sim" in r]
        if not simmed:
            raise SystemExit(f"가능한 파지 후보 없음 (예측: {[r['pred'] for r in rows][:10]} ...)")
        pick = max(simmed, key=lambda r: r["sim"]["q"])
    print(f"후보 {pick['label']} 깊이 {pick['depth_mm']} mm | 예측 {pick['pred']} {pick['pred_touched']} "
          f"eps {pick['eps']} | 예측 손가락 끝 상태 {pick.get('pred_end')}")
    print(f"예측 접촉점 (palm 좌표 mm, 물체를 미는 방향): {pick.get('pred_contacts')}")

    K = design_to_K(design)
    xml = ev._W["tmpl"].insert_object(ev.gripper_xml(design, cfg), *ev._W["snip"][args.object])
    sc = Scene(xml, ev._W["objs"][args.object], cfg, K["L_p"] + K["L_d"])
    c = ev._W["cands"][args.object][pick["cand"]]
    R = geo.frame_R_pb(c["a"], c["n"])
    p = geo.body_origin_in_palm(R, c["q_b"], pick["depth_mm"] / 1000)
    tables = sc.table_check(R, p)
    if not tables:
        raise SystemExit("책상 검사 불통과")
    viewer = None
    if not args.no_viewer:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(sc.m, sc.d)
    for tb in tables:
        out = sc.simulate(R, p, tb, viewer=viewer, realtime=args.slow > 0)
        print("시뮬레이션:", out)
        if out["q"] > 0:
            break
    if viewer is not None:
        input("Enter를 누르면 닫습니다")
        viewer.close()


if __name__ == "__main__":
    main()
