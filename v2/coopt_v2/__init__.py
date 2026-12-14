"""v2 실험 코드 (섭동 성공률 점수, 자연 놓임 자세, 순차·교대·동시, nonsym 손가락별 패드).

v1 모듈(coopt.sim, coopt.geometry, coopt.pads, coopt.gripper, coopt.objects, coopt.evaluate,
coopt.config, coopt.runutil)을 그대로 가져다 쓰고, 바뀐 부분만 여기에 둔다. v1 파일은 고치지 않는다.

폴더 구조 (v2 스크립트는 ycb_coopt 폴더에서 `python v2/<스크립트>.py`로 실행):

    ycb_coopt/
      coopt/         v1 모듈 (sim.py 등) — v1·v2 공용 (v1/coopt에 두어도 됨)
      v1/            objects_cache/, objects.csv, *_gripper.xml, runs/, v1 스크립트
      v2/            v2 스크립트, config_v2.yaml, coopt_v2/(이 패키지). cache/, runs/는 실행하면 생김

이 패키지를 import하면 coopt/(sim.py 등)가 있는 곳을 찾아 sys.path에 넣는다. 찾는 순서는
ycb_coopt/coopt(공용) → ycb_coopt/v1/coopt. 다른 위치면 환경 변수 YCB_COOPT_DIR에 coopt의 상위 폴더를 넣는다.
"""
import os
import sys

V2_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # .../ycb_coopt/v2
ROOT = os.path.dirname(V2_DIR)                                          # .../ycb_coopt


def _find_lib_dir():
    """v1 모듈 coopt/(sim.py 등)가 들어 있는 폴더. 공용으로 ycb_coopt/coopt에 두거나 v1/coopt에 둔다."""
    env = os.environ.get("YCB_COOPT_DIR")
    cands = [env] if env else [ROOT, os.path.join(ROOT, "v1")]
    for d in cands:
        if os.path.isfile(os.path.join(d, "coopt", "sim.py")):
            return os.path.abspath(d)
    raise ImportError(
        "v1 모듈 coopt를 찾지 못했습니다. 다음 중 하나가 있어야 합니다: "
        + " 또는 ".join(os.path.join(d, "coopt", "sim.py") for d in cands)
        + "\n폴더 구조는 v2/README.md의 '폴더 구조'를 보세요. 다른 위치면 환경 변수 YCB_COOPT_DIR로 지정하세요.")


LIB_DIR = _find_lib_dir()                       # coopt/가 있는 폴더 (sys.path에 들어감)
V1_DIR = os.path.join(ROOT, "v1") if os.path.isdir(os.path.join(ROOT, "v1")) else ROOT   # v1 데이터·결과(runs/)
if LIB_DIR not in sys.path:
    sys.path.insert(1 if sys.path and sys.path[0] == V2_DIR else 0, LIB_DIR)
