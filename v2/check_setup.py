"""[먼저] v2를 돌릴 준비가 됐는지 확인 — 폴더 구조, 패키지, MuJoCo 버전, 입력 파일, 그리퍼 만들기.

실행 (ycb_coopt 폴더에서 — v1/, v2/가 들어 있는 폴더)
    python v2/check_setup.py
    python v2/check_setup.py --config v2/config_v2.yaml

하는 일 (아무 파일도 만들거나 고치지 않음)
    1) 패키지와 버전: mujoco는 v1 결과와 같은 3.3.7이어야 함 (다르면 경고)
    2) v1 모듈 coopt (ycb_coopt/coopt 또는 v1/coopt)의 8개: sim, geometry, pads, gripper, objects, evaluate, config, runutil
    3) config_v2.yaml의 입력 경로: v1/objects_cache/objects.pkl, v1/objects.csv, 그리퍼 템플릿 2개
    4) objects.csv의 물체 78종이 objects.pkl에 모두 있는지
    5) 시작 설계(x0)로 sym·nonsym 그리퍼 MJCF를 만들어 MuJoCo로 불러 보기
    6) 남아 있으면 헷갈리는 예전 파일 (coopt 두 벌, coopt/v2, ycb_coopt/objects_cache 등) 알려 주기
    7) prepare_v2.py 결과(v2/cache)가 있는지 → 다음에 할 단계 안내

끝에 "준비 완료"가 나오면 python v2/prepare_v2.py부터 시작한다.
"""
import argparse
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

OK, WARN, BAD = "  [OK]  ", "  [주의]", "  [문제]"
problems = []


def say(tag, msg):
    print(f"{tag} {msg}")
    if tag == BAD:
        problems.append(msg)


def check_packages():
    print("1) 패키지")
    need = [("mujoco", "mujoco"), ("numpy", "numpy"), ("scipy", "scipy"), ("cma", "cma"),
            ("yaml", "pyyaml"), ("matplotlib", "matplotlib"), ("PIL", "pillow"),
            ("imageio", "imageio"), ("imageio_ffmpeg", "imageio-ffmpeg")]
    for mod, pip_name in need:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "?")
            if mod == "mujoco" and ver != "3.3.7":
                say(WARN, f"mujoco {ver} — v1 결과는 3.3.7로 만들었음. "
                          f"v2만 비교할 거면 괜찮지만 v1 설계와 비교할 땐 pip install mujoco==3.3.7")
            elif mod in ("imageio", "imageio_ffmpeg"):
                say(OK, f"{pip_name} {ver} (녹화용)")
            else:
                say(OK, f"{pip_name} {ver}")
        except ImportError:
            tag = WARN if mod in ("imageio", "imageio_ffmpeg", "matplotlib") else BAD
            say(tag, f"{pip_name} 없음 → pip install -r v2/requirements.txt")
    print(f"        python {sys.version.split()[0]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config_v2.yaml"))
    args = ap.parse_args()

    check_packages()

    print("\n2) v1 모듈 coopt")
    try:
        import coopt_v2
    except ImportError as e:
        say(BAD, str(e))
        return finish()
    say(OK, f"coopt 위치: {os.path.join(coopt_v2.LIB_DIR, 'coopt')}   v1 폴더: {coopt_v2.V1_DIR}")
    root = coopt_v2.ROOT
    n_before = len(problems)
    for m in ("sim", "geometry", "pads", "gripper", "objects", "evaluate", "config", "runutil"):
        try:
            mod = importlib.import_module(f"coopt.{m}")
            want = os.path.join(coopt_v2.LIB_DIR, "coopt")
            if not os.path.abspath(mod.__file__).startswith(want):
                say(BAD, f"coopt.{m}을 {want}가 아닌 곳에서 불러옴: {mod.__file__}")
        except Exception as e:  # noqa: BLE001
            say(BAD, f"coopt.{m} 불러오기 실패: {e}")
    if len(problems) == n_before:
        say(OK, "coopt 모듈 8개")

    print("\n3) 설정과 입력 파일")
    from coopt_v2.config2 import all_objects, load_config2, x0_design2
    try:
        cfg = load_config2(args.config)
    except Exception as e:  # noqa: BLE001
        say(BAD, f"설정 파일을 읽지 못함 ({args.config}): {e}")
        return finish()
    say(OK, f"설정: {cfg['_config_path']}")
    pkl = os.path.join(cfg["v1_cache_dir"], "objects.pkl")
    files = [("물체 캐시", pkl), ("물체 목록", cfg["objects_csv"]),
             ("sym 템플릿", cfg["templates"]["sym"]), ("nonsym 템플릿", cfg["templates"]["nonsym"])]
    for label, p in files:
        say(OK if os.path.isfile(p) else BAD, f"{label}: {p}" + ("" if os.path.isfile(p) else "  ← 없음"))
    if any(not os.path.isfile(p) for _, p in files):
        old = os.path.join(root, "objects_cache", "objects.pkl")
        if not os.path.isfile(pkl) and os.path.isfile(old):
            print(f"        → {os.path.dirname(old)} 폴더를 v1 폴더 안으로 옮기세요.")
        return finish()

    print("\n4) 물체")
    from coopt.objects import load_pickle
    objs = load_pickle(pkl)
    try:
        names = all_objects(cfg)
    except SystemExit as e:
        say(BAD, str(e))
        return finish()
    missing = [n for n in names if n not in objs]
    if missing:
        say(BAD, f"objects.csv에는 있지만 objects.pkl에 없는 물체 {len(missing)}개: {missing[:5]} …")
    else:
        say(OK, f"물체 {len(names)}종 (objects.csv와 objects.pkl 일치)")
    if len(names) != 78:
        say(WARN, f"물체가 78종이 아님 ({len(names)})")

    print("\n5) 그리퍼 만들기 (시작 설계 x0)")
    import mujoco
    from coopt.gripper import GripperTemplate
    from coopt_v2 import eval2 as ev
    for layout in ("sym", "nonsym"):
        try:
            t = GripperTemplate(cfg["templates"][layout], layout)
            xml = ev.gripper_xml2(x0_design2(cfg, layout), cfg, layout, keep_object=True, tmpl=t)
            m = mujoco.MjModel.from_xml_string(xml)
            say(OK, f"{layout}: body {m.nbody}, joint {m.njnt}, geom {m.ngeom}")
        except Exception as e:  # noqa: BLE001
            say(BAD, f"{layout} 그리퍼를 만들지 못함: {type(e).__name__}: {e}")

    print("\n6) 예전 위치에 남은 것")
    found = False
    v1 = os.path.join(root, "v1")
    if coopt_v2.V1_DIR != os.path.abspath(root):
        if os.path.exists(os.path.join(root, "objects_cache")):
            say(WARN, f"{os.path.join(root, 'objects_cache')} — 예전 위치. v2는 v1/objects_cache를 읽으니 지워도 됨")
            found = True
        both = [d for d in (root, v1) if os.path.isfile(os.path.join(d, "coopt", "sim.py"))]
        if len(both) == 2:
            say(WARN, f"coopt가 두 곳에 있음. v2는 {os.path.join(coopt_v2.LIB_DIR, 'coopt')}를 씀. "
                      f"헷갈리지 않게 하나만 두세요")
            found = True
        if os.path.isdir(os.path.join(root, "coopt", "v2")):
            say(WARN, f"{os.path.join(root, 'coopt', 'v2')} — 예전 v2 모듈 (이제 v2/coopt_v2). 지워도 됨")
            found = True
    for p in (os.path.join(HERE, "view_seeds.py"), os.path.join(root, "requirements.txt")):
        if os.path.exists(p):
            say(WARN, f"{p} — v2에서 쓰지 않음 (view_seeds.py는 v1 폴더에 있는 것을 씀)")
            found = True
    if not found:
        say(OK, "없음")

    print("\n7) 다음 단계")
    nat = os.path.join(cfg["cache_dir"], "natural.pkl")
    cand = os.path.join(cfg["cache_dir"], "candidates_v2.pkl")
    if os.path.isfile(nat) and os.path.isfile(cand):
        say(OK, f"prepare_v2.py 결과 있음 ({cfg['cache_dir']}) → python v2/pilot.py 또는 v2/run_opt_v2.py")
    else:
        print("        prepare_v2.py 결과 없음 → python v2/prepare_v2.py --write-categories")
    return finish()


def finish():
    print()
    if problems:
        print(f"문제 {len(problems)}개 — 위의 [문제] 줄을 고친 뒤 다시 실행하세요.")
        return 1
    print("준비 완료.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
