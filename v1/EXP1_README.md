# 실험 1-N / 1-S: 기구학 CMA-ES (YCB 78종)

- 실험 1-N = `sym` = `sym_gripper.xml` (두 손가락 같은 평면, 기존 bare_gripper)
- 실험 1-S = `nonsym` = `nonsym_gripper.xml` (손가락 z ±12 mm 엇갈림, 기존 design0009)
- 결과 폴더와 명령에서는 헷갈리지 않게 `sym` / `nonsym` 이름만 씁니다.

## 0. 설치
```
pip install mujoco numpy scipy cma pyyaml matplotlib
```
MuJoCo 3.3 이상에서 동작하도록 만들었습니다 (sandbox 확인: MuJoCo 4.1.0, Python 3.12).

## 1. 설정
`config_exp1.yaml`에서 `ycb_dir`를 실제 ycb 폴더로 바꿉니다.
바탕 화면이 OneDrive에 있으면 실제 경로는 `C:/Users/User/OneDrive/바탕 화면/...` 일 수 있으니
탐색기 주소창에서 복사해 넣으세요 (`/` 또는 `\\` 모두 됨).

나머지 주요 값: 물체 질량 0.3 kg 고정, F_pull 20 N, 변수 범위 L_total 80–150 mm, ratio 0.3–0.7,
G 50–150 mm, θ_open 10–45°, 시작점 design0009 기구학, CMA-ES σ0 0.25, popsize 8, seed당 270 평가.

## 2. 실행 순서
```
# (1) 물체 준비: ycb 폴더 → objects_cache/ + objects.csv
python prepare_objects.py

# objects.csv를 열어 include 열 확인 (0이면 제외). 최적화 전에 확정.
# prepare 출력의 flags 확인: multi_body(여러 body → 가장 큰 것만), static_world_geoms, too_large(단위?)

# (2) Stage 0: 기준선 · 질량 · 시간
python evaluate_design.py --layout sym    --x0
python evaluate_design.py --layout nonsym --x0
python evaluate_design.py --layout sym    --x0 --mass 0.1
python view_grasp.py --layout sym --x0 --object mug          # 눈으로 확인 (MuJoCo viewer)

# (3) 실험 1: seed 5개씩 (최소 5 round)
python run_exp1.py --layout sym    --seeds 0 1 2 3 4
python run_exp1.py --layout nonsym --seeds 0 1 2 3 4
#   끊기면 같은 명령에 --resume
#   두 배치를 동시에 돌리려면 --workers를 반씩 (예: 코어 12개면 각각 --workers 6)
#   seed를 더 늘리려면 --seeds 5 6 7 ...

# (4) 비교와 배치 결정
python compare_exp1.py
```

## 3. 물체 하나를 평가하는 방법
1. **파지 후보**: 물체의 (근사 최소 부피) OBB 축으로 접근 방향 a 6개 × 관절축 n 2개 = 12개.
   관절축 방향으로 80 mm보다 긴 물체는 ±0.25 L 위치도 추가.
   깊이는 가장 깊은 파지 r0부터 손끝까지 15 mm 간격 (최대 6단계).
   작은 물체는 손끝 쪽에서 잡아야 손가락이 책상에 닿지 않기 때문.
2. **깊이 탐색**: 열린 손에 물체를 palm 쪽으로 넣으며 처음 닿기 직전 위치(r0, 2 mm 여유).
3. **책상 검사**: 물체가 책상에 놓일 수 있는 면(볼록 껍질 면 중 무게중심이 그 면 위로 떨어지는 것)마다,
   열린 그리퍼가 책상을 뚫지 않고 그 파지 자세로 들어갈 수 있는지 계산.
   palm 뒤(팔 쪽)가 책상 아래를 향하는 자세는 제외.
4. **접촉 예측 (시뮬레이션 전, 기구학만)**: 물체 없이 닫을 때의 관절 경로를 따라 손가락을 굽혀 보다가
   - proximal이 먼저 닿으면 q1 고정, distal만 더 굽힘
   - distal이 먼저 닿으면 그 손가락은 거기서 멈춤 (동역학 결과와 맞추려고 이렇게 정함)
   - 손가락끼리 막히면(sym) 멈춤
   → 예상 접촉 링크(env/tip/실패), 접촉점·방향, 파지 품질 epsilon(Ferrari–Canny, μ 0.5).
5. **동역학 시뮬레이션 (예측 순위 상위부터, 물체당 최대 4개)**:
   물체를 책상(가상 평면)에 놓인 자세 그대로 두고 중력을 받는 상태에서 닫음(20 N, 0.3 s 램프 + 0.5 s 정착)
   → 책상을 치움(= 들어 올림) → 1 s 유지. 10 mm·15° 넘게 움직이면 실패.
   **들 수 있는 방향 찾기**: 책상 방향(=중력 방향) 후보 중 중력이 손가락 평면 안에 있는 것(링크가 받쳐 줌)부터,
   최대 2개까지 시도. 관절축 방향 중력은 마찰로만 버티므로 뒤로.
   env로 성공하면 그 물체는 거기서 끝.
6. **판정**: 링크 4개가 모두 물체에 닿으면 env, 양쪽 손가락 모두 닿지만 4개 미만이면 tip (palm만으로는 env 아님).

점수: 물체 s_o = 시뮬레이션으로 확인된 최고 (env 1, tip 0.2, 실패 0),
f_o = 예측 점수 평균(자세 관용도), **J = mean(s_o) + 0.01·mean(f_o)** (f항 최대값이 물체 1개 차이보다 작음).

## 4. 결과 파일
`runs/exp1/<sym|nonsym>/seedNN/`
- `evals.csv` 설계 평가 기록, `per_object.csv` 설계 × 물체 결과 (최고 파지 후보, 실패 원인)
- `best.json`, `best_gripper.xml`, `test_eval.json`, `test_per_object.csv`, `cma_state.pkl`, `run_meta.json`

실패 원인: `no_contact`, `one_side`(한쪽 손가락만), `finger_block`(sym에서 손끝끼리 막힘),
`slip`, `rot`, `roll`(접근축 둘레 회전), `no_feasible`(책상 때문에 가능한 자세 없음).

`runs/exp1/compare/`: `summary.csv`, `layout_decision.json`, `per_object_test.csv`, `curves.png`, `final.png`, `objects.png`

## 5. 시간 (참고)
가짜 물체 9종으로 측정: (설계, 물체) 하나에 약 0.25 s (sandbox 1코어). 78종 × popsize 8 → 12 workers면 세대당 약 15 s,
seed당 34세대 ≈ 10분. 실제 YCB 메쉬는 조각·꼭짓점이 많아 몇 배 더 걸릴 수 있음 → Stage 0의 `evaluate_design.py` 출력(CPU 시간)으로 확인.

## 6. 확인한 것 / 주의
- sandbox에서 가짜 YCB 폴더(형식 4가지: visual/collision class + freejoint, freejoint 없는 원시 geom,
  여러 body(구슬), urdf만 있는 물체)로 준비 → 실험 1 (sym·nonsym, seed 2개, 예산 24) → 이어 하기 → 시험 평가 → 비교까지 끝까지 돌려 봄.
  **실제 YCB 파일은 보지 못했으므로** 처음에 `prepare_objects.py` 출력과 `objects_cache/prepare_report.txt`를 확인해 주세요.
- 충돌 mesh는 조각마다 볼록 껍질로 바꿔 저장 (MuJoCo도 mesh 충돌을 볼록 껍질로 계산하므로 결과 같음).
  물체 XML에 충돌용 분해(collision 조각)가 없고 mesh 하나뿐이면 오목한 부분(머그 손잡이 구멍 등)이 메워짐.
- 접촉 예측은 낙관적 (가짜 물체에서 예측 env 중 일부만 실제 env). 그래서 점수는 시뮬레이션 결과로만 매기고,
  예측은 시뮬레이션 순서와 동점 정렬에만 씀.
- design0009 기구학으로 책상 위 컵(지름 60 mm)을 잡으면 distal만 닿는 경우가 많았음:
  distal 접촉력이 proximal을 벌림 한계까지 다시 밀어냄 (underactuated 손가락의 알려진 현상). 코드 문제 아님.
- 관절 한계를 `solreflimit 0.002`로 단단하게 함 (기본값이면 파지 중 q1이 한계를 4.8° 넘었음 → 지금 0.1° 미만).
- 시험 세트는 후보가 학습 세트의 약 5배라 J_test가 J_train보다 높게 나올 수 있음 → 배치·방법끼리 비교할 때만 사용.
- 패드(실험 2·3)와 배치 결정 조건 (b) 평평한 패드 비교는 아직 포함되지 않음.
