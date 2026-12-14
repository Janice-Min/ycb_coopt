# v2 실험 코드 — YCB 그리퍼 기구학·패드 순차 / 교대 / 동시 최적화

설계 문서 "YCB 그리퍼 최적화 실험 설계 v2"를 그대로 옮긴 코드다. v2 코드는 모두 `v2/` 안에 있고, v1 폴더의 코드와 데이터는 **읽기만** 한다(예외: `prepare_v2.py --write-categories`는 `v1/objects.csv`의 category 열을 채운다).

v1에서 바뀐 것 한 줄 요약: 파지 하나를 **섭동 시행 R회의 성공률**로 채점하고, 물체는 **실제로 놓이는 자세**(낙하 시뮬레이션 확률 π)에서 **RB5가 갈 수 있는 방향**(책상 기준 위·45°·옆)으로 잡으며, **순차·교대·동시** 세 방법을 칸마다 **seed 10개**, **정확히 같은 예산 B**로 비교한다. 최종 설계는 **검증 세트**로 고르고 시험 세트는 한 번만 쓴다.

## 폴더 구조

```
ycb_coopt/                ← 모든 명령은 이 폴더에서 실행
  coopt/                  v1 모듈 (v1·v2 공용): sim, geometry, pads, gripper, objects,
                          evaluate(depth_offsets), config, runutil  — v1/coopt에 두어도 됨
  v1/                     v1 데이터·스크립트 (v1 스크립트는 이 폴더 안에서 실행)
    objects_cache/        v1 prepare_objects.py 결과 — v2는 objects.pkl만 읽음
    objects.csv           물체 이름 78개
    sym_gripper.xml       그리퍼 템플릿 (sym / nonsym)
    nonsym_gripper.xml
    runs/                 v1 결과 — pilot.py, robustness.py --mode v1, export_pads.py --v1에서만 읽음
    run_opt.py 등          v1 스크립트 (v2는 쓰지 않음)
  v2/
    requirements.txt      mujoco==3.3.7 등 버전 고정
    README.md             이 파일
    config_v2.yaml        모든 설정 (경로, 시뮬레이션, 점수, 섭동, 후보, 범주, 변수 범위, 예산, 방법, CMA-ES, 분석)
    check_setup.py        [먼저]      폴더·패키지·MuJoCo 버전 확인, 그리퍼 하나 만들어 보기
    prepare_v2.py         [Stage 0]   자연 놓임 자세, 학습·검증·시험 후보, 물체 범주
    pilot.py              [Stage P]   결정성, 평가 비용, R·k·extra_grasps 정하기, 가능한 예산 B
    run_opt_v2.py         [Stage 1]   run 하나 (배치, 방법, seed) = 평가 B번 → best.json, best_gripper.xml
    select_final.py       [Stage 2-1] 학습 상위 10개 → 검증 → final.json → 시험 1회
    compare_v2.py         [Stage 2-2] 효과·효율·배치·민감도·범주·교대 기구학 이동
    run_swap_v2.py        [Stage 2-3] 결합 분석 (기구학 3 × 패드 5, 상호작용 I, I2)
    robustness.py         [Stage 2-4] 큰 섭동 / 다른 MuJoCo 버전 / v1 설계로 순위 유지 확인
    view_run.py           [보기]      run 하나의 설계로 물체마다 파지 시뮬레이션 (viewer / mp4 녹화 / 표)
    export_pads.py        [Stage R]   최종 설계의 패드 STL 4개 + 치수 JSON + 그리퍼 미리보기 STL (실물 제작)
    coopt_v2/             v2 모듈 (import하면 coopt를 ycb_coopt/coopt → v1/coopt 순서로 찾아 sys.path에 넣음)
      config2.py          설정 읽기, 설계 변수(nonsym 손가락별 패드 16), 방법별 예산 나누기
      natural.py          낙하 시뮬레이션 → 자연 놓임 자세와 π
      cands2.py           책상 기준 위·45°·옆 접근 후보(학습·검증·시험), 범주 규칙
      pads2.py            손가락별 패드 → MuJoCo mesh
      eval2.py            평가: 공통 난수 섭동 시행, 조기 종료, 자세별 상위 k 평균, π 가중, 시행 기록 다시 계산
      runutil2.py         결과 폴더, 작업자 풀, CSV/JSON, 범주 균형 J
      viewing.py          카메라·녹화·글자 (view_run.py)
    cache/                prepare_v2.py 결과 (실행하면 생김)
    runs/                 모든 실행 결과 (실행하면 생김)
```

- coopt를 `ycb_coopt/coopt`(공용)에 두면 v1 스크립트는 맨 위 폴더를 sys.path에 넣어야 한다: v1 스크립트마다 `sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))`를 `sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))`로 바꾼다.
- coopt가 다른 곳에 있으면 환경 변수 `YCB_COOPT_DIR`에 coopt의 상위 폴더를 넣는다. v1 데이터가 다른 곳이면 `config_v2.yaml` 맨 위 경로(`v1_cache_dir`, `objects_csv`, `templates`)를 바꾼다.
- coopt 모듈을 고치면 v2 결과도 바뀐다. v2 본 실행 중에는 v1 코드를 고정해 둔다.
- 모든 스크립트는 맨 앞 docstring에 실행 예와 옵션, 하는 일, 결과 파일을 적어 두었다. `python v2/<스크립트> -h`로도 볼 수 있다.

## 설치와 확인

```
pip install -r v2/requirements.txt
python v2/check_setup.py
```

`check_setup.py`가 "준비 완료"를 출력하면 Stage 0부터 진행한다. 입력은 v1 `objects_cache/objects.pkl`(물체 충돌 형상·질량)과 `objects.csv`(물체 이름 78개)뿐이고 YCB 원본 파일은 필요 없다. 화면 없는 Linux 서버에서 녹화할 때는 `MUJOCO_GL=egl`, macOS에서 viewer는 `mjpython`으로 실행한다.

## 진행 순서

모든 명령은 `ycb_coopt` 폴더(v1/, v2/가 들어 있는 폴더)에서 실행한다. `--workers`는 기본 CPU 수 − 1.

### Stage 0 — 데이터 준비 (몇 분)

```
python v2/prepare_v2.py --write-categories
```

- 물체마다 200번 낙하 → 자연 놓임 자세(누적 π 80 % 또는 최대 3개)와 π
- 자세마다 위 2 + 45° 비스듬히 8 + 옆 8 = 18방향(긴 물체는 위치 3곳) 학습 후보, 섭동·무작위 검증/시험 후보
- 형상 규칙으로 범주 → `v2/cache/categories.csv`, `--write-categories`면 `v1/objects.csv`의 category 열에도
- 범주 규칙(`config_v2.yaml`의 `categories`)과 변수 범위(`design_space`, `pad`)는 **결과를 보기 전에** 확정한다

### Stage P — 파일럿 (반나절~하루)

```
python v2/pilot.py --layouts sym nonsym --cores 12 --days 14
```

`v2/runs/pilot/pilot_report.md`를 보고 정한다.

1. 결정성: 같은 설계를 두 번 평가해 J가 같아야 한다 (공통 난수).
2. 학습 시행 수 `trials.R.train`: 지금 k에서 R = 10 대비 Spearman ρ ≥ 0.95인 가장 작은 R.
3. 자세마다 시뮬레이션할 파지 수 `score.extra_grasps`: 표에서 ρ ≥ 0.95인 가장 작은 값. 학습 평가는 예측 순위 상위 k + extra_grasps개만 시뮬레이션하는데, 후보가 18방향으로 많아서 예측과 동역학이 어긋나는 파지가 상위에 올 수 있다. 늘릴수록 J가 오르는지와 비용을 함께 본다.
4. 예산 `budget`: 표에 나온 "B ≤ …" 안에서.

정한 값을 `config_v2.yaml`에 적고 **커밋한 뒤** 본 실행을 시작한다. 모든 run의 `run_meta.json`에 설정 해시가 남으니, 중간에 설정을 바꾸면 run끼리 비교할 수 없다.

### Stage 1 — 최적화 60 run

```
# 칸마다 seed 0-4를 먼저 (중간 결과용), 그다음 5-9
python v2/run_opt_v2.py --layout sym    --method seq --seeds 0-4
python v2/run_opt_v2.py --layout sym    --method alt --seeds 0-4
python v2/run_opt_v2.py --layout sym    --method sim --seeds 0-4
python v2/run_opt_v2.py --layout nonsym --method seq --seeds 0-4
...                                                    (alt, sim)
python v2/run_opt_v2.py --layout sym    --method seq --seeds 5-9
...
```

Windows PowerShell에서 한 번에:

```
foreach ($s in "0-4","5-9") { foreach ($L in "sym","nonsym") { foreach ($M in "seq","alt","sim") {
  python v2/run_opt_v2.py --layout $L --method $M --seeds $s } } }
```

끊겼으면 같은 명령에 `--resume`을 붙인다. `evals.csv`에 있는 평가는 다시 하지 않는다 (CMA-ES를 같은 seed로 다시 돌려 같은 설계를 만들고, 기록과 다르면 멈춘다).

방법별 단계 (B = 800):

| 방법 | 단계 | 시작점 |
| --- | --- | --- |
| 순차 `seq` | K 270 (패드 없음) → P 530 (대조군 7개 먼저: 패드 없음, 평평 2·4·6·8·10 mm, 시작 패드) | design0009 |
| 교대 `alt` | K1 135 → P1 265 → K2 135 → P2 265 (모든 단계 패드 붙음) | design0009 + 평평 5 mm |
| 동시 `sim` | K + P 800 | design0009 + 평평 5 mm |

### Stage 2 — 선택·시험·분석

```
python v2/select_final.py --layout sym          # 검증으로 최종 설계 → 시험
python v2/select_final.py --layout nonsym
python v2/compare_v2.py                         # → v2/runs/compare/report.md
python v2/run_swap_v2.py --layout sym
python v2/run_swap_v2.py --layout nonsym
python v2/robustness.py --layout sym --mode big
python v2/robustness.py --layout sym --mode v1
```

seed 0-4만 끝났을 때도 같은 명령에 `--seeds 0-4`로 중간 결과를 볼 수 있다.

### 보기 — run 하나의 설계로 물체마다 파지 시뮬레이션

```
python v2/view_run.py --run v2/runs/sym/sim/seed00                        # viewer로 78종을 차례대로
python v2/view_run.py --layout sym --method sim --seed 0 --objects mug apple
python v2/view_run.py --run v2/runs/sym/sim/seed00 --record v2/videos/sym_sim_s00
python v2/view_run.py --run v2/runs/sym/sim/seed00 --no-viewer            # 점수 표만
```

- 설계: `final.json`(검증으로 고른 최종 설계)이 있으면 그것, 없으면 `best.json`(학습 J 최고). `--design best`로 바꿀 수 있다.
- 물체마다 시험 세트 평가 절차로 자세별 파지를 채점한 뒤, 자세마다 r_g가 가장 높은 파지를 재생한다.
- 재생할 시행 `--trial`: `best`(그 파지에서 처음 성공한 섭동 시행, 기본), `nominal`(섭동 없이 계획한 그대로), 번호.
- 화면: 책상 위 자연 놓임 자세 → 닫기 0.8 s → 책상 치움(= 들기) → 1 s 유지. 카메라는 손가락 굽힘 평면 정면, 중력 반대가 화면 위.
- `--record` 결과: 물체별 mp4, `contact_sheet.png`(물체마다 마지막 장면 한 장), `summary.csv`.
- run이 끝나기 전에도 `best.json`이 생긴 뒤면 볼 수 있다. 실행 중인 run은 `--set train`으로 빠르게 볼 수 있다.

### Stage R — 실물 검증

설계 문서의 '실물 검증 (Stage R)' 절차를 따른다. 지금 있는 v1 sym 설계로 바로 시작할 수 있다.

```
python v2/export_pads.py --v1 v1/runs/exp3/sym/seed04/best.json --layout sym  # v1 동시 seed 4
python v2/export_pads.py --run v2/runs/sym/sim/seed00                         # v2 최종 설계
```

- `pad_<손가락>_<링크>.stl`: 단위 mm, 그 링크의 body 좌표 (원점 = 그 링크의 관절, 링크 축 −x, 안쪽 upper −y / lower +y, 폭 z). 관절 2 규칙을 적용한 볼록 타일을 한 파일에 담았으니 슬라이서나 CAD에서 합친다.
- `dimensions.json`: L_p, L_d, G(피벗 간격), θ_open, 링크 반지름 — 링크와 palm을 새로 만들 때 쓴다.
- 파지 자세는 v2 `view_run.py`(또는 v1 폴더의 `view_seeds.py`) 영상으로 미리 확인한다.

## 평가 함수 (v2/coopt_v2/eval2.py)

```
파지 g의 점수  r_g = (1/R) Σ_i q_i          q = 1 (env 유지), w_tip (tip 유지), 0 (실패)
자세 p의 점수  s_op = r_g 상위 k개 평균 (모자라면 0)
물체 점수      s_o = Σ_p π_p · s_op
목적함수       J = mean_o(s_o) + 0.01 · mean_o(f_o)      (f_o = 예측 점수 평균, 동점 정렬용)
```

- 시행 i의 섭동: 그리퍼-물체 상대 위치 ±2 mm, 회전 ±3°(각 3축), 물체 마찰 0.8–1.2, 질량 0.2–0.4 kg. 값은 (세트 seed, 물체, 자세, 후보 이름, 깊이 단계, i)로 정해지므로 모든 설계·방법이 같은 섭동을 받는다(공통 난수).
- 마찰: 그리퍼 geom 마찰이 0.5이고 MuJoCo는 두 geom 중 큰 값을 쓰므로, 물체 마찰을 바꾸면 접촉 마찰이 그대로 바뀐다. 질량을 바꾼 뒤에는 `mj_setConst`로 질량에 따른 상수를 다시 계산한다.
- 섭동 뒤 깊이를 다시 찾아 손가락이 처음부터 물체를 뚫지 않게 한다. 섭동 때문에 열린 손이 책상을 뚫으면 그 시행은 실패(`table_hit`).
- 학습: 자세마다 예측 순위 상위 k + extra_grasps개 파지, 처음 2회가 모두 실패면 그 파지는 중단, r_g = 1인 파지가 k개면 그 자세는 그만.
- 검증·시험: 자세마다 상위 5개 파지를 모두 시뮬레이션하고 시행 결과(E/T/F)를 저장 → k = 1, 2, 3과 w_tip = 0, 0.2, 0.5의 J를 추가 시뮬레이션 없이 다시 계산.

## 결과 폴더

```
v2/runs/<layout>/<method>/seedNN/
  run_meta.json  phases.json  log.txt
  evals.csv            평가마다: 단계, 라운드, 재시작, 세대, 설계 값, 정규화 벡터, J, C_any, C_half, C_full, n_sim, cpu_s
  per_object.csv       평가 × 물체: s_o, 자세별 s, 최고 파지와 시행 결과, 주된 실패 원인
  best.json  best_gripper.xml                  학습 J 최고
  select_val.csv  final.json  final_gripper.xml   검증으로 고른 최종 설계
  test_eval.json  test_per_object.csv  test_trials.jsonl   시험 결과와 시행 기록
v2/runs/pilot/  v2/runs/compare/  v2/runs/swap/<layout>/  v2/runs/robustness/
```

## 설계 문서와 맞춰 둔 구현 결정

- **거리**: "정규화 공간 거리 0.05"는 RMS 거리(‖Δx‖ / √변수 수)로 계산한다. 변수 수가 다른 sym(12)·nonsym(20)에서 같은 뜻이 되게 하려는 것이다.
- **시험 J**: 자세마다 5개 파지 중 상위 k개 평균이다. 학습(상위 k + extra_grasps개 중 k개)보다 너그러울 수 있지만, 모든 방법에 같다.
- **시작점 평가**: 교대·동시의 시작점(design0009 + 평평 5 mm)은 따로 평가하지 않는다. 첫 세대가 그 주변을 평가한다(v1과 같음). 순차의 '시작 패드'는 대조군으로 평가한다.
- **순차 P 단계**: CMA-ES는 시작 패드(평평 5 mm)에서 시작하고, 재시작은 대조군을 포함한 그 단계의 최고 설계에서 한다.
- **nonsym 대조군**: 평평 패드는 두 손가락에 같은 두께다.
- **π**: 무작위 자세 낙하에서 나온 확률이다. 그래서 캔처럼 세워 두는 일이 많은 물체도 눕는 쪽 π가 크게 나온다. 사람이 놓는 습관을 반영하려면 `natural.pkl`의 π를 손으로 바꿔도 된다(바꾼 사실은 기록).
- **접근 범위** (`candidates.approach`): 기본 `all` = 책상 기준 위 + 45° 비스듬히 + 옆(자세당 18방향)이고, palm이 책상 아래를 향하거나 열린 손이 책상을 뚫는 후보는 책상 검사로 뺀다. `top_side`는 위·옆만(10방향), `obb`는 v1식 물체 OBB 6방향이다. `obb`는 방향이 물체에 붙어 있어서, 구르는 물체(원통·구)는 놓인 각도에 따라 책상 기준으로 비스듬한 방향만 남는다.
- **범주 규칙 임계값**: 문서 초안에서 조정했다. 구는 채움 비율 ≤ 0.62(구 = π/6 ≈ 0.52), 원통은 채움 0.6–0.82(원통 = π/4 ≈ 0.79, 컵은 0.6대), 평판은 c < 0.2·b도 포함한다. 결과: 상자 10, 원통 18, 평판 3, 불규칙 24, 긴 도구 8, 작은 물체 3, 구 12.

## 계산량

여기(2코어)에서 sym 설계 하나를 78종으로 평가하면 학습 설정으로 약 100–190 CPU초가 걸렸다. v1(같은 환경 약 47초)의 2~4배다. 정확한 값과 가능한 예산은 `pilot.py`가 실제 PC에서 잰다. 평가 1회는 물체 78종을 작업자에게 나눠 병렬로 처리하므로 `--workers`를 코어 수에 맞춘다.
