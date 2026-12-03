# 실행 가이드: 실험 1·2·3 × sym·nonsym (YCB 78종)

|  | sym (나란한, `sym_gripper.xml`) | nonsym (엇갈린, `nonsym_gripper.xml`) |
|---|---|---|
| 실험 1: 기구학 4변수 (패드 없음) | `--exp 1 --layout sym` | `--exp 1 --layout nonsym` |
| 실험 2: 패드 8변수 (실험 1 최고 기구학 고정) = 순차 | `--exp 2 --layout sym` | `--exp 2 --layout nonsym` |
| 실험 3: 기구학 + 패드 12변수 = 동시 | `--exp 3 --layout sym` | `--exp 3 --layout nonsym` |

- 같은 배치 안에서 **순차(1→2) vs 동시(3)**를 비교합니다. 예산은 270 + 530 = 800 = 800으로 같습니다.
- 같은 방법 안에서 **sym vs nonsym**을 비교합니다.
- 각 칸을 5 seed씩 돌립니다. seed끼리는 서로 독립이고, 모두 design0009 기구학(+ 평평한 5 mm 패드)에서 시작합니다.

## 0. 설치
```
pip install mujoco numpy scipy cma pyyaml matplotlib
```

## 1. 설정 (`config_exp1.yaml`)
- `ycb_dir`: ycb 폴더 경로. 작은따옴표 안에 `\`를 쓰거나, 큰따옴표 안에 `/`를 씁니다.
- 예전 config_exp1.yaml(pad·실험별 cmaes 없음)도 그대로 동작합니다. 없는 값은 코드 기본값으로 채웁니다.

## 2. 실행 순서
```
python prepare_objects.py                         # 물체 준비 → objects.csv 확인 (include 열)
python evaluate_design.py --layout sym    --x0    # 기준선 + 시간 측정
python evaluate_design.py --layout nonsym --x0
python evaluate_design.py --layout sym    --x0 --flat 6   # design0009 + 평평한 패드 6 mm

python run_opt.py --exp 1 --layout sym    --seeds 0 1 2 3 4
python run_opt.py --exp 1 --layout nonsym --seeds 0 1 2 3 4
python run_opt.py --exp 2 --layout sym    --seeds 0 1 2 3 4   # 실험 1의 같은 seed 결과를 씀
python run_opt.py --exp 2 --layout nonsym --seeds 0 1 2 3 4
python run_opt.py --exp 3 --layout sym    --seeds 0 1 2 3 4   # 실험 1·2와 독립 (언제 돌려도 됨)
python run_opt.py --exp 3 --layout nonsym --seeds 0 1 2 3 4

python compare.py                                 # 2×2 비교
python run_swap.py --layout sym    --seeds 0 1 2 3 4   # 기구학 × 패드 바꿔 끼우기
python run_swap.py --layout nonsym --seeds 0 1 2 3 4
```
- 끊기면 같은 명령에 `--resume`을 붙입니다.
- 실험 3은 실험 1·2와 독립이라서, 코어가 많으면 `--workers`를 나눠 동시에 돌려도 됩니다.
- `run_exp1.py`는 `run_opt.py --exp 1`과 같습니다(예전 명령 호환). `compare_exp1.py`는 실험 1만으로 본 배치 비교입니다(선택).
- 빠른 확인: `--seeds 0 --budget 20 --objects apple banana --tag _quick` (실험 1·2·3, compare, swap 모두 같은 `--tag`).

## 3. 패드
- 위치: 두 손가락의 proximal·distal 링크 안쪽(물체 쪽)입니다. 두 손가락은 같은 패드를 거울 대칭으로 씁니다.
- 패드 하나의 변수(단순 생성기, `pad.generator: simple`)

| 변수 | 의미 | 범위 |
|---|---|---|
| h0, h1, h2 | palm 쪽 끝 / 가운데 / 손끝 쪽 끝 높이 (capsule 표면 위, 2차 곡선) | 0–10 mm |
| groove | 폭 방향 모양: +면 가장자리가 높음(오목, 감싸기), −면 가운데가 높음(볼록) | −4–4 mm |

- 1 mm(`min_h_mm`)보다 낮은 곳에는 패드가 없습니다. 그래서 높이를 모두 낮추면 "패드 없음"도 표현됩니다.
- **관절 2 규칙**: 패드 재료는 관절 2에서 거리 s, 링크 축에서 높이 t인 곳에서 s ≥ t·tan(φ/2) + c/cos(φ/2)를 만족해야 합니다(φ = 관절 2 최대 굽힘 86°, c = 1 mm). 이 범위를 넘는 부분은 깎습니다.
  → 손가락을 끝까지 굽혀도 같은 손가락의 proximal·distal 패드는 2 mm, 패드와 옆 링크는 1.15 mm 떨어집니다(모든 설계에서 확인). `pad_joint_rule.png` 참고.
  → MuJoCo는 같은 손가락 link1–link2(부모-자식) 접촉을 무시하므로, 이 규칙으로 막지 않으면 시뮬레이션에 안 보이는 관통이 생깁니다.
- proximal 패드는 관절 1에서 13 mm(r + 3 mm)부터 시작합니다. distal 패드는 링크 끝 2 mm 전까지입니다. 링크가 너무 짧으면 그 패드는 자동으로 생략됩니다.
- 충돌 형상: 패드마다 볼록 타일 18개(길이 6 × 폭 3)입니다.
  - sym에서는 위·아래 손가락 패드가 실제로 부딪치도록 시뮬레이션합니다.
  - nonsym에서는 패드가 자기 손가락 높이 범위(±10 mm) 안에 있어서 반대쪽 패드와 만나지 않습니다.
- 재질은 링크와 같습니다(형상 효과만 봄).

**Shap-E로 바꾸기**: `shape_e_pad.py`의 `heightmap()`을 구현하고, config에서 `pad.generator: shape_e`로 바꿉니다.
- 패드 변수는 `pad.shape_e_vars`(기본 a1, a2, a3, T)로 바뀝니다.
- 관절 규칙, 최소 두께, 타일 나누기는 생성기와 상관없이 똑같이 적용됩니다.
- 생성기를 바꾸면 결과는 다른 `--tag`로 저장하세요(단순 패드 결과와 섞이지 않게).

## 4. 실험 2의 대조군
CMA 전에 7개를 평가하고, 이것도 실험 2 예산(530)에 포함합니다.
- 실험 1 최고 기구학 + 패드 없음
- 평평한 패드 2/4/6/8/10 mm
- 시작 패드(평평 5 mm)

결과는 `controls.json`에 저장되고, `evals.csv`에는 gen = −1로 적힙니다. 실험 2의 `best.json`은 대조군까지 포함한 최고 설계이고, 이것이 **순차 방법의 최종 설계**입니다.

## 5. 결과 파일
`runs/exp<1|2|3>/<sym|nonsym>/seedNN/`
- `evals.csv`: 모든 설계 평가 (변수, J, C_env, C_any, 시뮬레이션 수, 시간). `per_object.csv`: 설계 × 물체.
- `best.json`, `best_gripper.xml`(패드 포함, MuJoCo viewer로 열기), `test_eval.json`, `test_per_object.csv`, `cma_state.pkl`, `run_meta.json`.

`runs/compare/`(compare.py)
- `summary.csv`: 배치·방법·seed별 최종 학습 J, 시험 J, C_env, C_any, E_target(목표 J에 도달한 평가 수), AUC.
- `stats.json`
  - 배치마다 순차 vs 동시:
    - 효과: 시험 J 중앙값 차이 ≥ 물체 1개이고 p < 0.05
    - 효율: E_target 중앙값이 20 % 이상 적음
  - 방법마다 sym vs nonsym.
- `curves_<layout>.png`: 학습 곡선. 순차는 실험 1 평가 뒤에 실험 2 평가를 이어 붙임(점선 = 1→2 경계).
- `final.png`, `per_object.csv`.

`runs/swap/<layout>/`(run_swap.py)
- 기구학 {K1 = 실험 1 최고, K3 = 실험 3 최고} × 패드 {없음, 평평(대조군 최고), P2, P3}의 시험 J를 계산합니다.
- 상호작용 I = [J(K3,P3) − J(K3,없음)] − [J(K1,P3) − J(K1,없음)]. I > 0이면 K3가 패드를 전제로 한 기구학, 즉 결합이 있다는 뜻입니다.

## 6. 물체 하나 평가 (모든 실험 공통)
1. 후보 자세: 근사 최소 부피 OBB 축으로 접근 6 × 관절축 2. 깊이는 가장 깊은 곳부터 손끝까지 15 mm 간격.
2. 책상 검사: 물체가 놓일 수 있는 면마다, 열린 그리퍼(패드 포함)가 책상을 뚫지 않는지 봅니다.
3. 접촉 예측(기구학 닫힘, 패드 포함): 예상 접촉 링크, 접촉점, epsilon을 구합니다.
4. 시뮬레이션(예측 순위 상위 최대 4개):
   - 책상 위에서 중력을 받으며 닫음 → 책상 치움(들기) → 1 s 유지.
   - 들 수 있는 방향은 중력이 손가락 평면 안에 있는 것부터 최대 2개 시도.
   - env로 성공하면 그 물체는 끝.
5. 점수: J = mean(s_o) + 0.01·mean(f_o). s_o는 env 1, tip 0.2, 실패 0.

## 7. 시간 (가짜 물체 9종 기준, 참고)
- (설계, 물체) 하나: 패드 없음 약 0.25 s, 패드 있음 약 0.55 s (1코어).
- 78종 · 12 workers 기준:
  - 실험 1 seed 하나 ≈ 10분
  - 실험 2 seed 하나 ≈ 35분
  - 실험 3 seed 하나 ≈ 55분
  - 전체(2 배치 × 5 seed × 3 실험) ≈ 15시간
- 실제 YCB 메쉬는 몇 배 더 걸릴 수 있습니다. `evaluate_design.py`의 CPU 시간으로 먼저 확인하세요.

## 8. 확인한 것 / 주의
- sandbox에서 가짜 YCB(형식 4가지)로 다음을 모두 돌려 봤습니다: 실험 1·2·3(sym·nonsym, seed 2개) → 이어 하기 → 시험 평가 → compare → swap. **실제 YCB 파일은 보지 못했습니다.**
- 같은 설계는 다시 평가해도 같은 결과입니다(실험 2의 "패드 없음" 대조군 = 실험 1 최고 J).
- 접촉 예측은 낙관적입니다. 그래서 점수는 시뮬레이션으로만 매기고, 예측은 순서와 동점 정렬에만 씁니다.
- 시험 세트는 후보가 약 5배라서 J_test가 J_train과 다를 수 있습니다. 방법·배치끼리 비교할 때만 씁니다.
- 관절 1 쪽: XML의 palm 상자는 피벗 바로 앞까지 있어서, 패드 없는 링크도 크게 굽히면 palm 상자와 겹칩니다(palm–link1 접촉 꺼짐). 실물 palm 형상에서 따로 확인하세요.
