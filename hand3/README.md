# hand3 — 3손가락 차동 텐던 그리퍼, YCB apple 파지 최적화

초기 설계 `gripper_v2_init.xml`(한 쌍 = 차동 풀리 하나로 당김, 엄지 = 캐리지 하나로 당김)을 템플릿으로,
손가락 배치·자세·관절축·링크 길이·두께 13개 변수를 CMA-ES로 최적화한다. 물체 형상과 자연 놓임 자세는
v1/v2 캐시(`v1/objects_cache/objects.pkl`, `v2/cache/natural.pkl`)를 **읽기만** 한다. 평가 절차(책상 위에서 닫기 →
책상 치우기 → 유지, 공통 난수 섭동 R회)는 v2와 같고, 들어 올린 뒤 **6방향 외란 시험**을 더했다.

## 폴더

```
ycb_coopt/
  hand3/
    README.md              이 파일
    config_hand3.yaml      모든 설정 (경로, 시뮬레이션, 외란, 후보, 섭동, 점수, 변수 범위, 예산)
    gripper_v2_init.xml    초기 설계 = 템플릿 (x0와 고정 부분을 여기서 읽음)
    check_hand3.py         [먼저] 템플릿 재현 검사, 초기 설계 1회 평가, 실행 시간 추정
    run_opt_hand3.py       [최적화] seed 하나 = run 하나 → runs/apple/seedXX/
    view_hand3.py          [보기] viewer / mp4 녹화 / 초기 vs 최고 비교 그림 (YCB는 --object)
    config_ycb.yaml        YCB 여러 물체 설정 (아래 'YCB 여러 물체')
    check_ycb.py           [YCB 먼저] 준비 확인, 78종 오류 검사, 실행 시간 추정
    run_opt_ycb.py         [YCB 최적화] seed 하나 = run 하나 → runs_ycb/seedXX/
    select_final_ycb.py    [YCB 선택] seed 모음 → 검증으로 최종 설계 → 시험 1회 → runs_ycb/final/
    h3/
      design.py            설계 변수 <-> XML (템플릿 읽기, 기하 제약)
      apple.py             물체 형상·질량 특성·자연 놓임 자세
      sim3.py              깊이 탐색, 닫기·들기, 외란 시험
      eval3.py             후보, 섭동 시행, 점수 J, 병렬 작업자 (사과)
      ycb3.py              YCB: 물체 목록·범주, 후보(학습·검증·시험), 순위 → 섭동 시행, 요약
      viewing.py           카메라·녹화
```

모든 명령은 `ycb_coopt` 폴더에서 실행한다. 패키지는 `v2/requirements.txt`와 같다 (mujoco 3.3.7, cma, pyyaml, matplotlib, imageio).

## 설계 변수 13개

| 변수 | 초기값 | 범위 | 뜻 |
| --- | --- | --- | --- |
| `pair_spacing_mm` | 60.0 | 30–90 | 검지–중지 간격 (두 mount 중심, y) |
| `thumb_gap_mm` | 72.0 | 40–110 | 엄지–한 쌍 거리 (mount 중심, x). 가운데 x = 4 mm는 고정 |
| `pair_open_deg` | 26.65 | 0–50 | 한 쌍 θ_open |
| `thumb_open_deg` | 20.0 | 0–50 | 엄지 θ_open |
| `pair_toein_deg` | 24.85 | 0–50 | 관절축: 한 쌍의 굽힘 방향이 +x(엄지 쪽)에서 중앙선 쪽으로 돌아간 각 |
| `pair_splay_deg` | 14.58 | −20–35 | 관절축: 한 쌍 관절축의 기울기 (굽힘 평면이 바깥으로 기운 각) |
| `thumb_yaw_deg` | 0.0 | −20–20 | 관절축: 엄지 대향 방향 (0 = 한 쌍 가운데를 향함) |
| `pair_L1_mm`, `pair_L2_mm` | 100, 50 | 50–130, 35–90 | 한 쌍 proximal·distal 길이 |
| `thumb_L1_mm`, `thumb_L2_mm` | 100, 50 | 50–130, 35–90 | 엄지 proximal·distal 길이 |
| `pair_d_mm`, `thumb_d_mm` | 36, 42 | 20–44, 20–48 | 링크 지름 |

초기값은 `config`에 적지 않고 **템플릿에서 읽는다** (`check_hand3.py`가 출력). 템플릿 XML을 바꾸면 x0도 따라 바뀐다.

손가락 mount 자세는 각 3개로 만든다 (z = 손가락, y = 관절축, x = 굽힘 방향, 템플릿과 같은 축):

```
h = 굽힘 방향의 수평 방위 (phi),  y = cos(beta)·(z_hat × h) + sin(beta)·z_hat   (beta = 관절축 기울기)
v_up = 굽힘 평면 안에서 가장 위를 향한 방향,  z = cos(θ_open)·v_up − sin(θ_open)·h
한 쌍 L: phi = −toe_in, beta = −splay  /  R = L의 거울상  /  엄지: phi = 180° + yaw, beta = 0
```

템플릿의 손가락 축(xyaxes)을 이 식으로 분해한 값이 위 표의 초기값이다. 이 값으로 다시 만든 XML은 템플릿과
같은 모델이다 (위치 차이 < 1e-12 m, 물체 없이 닫았을 때 관절 각까지 같음 — `check_hand3.py` [1]).

### 변수가 아닌 것 (템플릿 값 그대로)

관절 강성·감쇠·범위, 구동기(ctrl 0–32 mm, 힘 한계 75 N), 구동 방식(두 입력을 동시에 같은 램프로 끝까지),
텐던 강성, 풀리·캐리지 높이, mount 높이 45 mm, 패드 없음.

### 변수에 딸려 같이 바뀌는 것

- 텐던 가이드: 링크 표면에서 3 mm 밖(템플릿 규칙), 관절에서 떨어진 거리도 템플릿과 같음 → **링크가 두꺼우면 모멘트 팔도 커짐**
- 링크 질량 ∝ 부피 (지름² × 길이), 포트 = 가이드 바로 아래, 차동 풀리 반지름 = L 가이드의 y, 캐리지 = 엄지 가이드 아래
- 텐던 자연 길이 = 열린 자세 길이 (템플릿과 같은 방식), palm 반지름은 mount가 넘칠 때만 커짐 (최소 75 mm)
- 기하 제약 (위반 시 J = −0.5 − 위반 크기): mount 받침끼리 겹침, 풀리 반지름 < 4 mm, 링크가 가이드보다 짧음, 열린 자세에서 손가락끼리 겹침

## 평가

1. **물체 자세**: `natural.pkl`의 자연 놓임 자세 (apple은 2개, π = 0.57 / 0.43)
2. **후보** (자세마다 11개, 방향은 책상 기준): 위에서 손목 0/120/240° 3개 + 45° 비스듬히 4방위 × (엄지 위/아래) 8개.
   옆(side)은 기본에서 뺐다 — palm 반지름 75 mm가 사과 중심 높이 약 36 mm보다 커서 열린 손이 항상 책상을 뚫는다.
3. **깊이 탐색**: 파지 기준점(물체 경계 상자 가운데)을 손 중심선에 두고 palm 쪽으로 넣다가, 열린 손이 물체나 책상을
   처음 뚫기 직전 (−2 mm)
4. **닫기** 0.8 s (물체는 책상 위, 중력 = 책상 아래) → **들기**: 책상을 치우고 1 s 유지. 10 mm 넘게 움직이거나 15° 넘게 돌면 실패
5. **외란** (성공한 시행만): 손 좌표 ±x ±y ±z 방향마다 같은 상태에서 다시 시작해 힘을 0 → 30 N (0.3 s) 올림.
   5 mm 밀리거나 10° 돈 순간의 힘 / 30 N = 그 방향 견딤 비율, 6방향 평균 = robust
6. **섭동 시행** R회 (학습 3, 시험 10): v2와 같은 섭동 (위치 ±2 mm, 회전 ±3°, 마찰 0.8–1.2, 질량 0.2–0.4 kg),
   공통 난수 → 같은 설계는 항상 같은 J. 처음 2회가 모두 실패면 나머지 생략

점수:

```
성공 시행 q = (1 − w_robust) + w_robust · robust          (w_robust = 0.3)
실패 시행 q = w_shape · 부분 점수                         (w_shape = 0.1; 부분 점수 = 손가락-물체 거리, 두 손가락 이상 닿았으면 버틴 시간)
s_g  = 시행 q 평균
자세 점수 = (상위 k개 s_g 평균 + w_cov · 모든 후보 평균) / (1 + w_cov)   (k = 2, w_cov = 0.25)
J = Σ_p π_p · 자세 점수 − w_size · (손가락 길이 합 / 초기 설계 − 1)       (w_size = 0, 끔)
```

- 부분 점수는 **초기 설계가 모든 후보에서 실패**하기 때문에 넣었다 (손가락 150 mm가 사과 75 mm보다 길어서, 위에서 잡으면
  엄지 끝이 먼저 책상에 닿아 막히고, 비스듬히 잡으면 손가락이 사과에 닿기 전에 책상에 닿는다 → 초기 J = 0.036).
  성공이 하나도 없으면 J가 평평해 CMA-ES가 방향을 못 잡는다. 성공 시행은 항상 0.7 이상이라 부분 점수(최대 0.1)보다 크다.
- 물체 질량은 v2와 같은 0.2–0.4 kg (실제 사과 무게 정도). YCB apple 실물(플라스틱)은 0.068 kg — `trials.mass_kg`에서 바꿀 수 있다.
- 물체 관성은 볼록 조각을 균일 밀도로 보고 다시 계산했다 (`objects.pkl`의 apple 관성은 원본 XML 자리표시 값이라 실제보다 수십 배 큼).
- 이 템플릿은 손가락 마찰이 1이라, 물체 geom에 priority를 줘서 시행마다 바꾼 물체 마찰이 실제로 쓰이게 했다
  (MuJoCo 기본은 두 geom 중 큰 마찰). 책상은 priority가 더 높아 책상-물체는 0.5.

## 실행

```
python hand3/check_hand3.py                          # 준비 확인 (1분 안)
python hand3/run_opt_hand3.py --seed 0               # 최적화 (예산 600, CPU 수 − 1 작업자)
python hand3/run_opt_hand3.py --seed 0 --resume      # 끊겼으면 이어서
python hand3/run_opt_hand3.py --seed 1 --budget 1200 --workers 11

python hand3/view_hand3.py --run hand3/runs/apple/seed00                         # 최고 설계, 자세마다 최고 후보를 viewer로
python hand3/view_hand3.py --run hand3/runs/apple/seed00 --record hand3/videos/s00  # mp4 + sheet.png
python hand3/view_hand3.py --run hand3/runs/apple/seed00 --compare --record hand3/videos/s00   # 초기 vs 최고 compare.png
```

viewer는 마우스로 화면을 조정할 수 있다 (후보마다 손을 돌려 책상이 바닥, 중력이 아래로 보이게 놓음):
왼쪽 드래그 회전, 오른쪽 드래그 이동, 휠 확대, 더블클릭 그 점 중심 / Space 일시정지, → 다음 후보, ← 이전 후보,
Enter 다시 재생 / `--speed 0.3`처럼 느리게 (기본 0.5). 후보 하나가 끝나면 들기 끝 장면에서 멈춰 기다린다.

화면 없는 Linux에서 녹화할 때는 `MUJOCO_GL=egl`, macOS viewer는 `mjpython`.

## 결과 (`hand3/runs/apple/seedXX/`)

| 파일 | 내용 |
| --- | --- |
| `evals.csv` | 평가마다 J, 자세별 상위 k·평균 점수, 시뮬레이션 수, 설계 변수 13개 |
| `init.json` / `best.json` | 초기 / 최고 설계의 변수, 점수, 후보별 결과 (깊이, 막은 것, 성공 시행 수) |
| `best_hand.xml` | 최고 설계 손 XML — 템플릿과 같은 형식이라 MuJoCo viewer로 바로 열림 |
| `progress.png` | 평가별 J와 최고값 |
| `test_eval.json` | 시험 세트(시행 10회, 다른 섭동)로 다시 채점한 초기·최고 설계, 시행별 결과 |
| `cma_state.pkl`, `run_meta.json` | 이어 하기용 상태, 설정 해시·버전 |

## seed 0 결과 (예산 600, 작업자 2개, 32분)

| | 초기 설계 | 최적 설계 |
| --- | --- | --- |
| 학습 J (시행 3회) | 0.036 | **0.990** (평가 593) |
| 시험 J (시행 10회, 다른 섭동) | 0.036, 성공 시행 0/44 | **0.978**, 성공 시행 200/212 |
| 손가락 길이 합 | 450 mm | 351 mm |

| 변수 | 초기 | 최적 | |
| --- | --- | --- | --- |
| `pair_spacing_mm` | 60.0 | 88.7 | 상한(90) 근처 |
| `thumb_gap_mm` | 72.0 | 42.8 | 하한(40) 근처 |
| `pair_open_deg` | 26.7 | 4.3 | 하한(0) 근처 |
| `thumb_open_deg` | 20.0 | 34.9 | |
| `pair_toein_deg` | 24.9 | 28.8 | |
| `pair_splay_deg` | 14.6 | 3.9 | |
| `thumb_yaw_deg` | 0.0 | 17.2 | 0으로 되돌려도 J −0.006 → 거의 영향 없음 |
| `pair_L1_mm` / `pair_L2_mm` | 100 / 50 | 88.2 / 44.0 | |
| `thumb_L1_mm` / `thumb_L2_mm` | 100 / 50 | 51.3 / 35.0 | 둘 다 하한 (L2 하한 35는 가이드 위치 때문) |
| `pair_d_mm` / `thumb_d_mm` | 36 / 42 | 22.1 / 34.5 | 한 쌍은 하한(20) 근처 |

- 짧은 엄지와 넓게 벌어진 가는 한 쌍: 엄지가 책상에 먼저 닿지 않아 엄지가 아래인 비스듬한 접근도 잡는다.
  엄지 distal을 45 mm로 늘리면 J 0.91, 한 쌍 간격을 75 mm로 줄이면 J 0.90.
- 변수 6개가 범위 끝에 있다. 하드웨어가 허락하면 범위를 넓혀 다시 돌려 볼 만하다.
- 한 쌍 간격이 넓어져 차동 풀리 반지름이 16 → 36 mm가 됐다 (텐던이 가이드에서 곧게 내려가는 템플릿 규칙).
- 시험에서 계속 실패하는 후보는 `P1_oblique_az270_w0` 하나 (나머지 21개는 7/10 이상).

## YCB 여러 물체 (`config_ycb.yaml`)

사과 하나 대신 v2와 같은 **YCB 78종**으로 같은 13개 변수를 최적화한다. 손·시뮬레이션·외란·섭동·점수 식은 사과와 같고,
물체가 많아서 v2처럼 후보에 순위를 매겨 상위만 섭동 시행한다.

| | 사과 (`config_hand3.yaml`) | YCB (`config_ycb.yaml`) |
| --- | --- | --- |
| 물체 | apple 1종 | `objects.csv` 78종 (`objects: [..]`, `exclude`로 고를 수 있음) |
| 후보 (자세마다) | 위 3 + 비스듬히 8 | 위 4 + 비스듬히 8 + 옆 4, 방위·손목은 그 자세에서 물체의 수평 장축 h1 기준. 긴 물체(h1 방향 80 mm 초과)는 ±0.25 x 길이 위치에서도 위로 잡기 |
| 섭동 시행 | 모든 후보 R회 | 후보마다 섭동 없는 시뮬레이션 1회(외란 없음)로 순위 → 상위 k + 1개만 R회 (v2의 기구학 예측 순위 자리) |
| J | 자세 점수의 π 가중 합 | 물체 점수 s_o의 평균 (`balance: category`면 범주별 평균의 평균) |
| 선택·시험 | run 끝에 시험 | seed를 모아 `select_final_ycb.py`: 학습 상위 10개 → **검증 세트**(후보 ±5 mm·±10° 섭동, 시행 5회)로 최종 → **시험 1회** (시행 10회) |

- 자세 점수 = (상위 k개 파지 점수 평균 + w_cov x 섭동 없이 잡힌 후보 비율) / (1 + w_cov)
- C_any / C_half / C_full = 자세마다 가장 좋은 파지의 유지 성공률(π 가중)이 > 0 / ≥ 0.5 / = 1인 물체 수
- 학습 후보 4088개 (물체당 평균 52개). 옆 접근은 낮은 물체에서는 열린 손이 책상을 뚫어 자동으로 빠진다.

### 실행 순서

```
python hand3/check_ycb.py --all --workers 11            # 78종 한 번: 오류 물체 없는지 + 실행 시간 추정
foreach ($s in 0..9) { python hand3/run_opt_ycb.py --seed $s --workers 11 }      # PowerShell
python hand3/select_final_ycb.py --seeds 0-9 --summary-only    # 돌리는 중에 seed 요약만 (몇 초)
python hand3/select_final_ycb.py --seeds 0-9 --workers 11      # 검증 → 최종 → 시험

python hand3/view_hand3.py --config hand3/config_ycb.yaml --run hand3/runs_ycb/final --object mug hammer
python hand3/view_hand3.py --config hand3/config_ycb.yaml --run hand3/runs_ycb/seed00 --object banana --record hand3/videos/banana
```

- `--resume`: 끊긴 run을 이어서 (이어 돌린 결과 = 한 번에 돌린 결과, 확인함)
- 시험용 작은 run: `python hand3/run_opt_ycb.py --seed 0 --objects apple mug banana --budget 24 --out hand3/runs_ycb/smoke`
- viewer에서 물체를 여러 개 주면 마지막 후보 다음 →에서 다음 물체 창이 열린다.

### 시간 (이 작업 환경 2코어에서 잰 값)

초기 설계를 78종에 한 번 채점하는 데 105 s (작업자 2개) — 작업자 11개면 설계 하나 약 20 s.
예산 1200이면 run 하나 **약 6–16시간** (잡는 물체가 늘면 외란 시험 때문에 평가가 길어짐), seed 10개면 그 10배.
`check_ycb.py`가 그 컴퓨터에서 다시 추정한다. 줄이려면 `trials.R.train`, `candidates.approaches`, `budget`,
`sim.timestep: 0.001`(결과가 같은지 먼저 확인), 또는 물체 일부.

### 결과

`runs_ycb/seedXX/`: `evals.csv` (J, J_obj, J_cat, C_any/half/full, 범주별 평균, 변수), `per_object.csv` (평가 x 물체별 s_o·유지율·주요 실패 이유),
`init.json`·`best.json` (물체별·자세별 파지 점수), `best_hand.xml`, `progress.png`, `cma_state.pkl`, `run_meta.json`

`runs_ycb/final/`: `select_report.md` (seed별 최고 J, **변수가 seed마다 얼마나 퍼지는지**, 검증 순위, 시험의 범주별 점수, 못 잡는 물체),
`final.json`, `final_hand.xml`, `seeds.csv`, `val.csv`, `test_per_object.csv` (초기 vs 최종)

## 바꿔 보기

- 다른 YCB 물체: `object_name`을 `objects.csv`의 이름으로 (78종 모두 캐시에 있음)
- 변수 고정: `fixed: [thumb_yaw_deg, pair_splay_deg]` 처럼 이름을 적으면 초기값으로 고정되고 나머지만 최적화
- 크기 벌점: `score.w_size` > 0 이면 손가락이 짧은 설계를 선호
- 더 깊거나 얕은 파지도 후보로: `candidates.depth_offsets_mm: [0, 15]`
- 설정을 바꾸면 해시가 바뀌어 `--resume`이 거부된다 (run끼리 섞이지 않게)
