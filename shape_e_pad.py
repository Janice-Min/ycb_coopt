"""(연결용 틀) Shap-E PCA 계수 → 패드 높이맵.

사용하려면 config_exp1.yaml:
    pad:
      generator: shape_e
      shape_e_module: shape_e_pad.py
      shape_e_vars: {a1: [-2, 2], a2: [-2, 2], a3: [-2, 2], T: [2, 10]}   # 패드 하나의 변수 (proximal·distal 각각)
      shape_e_x0:   {a1: 0, a2: 0, a3: 0, T: 5}

규칙: heightmap(params, U, V, pad_cfg) → H [mm], U와 같은 모양의 배열
    params : 패드 하나의 값 dict, 예 {"a1": .., "a2": .., "a3": .., "T": ..}
    U      : 0..1  (패드의 palm 쪽 끝 → 손끝 쪽 끝)
    V      : -1..1 (폭 방향; 손가락 중심 평면 기준)
    H      : capsule 표면 위 높이 (mm). 관절 2 모따기 규칙, 최소 두께(min_h_mm) 처리,
             볼록 타일로 나누기는 coopt/pads.py가 생성기와 상관없이 똑같이 적용하므로 여기서는 하지 않음.

구현 순서 (shape_e_pad_step0.md의 Step 0 코드를 재사용):
    1) z = clip(z0 + α @ basis, -1, 1)           # Step 0의 pca/pca_basis.npz
    2) Shap-E 디코딩 → 메쉬 → pad_to_mujoco.py의 높이맵 단계(+z 방향 윗면 높이, 격자)
    3) 높이맵을 0..1로 정규화한 Hn(x, y)를 (U, V)에 보간하고 × T
주의:
    - 디코딩은 느리므로 α를 반올림한 값을 키로 디스크에 캐시 (예: shape_e_cache/<hash>.npy).
    - 최적화는 여러 worker 프로세스가 동시에 부르므로 GPU 하나를 나눠 쓰게 됨.
      미리 α 격자(예: 각 축 9점)를 디코딩해 높이맵을 저장해 두고 여기서는 보간만 하는 방식이 빠름.
"""


def heightmap(params, U, V, pad_cfg):
    raise NotImplementedError(
        "shape_e_pad.py의 heightmap()을 구현해야 합니다 (위 설명 참고). "
        "지금은 config의 pad.generator를 simple로 두고 쓰세요.")
