"""K1 Mission Race 단계별 지형(맵) 정의.

각 TerrainGeneratorCfg는 num_rows(난이도 단계) x num_cols(변형) 격자로 지형 타일을 만든다.
curriculum=True 이면 row가 쉬운 것→어려운 것 순서로 배치되고,
terrain_levels 커리큘럼이 잘 걷는 로봇을 더 어려운 row로 옮긴다.

TODO: 높이/폭 값은 ai_sapiens의 Mission Race 맵 실측값에 맞춰 조정할 것.
      (K1 키 약 1m 기준의 보수적인 초기값)
"""

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg

from .hurdle_terrain import MeshHurdleRingsTerrainCfg

_COMMON = dict(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,          # 난이도 단계 수
    num_cols=10,          # 같은 난이도 안의 변형 수
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
)

# 1. 험지: 울퉁불퉁한 바닥 + 완만한 경사
ROUGH_TERRAIN_CFG = TerrainGeneratorCfg(
    **_COMMON,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.5, noise_range=(0.0, 0.05), noise_step=0.01, border_width=0.25
        ),
        "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.2, slope_range=(0.0, 0.2), platform_width=2.0, border_width=0.25
        ),
        "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.2, slope_range=(0.0, 0.2), platform_width=2.0, border_width=0.25
        ),
    },
)

# 2. 계단: 오르기(피라미드) + 내려가기(역피라미드)
STAIRS_TERRAIN_CFG = TerrainGeneratorCfg(
    **_COMMON,
    sub_terrains={
        "stairs_up": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.5,
            step_height_range=(0.02, 0.12),   # TODO: 미션 계단 높이
            step_width=0.30,                  # TODO: 미션 계단 폭
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "stairs_down": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.5,
            step_height_range=(0.02, 0.12),
            step_width=0.30,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
    },
)

# 4. 허들: 중앙 플랫폼을 둘러싼 사각 레일 → 어느 방향으로 걸어도 넘어야 함
HURDLE_TERRAIN_CFG = TerrainGeneratorCfg(
    **_COMMON,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        # 커스텀 정사각 링 허들: 높이 h = lo + d*(hi-lo) (난이도↑ → 허들↑), 두께 0.04 m,
        # 링 안쪽 반변 1.0 m / 3.0 m (간격 2.0 m). 미션 허들 0.13 m, 보너스 허들 0.25 m 포함.
        "hurdles": MeshHurdleRingsTerrainCfg(
            proportion=0.9,
            hurdle_height_range=(0.03, 0.28),
            hurdle_thickness=0.04,
            ring_half_widths=(1.0, 3.0),
        ),
    },
)
