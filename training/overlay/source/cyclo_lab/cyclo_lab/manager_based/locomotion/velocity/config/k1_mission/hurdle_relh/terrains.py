"""Hurdle-RelH 지형: 평지 0.1 + 정사각 링 허들 0.9 (IsaacLab MeshRailsTerrainCfg 사용, 원본 무수정).

타일 크기·행/열 수·커리큘럼 등 공통 값은 기존 k1_mission 지형(``..terrains._COMMON``)과 같다.

허들 높이
  IsaacLab ``rails_terrain`` 은  h = r[1] - difficulty * (r[1] - r[0])  (r = rail_height_range).
  r = (0.16, 0.02) 로 **역순**으로 주면  h = 0.02 + difficulty * 0.14 가 되어
  난이도(레벨)가 오를수록 높아진다.  레벨 L 의 difficulty 는 (L + U(0,1)) / num_rows.

링 위치 (타일 중앙 기준, platform_width = w, 타일 8 m)
  링 1 안쪽 반변 = w / 2
  링 2 안쪽 반변 = (w + (8 - w) * 0.6) / 2
  w = 2.0 → 1.0 m / 2.8 m  (두께 0.10 m 이므로 바깥쪽 1.1 m / 2.9 m)
"""

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg

from ..terrains import _COMMON

# (high, low) 순서: 위 설명 참조
RAIL_HEIGHT_RANGE = (0.16, 0.02)
RAIL_THICKNESS_RANGE = (0.10, 0.10)  # (안쪽 링, 바깥 링)
PLATFORM_WIDTH = 2.0  # 리셋 위치(±0.5 m)와 링 1 사이에 0.5 m 이상 여유

HURDLE_RELH_TERRAIN_CFG = TerrainGeneratorCfg(
    **_COMMON,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        "hurdles": terrain_gen.MeshRailsTerrainCfg(
            proportion=0.9,
            rail_thickness_range=RAIL_THICKNESS_RANGE,
            rail_height_range=RAIL_HEIGHT_RANGE,
            platform_width=PLATFORM_WIDTH,
        ),
    },
)
