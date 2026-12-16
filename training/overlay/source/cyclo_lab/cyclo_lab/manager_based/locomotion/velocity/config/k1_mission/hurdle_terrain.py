"""허들 커리큘럼용 커스텀 sub-terrain (정사각 링 2개).

IsaacLab 의 ``MeshRailsTerrainCfg`` / ``rails_terrain`` (isaaclab/terrains/trimesh/mesh_terrains.py) 은
허들 높이를 ``h = hi - d * (hi - lo)`` 로 계산한다 → 난이도 d 가 클수록 허들이 **낮아진다**.
이 모듈은 구조(타일 중앙 플랫폼을 둘러싼 정사각 링)는 같게 두고 높이 공식만

    h(d) = lo + d * (hi - lo)

로 바로잡은 지형을 제공한다 (rail_height_range 를 뒤집는 우회 없음).

형상 (타일 8x8 m 기준, 타일 중앙이 원점):

    링 i : 안쪽 한 변 = 2 * ring_half_widths[i], 바깥쪽 한 변 = 안쪽 + 2 * hurdle_thickness, 높이 h(d)
    기본 : ring_half_widths = (1.0, 3.0)  → 안쪽 2 m / 6 m 정사각형, 링 사이 간격 2.0 m
"""

from __future__ import annotations

import numpy as np
import trimesh

from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.terrains.trimesh.utils import make_border
from isaaclab.utils import configclass


def hurdle_rings_terrain(
    difficulty: float, cfg: "MeshHurdleRingsTerrainCfg"
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """타일 중앙 플랫폼을 둘러싼 정사각 허들 링들을 만든다. 높이는 난이도에 대해 **증가**한다.

    Args:
        difficulty: 0(쉬움) ~ 1(어려움).
        cfg: 지형 설정.

    Returns:
        (mesh 리스트, 원점). 원점은 타일 중앙, z=0 (플랫폼 위).
    """
    lo, hi = cfg.hurdle_height_range
    hurdle_height = lo + difficulty * (hi - lo)

    half_tile = 0.5 * min(cfg.size)
    for half in cfg.ring_half_widths:
        if half + cfg.hurdle_thickness >= half_tile:
            raise ValueError(
                f"ring half width {half} + thickness {cfg.hurdle_thickness} must be smaller than half tile {half_tile}."
            )

    meshes_list: list[trimesh.Trimesh] = []
    ring_center = (0.5 * cfg.size[0], 0.5 * cfg.size[1], hurdle_height * 0.5)
    for half in cfg.ring_half_widths:
        inner = 2.0 * half
        outer = inner + 2.0 * cfg.hurdle_thickness
        meshes_list += make_border((outer, outer), (inner, inner), hurdle_height, ring_center)

    # 지면 (타일 전체, z<=0)
    ground_dim = (cfg.size[0], cfg.size[1], 1.0)
    ground_pos = (0.5 * cfg.size[0], 0.5 * cfg.size[1], -0.5)
    meshes_list.append(trimesh.creation.box(ground_dim, trimesh.transformations.translation_matrix(ground_pos)))

    origin = np.array([ground_pos[0], ground_pos[1], 0.0])
    return meshes_list, origin


@configclass
class MeshHurdleRingsTerrainCfg(SubTerrainBaseCfg):
    """정사각 허들 링 지형 설정."""

    function = hurdle_rings_terrain

    hurdle_height_range: tuple[float, float] = (0.03, 0.28)
    """난이도 0 → 1 에서 허들 높이 (m). h = lo + d * (hi - lo)."""

    hurdle_thickness: float = 0.04
    """허들 두께 (m). 링의 바깥쪽으로 이 만큼 두껍다 (미션 맵 gen_mission.py 허들 두께 0.04 m)."""

    ring_half_widths: tuple[float, ...] = (1.0, 3.0)
    """각 링 안쪽 변의 절반 (타일 중앙 기준, m)."""
