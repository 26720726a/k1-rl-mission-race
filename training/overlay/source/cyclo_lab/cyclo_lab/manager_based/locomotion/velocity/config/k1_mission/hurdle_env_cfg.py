"""4단계: 허들."""

from isaaclab.utils import configclass

from .base_env_cfg import K1MissionBaseEnvCfg
from .terrains import HURDLE_TERRAIN_CFG


@configclass
class K1MissionHurdleEnvCfg(K1MissionBaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.use_terrain_generator(HURDLE_TERRAIN_CFG, max_init_level=1)

        # TODO: 발을 높이 들도록 하는 보상(feet_air_time 가중치 증가,
        #       발 높이 보상 등)은 분석 보고서의 보상 목록을 보고 결정
