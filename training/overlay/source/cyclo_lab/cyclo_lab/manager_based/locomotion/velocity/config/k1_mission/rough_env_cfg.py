"""1단계: 험지."""

from isaaclab.utils import configclass

from .base_env_cfg import K1MissionBaseEnvCfg
from .terrains import ROUGH_TERRAIN_CFG


@configclass
class K1MissionRoughEnvCfg(K1MissionBaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.use_terrain_generator(ROUGH_TERRAIN_CFG)
