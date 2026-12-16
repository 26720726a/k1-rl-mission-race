"""2단계: 계단."""

from isaaclab.utils import configclass

from .base_env_cfg import K1MissionBaseEnvCfg
from .terrains import STAIRS_TERRAIN_CFG


@configclass
class K1MissionStairsEnvCfg(K1MissionBaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.use_terrain_generator(STAIRS_TERRAIN_CFG, max_init_level=1)

        # 계단은 천천히, 정면으로
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = (0.0, 0.5)
        cmd.ranges.lin_vel_y = (-0.1, 0.1)
