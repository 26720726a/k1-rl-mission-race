"""K1 Mission 공통 베이스 설정.

원칙: 관측·행동·제어 주기·PD 게인은 기존 K1Rev1FlatEnvCfg 그대로 유지한다.
      → 4개 스킬이 같은 입출력을 가져서 MuJoCo(ai_sapiens)에서 스킬을 전환하기 쉽고,
        sim-to-sim 불일치 지점이 한 곳으로 모인다.
      단계별 파일에서는 지형, 명령 범위, 보상 가중치, (공) 오브젝트만 바꾼다.

TODO(분석 보고서로 확인): 아래 import 경로, 명령 term 이름(base_velocity),
      커리큘럼 term 이름(terrain_levels)이 실제 코드와 맞는지.
"""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as vel_mdp

from cyclo_lab.manager_based.locomotion.velocity.config.k1_rev1.flat_env_cfg import (
    K1Rev1FlatEnvCfg,
)

from . import mdp as mission_mdp

# 발 링크 이름 (flat_env_cfg 의 발 보상이 쓰는 ``.*_ankle_roll_link`` 와 동일)
_FOOT_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link")


@configclass
class K1MissionBaseEnvCfg(K1Rev1FlatEnvCfg):
    """평지 K1 설정을 그대로 물려받는 공통 베이스."""

    def __post_init__(self):
        super().__post_init__()

        # 미션은 주로 전진 → 명령 범위를 전진 위주로 좁힘
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = (0.0, 0.8)
        cmd.ranges.lin_vel_y = (-0.2, 0.2)
        cmd.ranges.ang_vel_z = (-0.5, 0.5)

    # ------------------------------------------------------------------
    def use_terrain_generator(self, generator: TerrainGeneratorCfg, max_init_level: int = 2):
        """평지(plane) 대신 지형 생성기를 쓰고 난이도 커리큘럼을 켠다.

        * 정책/critic 관측에는 height_scan 을 **추가하지 않는다** (blind 정책, 관측 390/405 유지).
        * 높이 스캐너(RayCaster)는 **보상 계산 전용**으로 씬에 추가한다.
            - ``height_scanner`` : 부모(velocity_env_cfg.py:68-75)와 같은 설정, prim 만 torso_link.
              base_height 보상의 지면 높이 보정에 사용.
            - ``<발 링크>_scanner`` : 각 발 바로 아래로 쏘는 단일 레이. 발 높이 보상(feet_clearance)에 사용.
        * base_height / feet_clearance 를 지면 기준 상대 높이 버전으로 교체한다.
        """
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = generator
        self.scene.terrain.max_init_terrain_level = max_init_level
        self.curriculum.terrain_levels = CurrTerm(func=vel_mdp.terrain_levels_vel)

        # 스캐너 갱신 주기 = 정책 주기 (부모 velocity_env_cfg.py:319-320 과 동일)
        scan_period = self.decimation * self.sim.dt

        # --- 보상 전용 높이 스캐너 (torso_link, 부모와 같은 격자) ---
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
            update_period=scan_period,
        )
        # --- 발 아래 지면 높이용 단일 레이 (월드 정렬: 발 자세와 무관하게 수직 아래) ---
        for link in _FOOT_LINKS:
            setattr(
                self.scene,
                f"{link}_scanner",
                RayCasterCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Robot/{link}",
                    offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
                    ray_alignment="world",
                    pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.0, 0.0]),
                    debug_vis=False,
                    mesh_prim_paths=["/World/ground"],
                    update_period=scan_period,
                ),
            )

        # --- 지면 기준 보상 ---
        # base_height: (z_root - (0.80 + mean(지면 z)))^2  (isaaclab base_height_l2 의 sensor_cfg 동작)
        self.rewards.base_height.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        # feet_clearance: 같은 가중치·파라미터, 함수만 지면 상대 버전으로 교체 (term 이름·개수 유지)
        old = self.rewards.feet_clearance
        self.rewards.feet_clearance = RewTerm(
            func=mission_mdp.foot_clearance_rel_ground, weight=old.weight, params=dict(old.params)
        )
