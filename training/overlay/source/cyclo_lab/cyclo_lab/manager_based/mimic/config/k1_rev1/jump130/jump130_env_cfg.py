# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""K1 Rev.1 mimic environment configuration: Jump130 (clip jump_60_130).

Copy of ../jump_env_cfg.py (the settings of run 2026-11-23_22-57-21); only the
motion file and the class names differ.  Events / delayed action come from ../jump_events.py.
"""

import os
from dataclasses import fields

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from cyclo_lab.assets.robots import CYCLO_LAB_ASSETS_DATA_DIR
from cyclo_lab.assets.robots.K1_rev1 import MAX_SPEED_QC060_200_R020_RE, MAX_SPEED_QC080_240_R020_RE
from cyclo_lab.manager_based.mimic.config.k1_rev1.base_env_cfg import K1Rev1MimicEnvCfg
from cyclo_lab.manager_based.mimic.config.k1_rev1.jump_events import (
    DelayedJointPositionActionCfg,
    base_ang_vel_delayed,
    joint_pos_rel_delayed,
    joint_vel_rel_delayed,
    randomize_joint_velocity_limits,
)

TRAJECTORY_FILE = f"{CYCLO_LAB_ASSETS_DATA_DIR}/motions/K1_rev1/jump_60_130/jump_60_130.npz"

# 다리 관절 속도 한계 랜덤화 범위 [rad/s] (reports/jump_vlim_randomization.md)
# 하한 = 실물/Isaac 기본 한계(K1_rev1.py:38-39), 상한 = MuJoCo(무제한)를 흉내 내는 큰 값.
VLIM_HI = 40.0
VLIM_RANGE_LEG = (MAX_SPEED_QC080_240_R020_RE, VLIM_HI)  # 고관절 yaw/roll/pitch, 무릎, 발목 pitch: U(11.519, 40)
VLIM_RANGE_ANKLE_ROLL = (MAX_SPEED_QC060_200_R020_RE, VLIM_HI)  # 발목 roll: U(20.944, 40)
VLIM_JOINT_RANGES = {
    ".*_(hip_yaw|hip_roll|hip_pitch|knee|ankle_pitch)_joint": VLIM_RANGE_LEG,
    ".*_ankle_roll_joint": VLIM_RANGE_ANKLE_ROLL,
}
# Play 전용: 환경변수 K1_JUMP_PLAY_VLIM=40 이면 Play에서 다리 속도 한계를 40으로 고정 (MuJoCo 조건 재현).
# 미설정이면 Play는 원래 한계(11.519 / 20.944)를 그대로 쓴다.
PLAY_VLIM_ENV = "K1_JUMP_PLAY_VLIM"

# 지연 랜덤화 (reports/jump_delay_randomization.md). 1 지연 스텝 = 1 물리 스텝 = sim.dt = 5 ms (decimation 4).
DELAY_PROBS = (0.4, 0.5, 0.1)  # P(k=0), P(k=1), P(k=2): 행동 지연 0 / 5 / 10 ms
OBS_DELAY_PROB = 0.4  # 관절 pos/vel, base_ang_vel 관측이 1 물리 스텝(5 ms) 이전 값일 확률
# Play 전용: K1_JUMP_PLAY_DELAY=<k> 이면 행동 지연을 k 물리 스텝에 고정(기본 0). K1_JUMP_PLAY_OBS_DELAY=<0|1> 로 관측 지연 고정(기본 0).
PLAY_DELAY_ENV = "K1_JUMP_PLAY_DELAY"
PLAY_OBS_DELAY_ENV = "K1_JUMP_PLAY_OBS_DELAY"


@configclass
class K1Rev1Jump130EnvCfg(K1Rev1MimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 8.0  # kick ~3.98 s: 약 2회 반복 (reports/kick_mimic_setup.md 참조)
        self.commands.reference_trajectory.trajectory_file = TRAJECTORY_FILE
        # 점프: 이륙 직후 참조 발/손 z가 0.1초에 ~0.25 m 오름 → 기본 0.25 m면 약간만 늦어도 종료 (reports/jump_termination_fix.md)
        self.terminations.end_body_pos.params["threshold"] = 0.5
        self.terminations.anchor_height.params["threshold"] = 0.4
        # 행동 지연: 같은 설정의 JointPositionAction 을 점프 전용 지연 버전으로 교체(필드 복사, class_type 제외)
        old = self.actions.joint_pos
        self.actions.joint_pos = DelayedJointPositionActionCfg(
            **{f.name: getattr(old, f.name) for f in fields(old) if f.name != "class_type"}
        )
        self.actions.joint_pos.delay_probs = DELAY_PROBS
        self.actions.joint_pos.obs_delay_prob = OBS_DELAY_PROB
        # 관측 지연: 관측 term 의 함수만 지연 버전으로 교체 (순서·params·noise·scale·차원 불변)
        self.observations.policy.base_ang_vel.func = base_ang_vel_delayed
        self.observations.policy.joint_pos_rel.func = joint_pos_rel_delayed
        self.observations.policy.joint_vel_rel.func = joint_vel_rel_delayed
        # 리셋 때마다 env별·관절별 다리 속도 한계 랜덤화 (팔·허리는 그대로)
        self.events.leg_velocity_limit = EventTerm(
            func=randomize_joint_velocity_limits,
            mode="reset",
            params={"joint_ranges": dict(VLIM_JOINT_RANGES)},
        )


@configclass
class K1Rev1Jump130PlayEnvCfg(K1Rev1Jump130EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.episode_length_s = 1e9
        self.commands.reference_trajectory.start_from_zero = True
        self.events.push_robot = None
        # 속도 한계 랜덤화 끔 → 원래 한계 유지. K1_JUMP_PLAY_VLIM 지정 시 해당 값으로 고정(범위 lo=hi).
        self.events.leg_velocity_limit = None
        play_vlim = os.environ.get(PLAY_VLIM_ENV)
        if play_vlim:
            v = float(play_vlim)
            self.events.leg_velocity_limit = EventTerm(
                func=randomize_joint_velocity_limits,
                mode="reset",
                params={"joint_ranges": {pat: (v, v) for pat in VLIM_JOINT_RANGES}},
            )
        self.observations.policy.enable_corruption = False
        # 지연: 기본 0, 환경변수로 고정
        self.actions.joint_pos.fixed_delay_steps = int(os.environ.get(PLAY_DELAY_ENV, "0"))
        self.actions.joint_pos.fixed_obs_delay_steps = int(os.environ.get(PLAY_OBS_DELAY_ENV, "0"))
