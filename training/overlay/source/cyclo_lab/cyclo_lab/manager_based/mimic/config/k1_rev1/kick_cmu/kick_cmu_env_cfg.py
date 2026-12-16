"""K1 Rev.1 mimic environment configuration: KickCMU stage 1 (clip cmu_kick_right_74_06_e154_k34).

Copy of ../kick_right_env_cfg.py. Differences: motion file, class names, episode length, num_envs
default, a ball in the scene, and two extra observations (ball and goal position).
Rewards, terminations, randomization events and the PPO config are the mimic defaults used by KickRight.
Report: ~/rl_project/reports/ (KickCMU stage 1).
"""

import math
from dataclasses import fields

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from cyclo_lab.assets.robots import CYCLO_LAB_ASSETS_DATA_DIR
from cyclo_lab.manager_based.mimic.config.k1_rev1.base_env_cfg import K1Rev1MimicEnvCfg
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu import ball_goal
from cyclo_lab.manager_based.mimic.tracking_env_cfg import MySceneCfg, ObservationsCfg

CLIP = "cmu_kick_right_74_06_e154_k34"
TRAJECTORY_FILE = f"{CYCLO_LAB_ASSETS_DATA_DIR}/motions/K1_rev1/{CLIP}/{CLIP}.npz"

# KickRight: 8.0 s for a 3.96 s clip. Same ratio for the 3.70 s clip: 3.70 * 8.0 / 3.96 = 7.47 s.
EPISODE_LENGTH_S = 7.47

# Ball properties of the official course map (course_cfg.py / env_cfg.py): radius, mass, hollow shell,
# sliding friction. MuJoCo torsional (0.005) and rolling (0.0001) friction have no PhysX material field.
BALL_RADIUS = 0.11
BALL_MASS = 0.43
BALL_FRICTION = 0.8

# Positions relative to the env origin, i.e. in the frame of the reference NPZ.
# Ball: 0.707 m ahead and 0.155 m to the right of the start right ankle (-0.1123, 0.0745), start heading -89.24 deg.
BALL_POSITION = (-0.2578, -0.6345, BALL_RADIUS)
# Goal point: 1.48 m from the ball along the reference kick direction (+3.25 deg left of the start heading),
# at ball-centre height.
GOAL_POSITION = (-0.1543, -2.1109, BALL_RADIUS)
# RoboNaldo stage 1 (tracking_params.yaml): ball spawned at rest, +-0.1 m in x and y.
BALL_SPAWN_NOISE_XY = (-0.1, 0.1)

# A start at or after this reference time (just before the estimated impact at 1.74 s) means the ball has
# already been kicked: it is put 3.0 m further along the kick direction, on the ground, at rest.
BALL_FAR_START_S = 1.70
BALL_FAR_DISTANCE = 3.0
_KICK_X, _KICK_Y = GOAL_POSITION[0] - BALL_POSITION[0], GOAL_POSITION[1] - BALL_POSITION[1]
BALL_FAR_POSITION = (
    BALL_POSITION[0] + BALL_FAR_DISTANCE * _KICK_X / math.hypot(_KICK_X, _KICK_Y),
    BALL_POSITION[1] + BALL_FAR_DISTANCE * _KICK_Y / math.hypot(_KICK_X, _KICK_Y),
    BALL_RADIUS,
)

# Left single support of the reference (kick swing), for the failure-phase metric (logging only).
SINGLE_SUPPORT_WINDOW_S = (1.4, 2.7)

# Observation noise, RoboNaldo values (ball +-0.03 m, goal +-0.1 m); clip as its +-8 m clamp.
BALL_OBS_NOISE = 0.03
GOAL_OBS_NOISE = 0.1
BALL_GOAL_OBS_CLIP = (-8.0, 8.0)

_BALL_PARAMS = {"command_name": "reference_trajectory", "asset_name": "ball"}
_GOAL_PARAMS = {"command_name": "reference_trajectory", "goal_position": GOAL_POSITION}


@configclass
class KickCMUSceneCfg(MySceneCfg):
    """Mimic scene plus one ball per env."""

    ball: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        init_state=RigidObjectCfg.InitialStateCfg(pos=BALL_POSITION),
        spawn=sim_utils.SphereCfg(
            radius=BALL_RADIUS,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                linear_damping=0.0,
                angular_damping=0.0,
                max_depenetration_velocity=1.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=BALL_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            # "max": ball-ground contact gets max(0.8, 1.0) = 1.0, as MuJoCo combines them on the course.
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=BALL_FRICTION,
                dynamic_friction=BALL_FRICTION,
                restitution=0.0,
                friction_combine_mode="max",
                restitution_combine_mode="multiply",
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.95, 0.95)),
        ),
    )


@configclass
class KickCMUObservationsCfg(ObservationsCfg):
    """Mimic observations with the ball and goal appended at the end of both groups (same in every stage)."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        ball_position_b = ObsTerm(
            func=ball_goal.ball_position_in_anchor_frame,
            params=_BALL_PARAMS,
            noise=Unoise(n_min=-BALL_OBS_NOISE, n_max=BALL_OBS_NOISE),
            clip=BALL_GOAL_OBS_CLIP,
        )
        goal_position_b = ObsTerm(
            func=ball_goal.goal_position_in_anchor_frame,
            params=_GOAL_PARAMS,
            noise=Unoise(n_min=-GOAL_OBS_NOISE, n_max=GOAL_OBS_NOISE),
            clip=BALL_GOAL_OBS_CLIP,
        )

    @configclass
    class PrivilegedCfg(ObservationsCfg.PrivilegedCfg):
        ball_position_b = ObsTerm(
            func=ball_goal.ball_position_in_anchor_frame, params=_BALL_PARAMS, clip=BALL_GOAL_OBS_CLIP
        )
        goal_position_b = ObsTerm(
            func=ball_goal.goal_position_in_anchor_frame, params=_GOAL_PARAMS, clip=BALL_GOAL_OBS_CLIP
        )

    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()


@configclass
class K1Rev1KickCMUEnvCfg(K1Rev1MimicEnvCfg):
    scene: KickCMUSceneCfg = KickCMUSceneCfg(num_envs=2048, env_spacing=2.5)
    observations: KickCMUObservationsCfg = KickCMUObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = EPISODE_LENGTH_S
        # Same reference command settings, with the class that also resets the ball.
        base = self.commands.reference_trajectory
        self.commands.reference_trajectory = ball_goal.BallReferenceTrajectoryCommandCfg(
            **{f.name: getattr(base, f.name) for f in fields(base) if f.name != "class_type"},
            ball_asset_name="ball",
            ball_position=BALL_POSITION,
            ball_position_noise_xy=BALL_SPAWN_NOISE_XY,
            failure_window_s=SINGLE_SUPPORT_WINDOW_S,
            ball_far_start_s=BALL_FAR_START_S,
            ball_far_position=BALL_FAR_POSITION,
        )
        self.commands.reference_trajectory.trajectory_file = TRAJECTORY_FILE
        self.events.ball_hollow_inertia = EventTerm(
            func=ball_goal.set_hollow_sphere_inertia,
            mode="startup",
            params={"asset_name": "ball", "radius": BALL_RADIUS},
        )


@configclass
class K1Rev1KickCMUPlayEnvCfg(K1Rev1KickCMUEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.episode_length_s = 1e9
        self.commands.reference_trajectory.start_from_zero = True
        self.commands.reference_trajectory.ball_position_noise_xy = (0.0, 0.0)
        self.events.push_robot = None
        self.observations.policy.enable_corruption = False
