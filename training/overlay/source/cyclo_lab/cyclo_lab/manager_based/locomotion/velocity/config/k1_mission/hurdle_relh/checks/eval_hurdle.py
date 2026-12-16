"""Hurdle-RelH Play 태스크에서 레벨을 고정한 평가 (학습 전·후 같은 조건으로 비교).

컨테이너 /workspace/cyclo_lab 에서:
  ${ISAACLAB_PATH}/isaaclab.sh -p <이 파일> --checkpoint <model.pt> --headless

조건: Play cfg(랜덤화·관측 노이즈·푸시 끔), 리셋 속도 0, 관절 리셋 배율 1,
      시작 위치는 타일 중앙 ±0.5 m, 방향 +x 고정, heading 목표 0, 명령 vx 고정, 20 s.
      레벨 고정(커리큘럼 끔), 타일은 허들 열(1~9)에 고르게 배치.
링 k 통과 = 골반과 두 발목 원점이 모두 타일 중앙에서 (링 바깥 반변 + 0.13 m) 밖
      (정사각 거리 max(|dx|, |dy|)) 이고, 그 뒤 1 s 까지 넘어지지 않음.
넘어짐 = 태스크 종료 base_contact, 또는 공식 심판 기준(골반 < 0.45 m, 기울기 > 70°).
  "fell"      20 s 전체. +x 로 계속 걷기 때문에 타일(4 m)을 벗어나면 다음 레벨 타일이다.
  "fell own"  자기 타일 안(골반이 중앙에서 4 m 이내)에 있을 때 난 넘어짐.
첫 에피소드만 집계. 파일을 쓰지 않고 ``[eval]`` 줄로 출력한다.
"""

import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--levels", type=int, nargs="+", default=[0, 4, 8])
parser.add_argument("--vx", type=float, nargs="+", default=[0.3, 0.4, 0.5])
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--flat", action="store_true", help="use the flat column (0) instead of the hurdle columns")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import hashlib  # noqa: E402
import importlib.metadata as metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import cyclo_lab  # noqa: F401, E402
from cyclo_lab.manager_based.locomotion.velocity.config.k1_mission.hurdle_relh import terrains as T  # noqa: E402

TASK = "Cyclo-Mission-Hurdle-RelH-K1-Rev1-Play-v0"
FOOT_MARGIN, AFTER_S, FALL_Z, FALL_TILT = 0.13, 1.0, 0.45, 70.0


def say(*a):
    print("[eval]", *a, flush=True)


def main():
    env_cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    try:
        from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    except ImportError:
        pass
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.curriculum.terrain_levels = None
    cmd = env_cfg.commands.base_velocity
    cmd.resampling_time_range = (1.0e9, 1.0e9)
    cmd.rel_standing_envs = 0.0
    cmd.rel_heading_envs = 1.0
    cmd.debug_vis = False
    cmd.ranges.lin_vel_x = (args.vx[0], args.vx[0])
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.heading = (0.0, 0.0)
    rb = env_cfg.events.reset_base.params
    rb["pose_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (0.0, 0.0)}
    rb["velocity_range"] = {}
    rj = env_cfg.events.reset_robot_joints.params
    rj["position_range"] = (1.0, 1.0)
    rj["velocity_range"] = (0.0, 0.0)
    say("events:", [k for k, v in env_cfg.events.__dict__.items() if v is not None])

    genv = gym.make(TASK, cfg=env_cfg)
    u = genv.unwrapped
    env = RslRlVecEnvWrapper(genv, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=u.device)
    md5 = hashlib.md5(open(args.checkpoint, "rb").read()).hexdigest()[:8]
    say(f"checkpoint {args.checkpoint} md5 {md5}  envs {u.num_envs}  seed {args.seed}")

    n, dt = u.num_envs, u.step_dt
    robot = u.scene["robot"]
    feet = robot.find_bodies(".*_ankle_roll_link")[0]
    terrain = u.scene.terrain
    cols = terrain.terrain_origins.shape[1]
    outer = [T.PLATFORM_WIDTH / 2 + T.RAIL_THICKNESS_RANGE[0],
             (T.PLATFORM_WIDTH + (8.0 - T.PLATFORM_WIDTH) * 0.6) / 2 + T.RAIL_THICKNESS_RANGE[1]]
    say(f"ring outer half widths {outer}")

    rm = u.reward_manager
    last = {}
    for name in ("feet_stumble", "undesired_contacts"):
        cfg = rm.get_term_cfg(name)

        def make(name=name, func=cfg.func):
            def wrapped(env_, **params):
                value = func(env_, **params)
                last[name] = value.detach().clone()
                return value

            return wrapped

        cfg.func = make()

    say(f"tiles: {'flat column' if args.flat else 'hurdle columns'}")
    say("| level | vx | ring1 pass | ring2 pass | fell | fell own | base_contact | stumble %steps | "
        "stumble envs | undesired %steps | undesired envs | mean max dist [m] |")
    steps = int(round(args.seconds / dt))
    # the whole sweep runs in inference mode: env buffers written by one condition are reused by the next
    with torch.inference_mode():
        for level in args.levels:
            for vx in args.vx:
                term = u.command_manager.get_term("base_velocity")
                term.cfg.ranges.lin_vel_x = (vx, vx)
                terrain.terrain_levels[:] = level
                terrain.terrain_types[:] = 1 + torch.arange(n, device=u.device) % (cols - 1)  # column 0 is flat
                if args.flat:
                    terrain.terrain_types[:] = 0
                terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
                obs, _ = env.reset()
                policy_nn = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor_critic
                policy_nn.reset(torch.ones(n, dtype=torch.long, device=u.device))
                alive = torch.ones(n, dtype=torch.bool, device=u.device)
                cross = torch.full((n, 2), float("inf"), device=u.device)
                fall_t = torch.full((n,), float("inf"), device=u.device)
                base_c = torch.zeros(n, dtype=torch.bool, device=u.device)
                count = {k: torch.zeros(n, device=u.device) for k in ("feet_stumble", "undesired_contacts")}
                alive_steps = torch.zeros(n, device=u.device)
                far = torch.zeros(n, device=u.device)
                own = torch.zeros(n, dtype=torch.bool, device=u.device)  # fell before leaving the tile
                for k in range(steps):
                    # state before the step: after a termination the env is already reset inside step()
                    obs, _, dones, _ = env.step(policy(obs))
                    t = (k + 1) * dt
                    for name in count:
                        count[name] += (alive & (last[name] > 0)).float()
                    alive_steps += alive.float()
                    done = dones.bool()
                    had = torch.isfinite(fall_t)
                    bc = u.termination_manager.get_term("base_contact")
                    base_c |= alive & bc
                    fall_t = torch.where(alive & bc & torch.isinf(fall_t), torch.full_like(fall_t, t), fall_t)
                    live = alive & ~done  # state of a finished env belongs to its next episode
                    o = u.scene.env_origins
                    pts = torch.cat([robot.data.root_pos_w[:, None, :], robot.data.body_pos_w[:, feet, :]], dim=1)
                    d = (pts[..., :2] - o[:, None, :2]).abs().amax(dim=-1)  # (n, 3)
                    z = robot.data.root_pos_w[:, 2] - o[:, 2]
                    tilt = -robot.data.projected_gravity_b[:, 2]
                    ref_fall = live & ((z < FALL_Z) | (tilt < math.cos(math.radians(FALL_TILT))))
                    fall_t = torch.where(ref_fall & torch.isinf(fall_t), torch.full_like(fall_t, t), fall_t)
                    own |= torch.isfinite(fall_t) & ~had & (far < 4.0)
                    far = torch.where(live, torch.maximum(far, d[:, 0]), far)
                    for r in range(2):
                        now = live & (d.amin(dim=1) > outer[r] + FOOT_MARGIN) & torch.isinf(cross[:, r])
                        cross[:, r] = torch.where(now, torch.full_like(fall_t, t), cross[:, r])
                    alive = live
                    if not alive.any():
                        break
                passed = [(torch.isfinite(cross[:, r]) & (fall_t > cross[:, r] + AFTER_S)) for r in range(2)]
                rate = {k: 100 * (count[k].sum() / alive_steps.sum()).item() for k in count}
                say(f"| {level} | {vx} | {int(passed[0].sum())}/{n} | {int(passed[1].sum())}/{n} | "
                    f"{int(torch.isfinite(fall_t).sum())}/{n} | {int(own.sum())}/{n} | {int(base_c.sum())}/{n} | "
                    f"{rate['feet_stumble']:.2f} | {int((count['feet_stumble'] > 0).sum())}/{n} | "
                    f"{rate['undesired_contacts']:.2f} | {int((count['undesired_contacts'] > 0).sum())}/{n} | "
                    f"{far.mean().item():.2f} |")
    say("done")
    genv.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
