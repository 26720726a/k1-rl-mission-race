"""Hurdle-RelH 검증 a(지형 메시) · b(보상 #17/#27) · e(체크포인트 strict 로드).

컨테이너 /workspace/cyclo_lab 에서:
  ${ISAACLAB_PATH}/isaaclab.sh -p <이 파일> --checkpoint <model_35000.pt> --headless

이 폴더는 일부러 ``__init__.py`` 가 없다 (태스크 자동 import 대상에서 빠지도록).
파일을 쓰지 않고 결과를 표준 출력의 ``[chk]`` 줄로 낸다.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=1000)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import importlib.metadata as metadata  # noqa: E402
import inspect  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import omni.usd  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab.sensors.sensor_base import SensorBase  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import cyclo_lab  # noqa: F401, E402
from cyclo_lab.manager_based.locomotion.velocity.config.k1_mission.stairs_relh import mdp as stairs_mdp  # noqa: E402

TASK = "Cyclo-Mission-Hurdle-RelH-K1-Rev1-v0"


def say(*a):
    print("[chk]", *a, flush=True)


def main():
    env_cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    version = metadata.version("rsl-rl-lib")
    try:
        from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version)
    except ImportError:
        pass
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = agent_cfg.seed
    gen = env_cfg.scene.terrain.terrain_generator
    say(f"rsl-rl-lib {version}  experiment_name {agent_cfg.experiment_name}  seed {agent_cfg.seed}")
    say(f"generator size {gen.size} rows {gen.num_rows} cols {gen.num_cols} curriculum {gen.curriculum} "
        f"max_init_level {env_cfg.scene.terrain.max_init_terrain_level}")
    for name, sub in gen.sub_terrains.items():
        say(f"  sub_terrain {name}: {type(sub).__name__} proportion {sub.proportion} "
            f"rail_height_range {getattr(sub, 'rail_height_range', '-')} "
            f"thickness {getattr(sub, 'rail_thickness_range', '-')} platform {getattr(sub, 'platform_width', '-')}")
    say(f"configclass validate(): missing fields = {gen.validate() if hasattr(gen, 'validate') else 'n/a'}")

    genv = gym.make(TASK, cfg=env_cfg)
    u = genv.unwrapped

    # ---------------------------------------------------------------- a. terrain
    say("== a. terrain mesh (/World/ground)")
    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    points = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/ground")):
        if prim.IsA(UsdGeom.Mesh):
            pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
            m = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            points.append(pts @ m[:3, :3] + m[3, :3])
            say(f"  mesh {prim.GetPath()}  vertices {len(pts)}")
    points = np.concatenate(points)
    origins = u.scene.terrain.terrain_origins.cpu().numpy()
    half = gen.size[0] / 2
    per_level = []
    for row in range(origins.shape[0]):
        heights, radii, flat_cols = [], [], []
        for col in range(origins.shape[1]):
            d = points - origins[row, col]
            sel = (np.abs(d[:, 0]) < half - 1e-3) & (np.abs(d[:, 1]) < half - 1e-3) & (d[:, 2] > 1e-4)
            if not sel.any():
                flat_cols.append(col)
                continue
            z = np.unique(np.round(d[sel, 2], 4))
            r = np.unique(np.round(np.maximum(np.abs(d[sel, 0]), np.abs(d[sel, 1])), 3))
            if len(z) != 1:
                say(f"  WARNING row {row} col {col}: several heights {z}")
            heights.append(float(z.max()))
            radii.append(tuple(float(v) for v in r))
        uniq = sorted(set(radii))
        per_level.append((min(heights), max(heights)))
        thick = [(round(r[1] - r[0], 3), round(r[3] - r[2], 3)) for r in uniq if len(r) == 4]
        say(f"  level {row}: hurdle tiles {len(heights)} flat cols {flat_cols}  height min {min(heights):.4f} "
            f"max {max(heights):.4f}  (expected {0.02 + 0.014 * row:.3f}..{0.02 + 0.014 * (row + 1):.3f})  "
            f"vertex ring radii {uniq}  thickness {sorted(set(thick))}")
    say(f"  0.143 m falls in level(s): "
        f"{[r for r in range(len(per_level)) if 0.02 + 0.014 * r <= 0.143 <= 0.02 + 0.014 * (r + 1)]} by formula; "
        f"measured min/max cover it in {[r for r, (a, b) in enumerate(per_level) if a <= 0.143 <= b]}")

    # ------------------------------------------------------- e. checkpoint load
    say("== e. checkpoint")
    env = RslRlVecEnvWrapper(genv, clip_actions=agent_cfg.clip_actions)
    say(f"  obs dims {u.observation_manager.group_obs_dim}  action dim {u.action_manager.total_action_dim}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ckpt = torch.load(args.checkpoint, map_location=agent_cfg.device, weights_only=False)
    policy_nn = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor_critic
    result = policy_nn.load_state_dict(ckpt["model_state_dict"], strict=True)
    say(f"  strict load_state_dict({args.checkpoint}): {result}")
    runner.load(args.checkpoint)
    say(f"  runner.load OK, current_learning_iteration = {runner.current_learning_iteration}, "
        f"checkpoint iter = {ckpt.get('iter')}")
    src = inspect.getsource(type(runner).learn)
    for line in src.splitlines():
        if any(k in line for k in ("range(", "start_iter", "tot_iter", "total_it", "save_interval", "self.save(")):
            say("  learn():", line.strip())
    src = inspect.getsource(SensorBase.update)
    for line in src.splitlines():
        if "history_length" in line or "_update_outdated_buffers" in line:
            say("  SensorBase.update:", line.strip())

    # ----------------------------------------------------------------- b. rewards
    say("== b. rewards")
    rm = u.reward_manager
    say(f"  reward terms {len(rm.active_terms)}")
    for name in ("undesired_contacts", "feet_clearance", "feet_stumble"):
        c = rm.get_term_cfg(name)
        say(f"  {name}: func {c.func.__module__}.{c.func.__name__} weight {c.weight} params "
            f"{ {k: v for k, v in c.params.items() if k != 'asset_cfg' and k != 'sensor_cfg'} }")
    sensor = u.scene.sensors["contact_forces"]
    say(f"  contact history_length {sensor.cfg.history_length} update_period {sensor.cfg.update_period} "
        f"decimation {u.cfg.decimation} sim.dt {u.cfg.sim.dt}")

    stumble_cfg = rm.get_term_cfg("feet_stumble")
    feet_ids = stumble_cfg.params["sensor_cfg"].body_ids
    say(f"  stumble bodies {[sensor.body_names[i] for i in feet_ids]}")
    n = u.num_envs
    acc = torch.zeros(n, dtype=torch.bool, device=u.device)  # any of the 4 physics substeps
    tally = dict(steps=0, hist=0, last=0, all4=0, last_not_hist=0, hist_not_last=0, all4_not_hist=0,
                 all4_not_last=0, h0_mismatch=0.0)
    series = {k: [] for k in ("feet_clearance", "feet_stumble", "undesired_contacts")}

    scene_update = u.scene.update

    def update_and_watch(dt):
        scene_update(dt)
        acc.logical_or_(stairs_mdp.feet_stumble(u, **stumble_cfg.params) > 0)

    u.scene.update = update_and_watch

    def wrap(name):
        cfg = rm.get_term_cfg(name)
        func = cfg.func

        def wrapped(env_, **params):
            value = func(env_, **params)
            series[name].append(value.detach().clone())
            if name == "feet_stumble":
                last = stairs_mdp.feet_stumble(env_, **params) > 0  # comparison only, not part of the reward
                hist = value > 0
                tally["steps"] += n
                tally["hist"] += int(hist.sum())
                tally["last"] += int(last.sum())
                tally["all4"] += int(acc.sum())
                tally["last_not_hist"] += int((last & ~hist).sum())
                tally["hist_not_last"] += int((hist & ~last).sum())
                tally["all4_not_hist"] += int((acc & ~hist).sum())
                tally["all4_not_last"] += int((acc & ~last).sum())
                s = env_.scene.sensors["contact_forces"].data
                tally["h0_mismatch"] = max(tally["h0_mismatch"],
                                           float((s.net_forces_w_history[:, 0] - s.net_forces_w).abs().max()))
            return value

        cfg.func = wrapped

    for name in series:
        wrap(name)

    # spread the robots over all levels so the check also sees tall hurdles
    terrain = u.scene.terrain
    terrain.terrain_levels[:] = torch.arange(n, device=u.device) % terrain.terrain_origins.shape[0]
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    obs, _ = env.reset()
    policy = runner.get_inference_policy(device=u.device)
    dones_total, over_rail, foot_samples = 0, 0, 0
    with torch.inference_mode():
        for _ in range(args.steps):
            acc[:] = False
            obs, _, dones, _ = env.step(policy(obs))
            dones_total += int(dones.sum())
            g = torch.stack([u.scene.sensors[f"{s}_ankle_roll_link_scanner"].data.ray_hits_w[:, 0, 2]
                             for s in ("left", "right")], dim=1)
            over_rail += int((g > 0.01).sum())
            foot_samples += g.numel()
    for name, values in series.items():
        v = torch.stack(values).float()  # undesired_contacts returns a count (long)
        w = rm.get_term_cfg(name).weight
        say(f"  {name}: calls {len(values)}  raw mean {v.mean().item():.5f} min {v.min().item():.4f} "
            f"max {v.max().item():.4f}  nonzero {100 * (v != 0).float().mean().item():.3f} %  "
            f"finite {bool(torch.isfinite(v).all())}  weighted mean {w * v.mean().item():.5f}")
    say(f"  foot ray hits the top of a rail (ground > 0.01 m): {100 * over_rail / foot_samples:.3f} % of foot samples")
    say(f"  stumble detections over {tally['steps']} env steps: history(3 substeps) {tally['hist']}  "
        f"last step only {tally['last']}  all 4 substeps(reference) {tally['all4']}")
    say(f"  last-only detected but history missed: {tally['last_not_hist']}   history detected but last-only "
        f"missed: {tally['hist_not_last']}")
    say(f"  4-substep reference detected but history missed: {tally['all4_not_hist']}   but last-only missed: "
        f"{tally['all4_not_last']}")
    say(f"  max |history[:,0] - net_forces_w| = {tally['h0_mismatch']:.6f}   episode terminations seen {dones_total}")
    say(f"  terrain levels after the run (curriculum active): mean {terrain.terrain_levels.float().mean().item():.2f}")
    say("done")
    genv.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
