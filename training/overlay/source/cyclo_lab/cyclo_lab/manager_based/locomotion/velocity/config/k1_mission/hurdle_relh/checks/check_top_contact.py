"""#28 hurdle_top_contact 검증 a(평지 0열) · b(레벨 8 고정 기준선).

컨테이너 /workspace/cyclo_lab 에서:
  ${ISAACLAB_PATH}/isaaclab.sh -p <이 파일> --checkpoint <model_35000.pt> --headless

조건은 ``eval_hurdle.py`` 와 같다: Play cfg(랜덤화·관측 노이즈·푸시 끔), 리셋 속도 0, 관절 리셋 배율 1,
타일 중앙 ±0.5 m, +x 방향·heading 0, vx 고정, 20 s, 레벨 고정(커리큘럼 끔), 첫 에피소드만 집계.
  flat    : 모든 env 를 0열(평지)에
  hurdles : env 를 1~9열에 고르게

``% step`` = 살아 있는 env step 중 보상 원값 > 0 (발 하나 이상) 인 비율.
"own" = 골반이 시작 타일 중앙에서 4 m 이내(=고정한 레벨의 타일 안)인 step 만.
참고값(보상에는 쓰지 않음):
  ray 대조   : 레이 g 와, 발 링크 원점 xy 의 링 형상으로 계산한 지면 높이의 차
  geom top   : 접촉(history, 1 N) ∧ 발바닥 충돌 구(URDF 9개) 하나 이상이 링 xy 위 ∧ 구 바닥이 링 윗면 ±2 cm

파일을 쓰지 않는다. 결과는 ``[top]`` 줄, env 별 표는 ``[csv]`` 줄로 낸다.
"""

import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--level", type=int, default=8)
parser.add_argument("--vx", type=float, nargs="+", default=[0.3, 0.4, 0.5])
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import hashlib  # noqa: E402
import importlib.metadata as metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import omni.usd  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab.utils.math import quat_apply  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import cyclo_lab  # noqa: F401, E402
from cyclo_lab.manager_based.locomotion.velocity.config.k1_mission.hurdle_relh import terrains as T  # noqa: E402

TASK = "Cyclo-Mission-Hurdle-RelH-K1-Rev1-Play-v0"
FALL_Z, FALL_TILT = 0.45, 70.0
TERM = "hurdle_top_contact"
# k1.urdf 의 *_ankle_roll_link 충돌 구 (좌우 동일), 반지름 0.005
SOLE = [(-0.047, 0.025, -0.06), (-0.047, -0.025, -0.06), (0.05, 0.038, -0.06), (0.05, -0.038, -0.06),
        (0.112, 0.027, -0.06), (0.122, 0.015, -0.05), (0.125, 0.0, -0.047), (0.122, -0.015, -0.05),
        (0.112, -0.027, -0.06)]
SOLE_R, TOP_TOL = 0.005, 0.02


def say(*a):
    print("[top]", *a, flush=True)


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

    genv = gym.make(TASK, cfg=env_cfg)
    u = genv.unwrapped
    env = RslRlVecEnvWrapper(genv, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=u.device)
    md5 = hashlib.md5(open(args.checkpoint, "rb").read()).hexdigest()[:8]
    say(f"checkpoint {args.checkpoint} md5 {md5}  envs {u.num_envs}  seed {args.seed}")

    rm = u.reward_manager
    term_cfg = rm.get_term_cfg(TERM)
    say(f"reward terms {len(rm.active_terms)}; {TERM} is #{rm.active_terms.index(TERM) + 1}; "
        f"func {term_cfg.func.__module__}.{term_cfg.func.__name__} weight {term_cfg.weight}")
    sensor = u.scene.sensors["contact_forces"]
    foot_ids = term_cfg.params["sensor_cfg"].body_ids
    foot_names = [sensor.body_names[i] for i in foot_ids]
    robot = u.scene["robot"]
    body_ids = [robot.body_names.index(nm) for nm in foot_names]
    scanners = [u.scene.sensors[f"{nm}_scanner"] for nm in foot_names]
    say(f"params threshold {term_cfg.params['threshold']} min_ground_height {term_cfg.params['min_ground_height']}  "
        f"history_length {sensor.cfg.history_length} decimation {u.cfg.decimation}")
    say(f"foot order {foot_names}; rays {[s.cfg.prim_path.rsplit('/', 1)[1] for s in scanners]}; "
        f"#17 asset bodies {rm.get_term_cfg('feet_clearance').params['asset_cfg'].body_names}")

    # ------------------------------------------------------------ tile heights from the mesh
    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    points = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/ground")):
        if prim.IsA(UsdGeom.Mesh):
            pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
            m = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            points.append(pts @ m[:3, :3] + m[3, :3])
    points = np.concatenate(points)
    terrain = u.scene.terrain
    origins = terrain.terrain_origins.cpu().numpy()
    rows, cols = origins.shape[:2]
    size = env_cfg.scene.terrain.terrain_generator.size[0]
    half = size / 2
    heights = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            expect = ((r + 0.5 - rows / 2) * size, (c + 0.5 - cols / 2) * size, 0.0)
            if np.abs(origins[r, c] - expect).max() > 1e-4:
                raise RuntimeError(f"tile origin {r},{c} {origins[r, c]} != {expect}")
            d = points - origins[r, c]
            sel = (np.abs(d[:, 0]) < half - 1e-3) & (np.abs(d[:, 1]) < half - 1e-3)
            heights[r, c] = max(0.0, float(d[sel, 2].max())) if sel.any() else 0.0
    say(f"tile top z from mesh: column 0 max over all rows {heights[:, 0].max():.4f}; level {args.level} columns 1..: "
        f"{heights[args.level, 1:].min():.4f}..{heights[args.level, 1:].max():.4f}; all origins z "
        f"{np.abs(origins[..., 2]).max():.4f}")
    h_t = torch.tensor(heights, dtype=torch.float, device=u.device)
    inner = [T.PLATFORM_WIDTH / 2, (T.PLATFORM_WIDTH + (size - T.PLATFORM_WIDTH) * 0.6) / 2]
    bands = [(inner[i], inner[i] + T.RAIL_THICKNESS_RANGE[i]) for i in range(2)]
    say(f"ring bands (square distance from tile centre) {bands}")

    def tile(xy):
        """(square distance to the tile centre, rail height of that tile; 0 outside the grid)."""
        i = torch.floor(xy[..., 0] / size + rows / 2).long()
        j = torch.floor(xy[..., 1] / size + cols / 2).long()
        inside = (i >= 0) & (i < rows) & (j >= 0) & (j < cols)
        cx = (i + 0.5 - rows / 2) * size
        cy = (j + 0.5 - cols / 2) * size
        d = torch.maximum((xy[..., 0] - cx).abs(), (xy[..., 1] - cy).abs())
        h = torch.where(inside, h_t[i.clamp(0, rows - 1), j.clamp(0, cols - 1)], torch.zeros_like(d))
        return d, h

    sole = torch.tensor(SOLE, dtype=torch.float, device=u.device)  # (9, 3)
    last = {}
    func = term_cfg.func

    def wrapped(env_, **params):
        value = func(env_, **params)
        f = sensor.data.net_forces_w_history[:, :, foot_ids, :]  # (N, T, 2, 3)
        mag = f.norm(dim=-1)
        contact = (mag > params["threshold"]).any(dim=1)
        stumble = ((f[..., :2].norm(dim=-1) > f[..., 2].abs()) & (mag > params["threshold"])).any(dim=1)
        g = torch.stack([s.data.ray_hits_w[:, 0, 2] for s in scanners], dim=1)
        pos = robot.data.body_pos_w[:, body_ids, :]  # (N, 2, 3)
        quat = robot.data.body_quat_w[:, body_ids, :]
        n = pos.shape[0]
        p = pos[:, :, None, :] + quat_apply(
            quat[:, :, None, :].expand(n, 2, 9, 4).reshape(-1, 4), sole.expand(n, 2, 9, 3).reshape(-1, 3)
        ).reshape(n, 2, 9, 3)
        d, h = tile(p[..., :2])
        on_xy = torch.zeros_like(d, dtype=torch.bool)
        for lo, hi in bands:
            on_xy |= (d >= lo - SOLE_R) & (d <= hi + SOLE_R)
        geom = contact & (on_xy & (h > 0) & ((p[..., 2] - SOLE_R - h).abs() <= TOP_TOL)).any(dim=-1)
        da, ha = tile(pos[..., :2])
        ga = torch.zeros_like(ha)
        edge = torch.zeros_like(ha, dtype=torch.bool)
        for lo, hi in bands:
            ga = torch.where((da >= lo) & (da <= hi), ha, ga)
            edge |= ((da - lo).abs() < 0.002) | ((da - hi).abs() < 0.002)
        mine = contact & torch.isfinite(g) & (g > params["min_ground_height"])  # independent recomputation
        last.update(value=value.detach().clone(), contact=contact, stumble=stumble, g=g.clone(), geom=geom,
                    mine=mine, ray_bad=((g - ga).abs() > 0.005) & ~edge, ray_checked=~edge)
        return value

    term_cfg.func = wrapped

    n, dt = u.num_envs, u.step_dt
    steps = int(round(args.seconds / dt))
    csv_head = ("tiles,level,col,vx,env,alive_steps,top_steps,top_any,top_pct,own_steps,own_top_steps,own_top_any,"
                "first_top_t,left_top_steps,right_top_steps,geom_steps,geom_any,fell,fall_t")
    print("[csv]", csv_head, flush=True)
    with torch.inference_mode():
        for tiles in ("flat", "hurdles"):
            for vx in args.vx:
                u.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x = (vx, vx)
                terrain.terrain_levels[:] = args.level
                terrain.terrain_types[:] = 1 + torch.arange(n, device=u.device) % (cols - 1)
                if tiles == "flat":
                    terrain.terrain_types[:] = 0
                terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
                col = terrain.terrain_types.clone()
                obs, _ = env.reset()
                policy_nn = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor_critic
                policy_nn.reset(torch.ones(n, dtype=torch.long, device=u.device))
                alive = torch.ones(n, dtype=torch.bool, device=u.device)
                own_now = torch.ones(n, dtype=torch.bool, device=u.device)
                zero = lambda: torch.zeros(n, device=u.device)  # noqa: E731
                c = {k: zero() for k in ("alive", "top", "own", "own_top", "geom", "own_geom", "raw", "own_raw")}
                feet_top = torch.zeros((n, 2), device=u.device)
                first_t = torch.full((n,), float("inf"), device=u.device)
                fall_t = torch.full((n,), float("inf"), device=u.device)
                s = dict(foot_steps=0, contact=0, top_feet=0, top_stumble=0, geom_feet=0, both=0, reward_only=0,
                         geom_only=0, ray_bad=0, ray_checked=0, mismatch=0)
                g_min, g_max = float("inf"), float("-inf")
                g_top = []
                for k in range(steps):
                    obs, _, dones, _ = env.step(policy(obs))
                    t = (k + 1) * dt
                    v = last["value"]
                    hit = alive & (v > 0)
                    geo = alive & last["geom"].any(dim=1)
                    c["alive"] += alive.float()
                    c["top"] += hit.float()
                    c["raw"] += v * alive
                    c["geom"] += geo.float()
                    own = alive & own_now
                    c["own"] += own.float()
                    c["own_top"] += (own & (v > 0)).float()
                    c["own_raw"] += v * own
                    c["own_geom"] += (own & geo).float()
                    am = alive[:, None]
                    feet_top += (last["mine"] & am).float()
                    first_t = torch.where(hit & torch.isinf(first_t), torch.full_like(first_t, t), first_t)
                    mine, g_ = last["mine"] & am, last["geom"] & am
                    s["foot_steps"] += int(alive.sum()) * 2
                    s["contact"] += int((last["contact"] & am).sum())
                    s["top_feet"] += int(mine.sum())
                    s["top_stumble"] += int((mine & last["stumble"]).sum())
                    s["geom_feet"] += int(g_.sum())
                    s["both"] += int((mine & g_).sum())
                    s["reward_only"] += int((mine & ~g_).sum())
                    s["geom_only"] += int((g_ & ~mine).sum())
                    s["ray_bad"] += int((last["ray_bad"] & am).sum())
                    s["ray_checked"] += int((last["ray_checked"] & am).sum())
                    s["mismatch"] += int((alive & (v != last["mine"].float().sum(dim=1))).sum())
                    ga = last["g"][alive]
                    ga = ga[torch.isfinite(ga)]
                    if ga.numel():
                        g_min, g_max = min(g_min, float(ga.min())), max(g_max, float(ga.max()))
                    if mine.any():
                        g_top.append(last["g"][mine])

                    done = dones.bool()
                    bc = u.termination_manager.get_term("base_contact")
                    fall_t = torch.where(alive & bc & torch.isinf(fall_t), torch.full_like(fall_t, t), fall_t)
                    live = alive & ~done  # state of a finished env belongs to its next episode
                    o = u.scene.env_origins
                    d_root = (robot.data.root_pos_w[:, :2] - o[:, :2]).abs().amax(dim=-1)
                    z = robot.data.root_pos_w[:, 2] - o[:, 2]
                    tilt = -robot.data.projected_gravity_b[:, 2]
                    ref_fall = live & ((z < FALL_Z) | (tilt < math.cos(math.radians(FALL_TILT))))
                    fall_t = torch.where(ref_fall & torch.isinf(fall_t), torch.full_like(fall_t, t), fall_t)
                    own_now &= ~(live & (d_root >= half))  # once out of the start tile, stays out
                    alive = live
                    if not alive.any():
                        break

                tot = {k: float(x.sum()) for k, x in c.items()}
                gt = torch.cat(g_top) if g_top else torch.zeros(0)
                name = f"{tiles} level {args.level} vx {vx}"
                say(f"== {name}")
                say(f"  RESULT {tiles} vx {vx}: top {100 * tot['top'] / tot['alive']:.3f} % step "
                    f"({int(tot['top'])}/{int(tot['alive'])}), raw mean {tot['raw'] / tot['alive']:.5f}, weighted mean "
                    f"{term_cfg.weight * tot['raw'] / tot['alive']:.5f}, envs with any {int((c['top'] > 0).sum())}/{n}")
                say(f"  own tile only: top {100 * tot['own_top'] / max(tot['own'], 1):.3f} % step "
                    f"({int(tot['own_top'])}/{int(tot['own'])}), raw mean {tot['own_raw'] / max(tot['own'], 1):.5f}, "
                    f"envs with any {int((c['own_top'] > 0).sum())}/{n}")
                say(f"  fell {int(torch.isfinite(fall_t).sum())}/{n}   foot contact "
                    f"{100 * s['contact'] / s['foot_steps']:.2f} % of foot steps   ray g min {g_min:.4f} max {g_max:.4f}")
                if gt.numel():
                    say(f"  ray g on counted foot steps: min {gt.min().item():.4f} max {gt.max().item():.4f}; "
                        f"horizontal-force dominant (stumble condition) {s['top_stumble']}/{s['top_feet']}")
                say(f"  reward != recomputation: {s['mismatch']} env steps   ray vs ring geometry differs > 5 mm: "
                    f"{s['ray_bad']}/{s['ray_checked']} foot steps")
                say(f"  reference geom top: {100 * tot['geom'] / tot['alive']:.3f} % step (own "
                    f"{100 * tot['own_geom'] / max(tot['own'], 1):.3f} %), envs {int((c['geom'] > 0).sum())}/{n}; foot "
                    f"steps reward {s['top_feet']} geom {s['geom_feet']} both {s['both']} reward-only "
                    f"{s['reward_only']} geom-only {s['geom_only']}")
                for i in range(n):
                    a = int(c["alive"][i])
                    print("[csv]", ",".join(str(x) for x in (
                        tiles, args.level, int(col[i]), vx, i, a, int(c["top"][i]), int(c["top"][i] > 0),
                        f"{100 * float(c['top'][i]) / max(a, 1):.3f}", int(c["own"][i]), int(c["own_top"][i]),
                        int(c["own_top"][i] > 0), f"{float(first_t[i]):.2f}", int(feet_top[i, 0]), int(feet_top[i, 1]),
                        int(c["geom"][i]), int(c["geom"][i] > 0), int(torch.isfinite(fall_t[i])),
                        f"{float(fall_t[i]):.2f}")), flush=True)
    say("done")
    genv.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
