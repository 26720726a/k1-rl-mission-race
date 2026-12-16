"""기상 태스크 리셋 자세 점검 (새 파일). 사용:
  ./third_party/IsaacLab/isaaclab.sh -p scripts/tools/getup_check_reset.py --headless --num_envs 512
"""
import argparse
from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(); ap.add_argument("--num_envs", type=int, default=512)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args(); app = AppLauncher(args).app

import gymnasium as gym, torch
import cyclo_lab.manager_based  # noqa: F401  (태스크 등록)
from isaaclab_tasks.utils import parse_env_cfg

cfg = parse_env_cfg("Cyclo-Getup-K1-Rev1-v0", device="cuda:0", num_envs=args.num_envs)
env = gym.make("Cyclo-Getup-K1-Rev1-v0", cfg=cfg)
obs, _ = env.reset()
u = env.unwrapped; a = u.scene["robot"]
print("policy obs shape:", tuple(obs["policy"].shape))
print("terminations:", u.termination_manager.active_terms)
print("velocity cmd abs max:", u.command_manager.get_command("base_velocity").abs().max().item())

def stats(tag):
    h = a.data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]
    up = 0.5 * (1 - a.data.projected_gravity_b[:, 2])
    q = lambda t: [round(x, 3) for x in torch.quantile(t, torch.tensor([0., .1, .5, .9, 1.], device=t.device)).tolist()]
    print(f"[{tag}] height q(0,10,50,90,100%)={q(h)}  upright={q(up)}")
    return h, up

stats("reset 직후")
zero = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
for i in range(1, 101):                       # 2초: 낙하 후 정착 (정책 없음, 기본자세 목표)
    obs, *_ = env.step(zero)
    if i in (25, 100):
        h, up = stats(f"{i*0.02:.1f}s 후")
low = (h < 0.3).float().mean().item()
print(f"2초 후 골반 높이<0.3m 비율={low:.2f} (누움/엎드림/앉음 계열), upright<0.3(뒤집힘)={((up<0.3).float().mean().item()):.2f}, upright 0.3~0.7(옆/기울임)={(((up>=0.3)&(up<0.7)).float().mean().item()):.2f}, upright>=0.7={((up>=0.7).float().mean().item()):.2f}")
env.close(); app.close()
