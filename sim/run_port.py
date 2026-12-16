"""Run the official K1 course with the practice-map skills.

Same flow as the repository's ``scripts/run_course.py`` (env config, referee,
CourseController, viewer / headless loop, CSV), with this port's policy, driver,
GUI and viewer keys plugged in.  The course is always the default CourseCfg().

  source "$KW_RL_ROOT/activate.sh"
  python <repo>/sim/run_port.py --teleop --stage 1
  python <repo>/sim/run_port.py --teleop
  python <repo>/sim/run_port.py                             # auto driver, viewer
  python <repo>/sim/run_port.py --no-viewer --runs 8 --fall respawn

Viewer keys: R respawn, Enter new run, Space pause, -/= speed (course viewer) and
PageUp / PageDown previous / next walking mode, End auto dribble on/off (teleop).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import k1_course  # noqa: E402
from k1_course import (  # noqa: E402
  CourseCfg, CourseController, Referee, RefereeCfg, make_course_env_cfg, summarize,
)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg  # noqa: E402

import driver as port_driver  # noqa: E402
import practice  # noqa: E402
import skill_switch  # noqa: E402
from port_state import PORT  # noqa: E402

# the repository's mission/ directory (where logs/course_runs.csv lives)
MISSION_ROOT = Path(k1_course.__file__).resolve().parents[2]
KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_END = 266, 267, 269


def viewer_keys(keycode: int) -> None:
  """Runs on the viewer thread: only touches PORT (thread safe)."""
  if keycode in (KEY_PAGE_UP, KEY_PAGE_DOWN):
    walk = [n for n in practice.BOXES[0][1] if n in PORT.available]
    cur = PORT.walk.get(0, practice.FLAT)
    step = -1 if keycode == KEY_PAGE_UP else 1
    PORT.request_skill(walk[(walk.index(cur) + step) % len(walk)] if cur in walk else walk[0])
  elif keycode == KEY_END and PORT.driver_mode == "teleop":
    PORT.set_dribble(not PORT.dribble_on)


def hud(env_idx: int) -> list[tuple[str, str]]:
  snap = PORT.snapshot(env_idx)
  skill = PORT.available.get(snap["skill"])
  walk = PORT.available.get(PORT.walk.get(env_idx, ""))
  vx, vy, wz = snap["command"]
  return [
    ("Skill", f"{skill.code} {skill.name}" if skill else "-"),
    ("Walk mode", walk.name if walk else "-"),
    ("Drive", snap["label"] or "-"),
    ("Cmd", f"{vx:+.2f} {vy:+.2f} {wz:+.2f}"),
    ("Gains", snap["gains"]),
  ]


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  g = p.add_argument_group("port")
  g.add_argument("--teleop", action="store_true", help="drive with the skill GUI (default: auto driver)")
  g.add_argument("--stage", choices=tuple(practice.STAGES), default="3",
                 help="skills to load: 1 flat, 2 +rough/stairs, 3 +get-up/kick/jump")
  g.add_argument("--gains", choices=skill_switch.GAIN_MODES, default=None,
                 help="PD gain handling (see skill_switch.py; default: $K1_PORT_GAINS or compensate)")
  g.add_argument("--no-gui", action="store_true", help="do not open the skill window")
  g.add_argument("--getup-auto-return", action="store_true",
                 help="switch to flat once upright (not in the practice map)")
  g = p.add_argument_group("run (same meaning as scripts/run_course.py)")
  g.add_argument("--no-viewer", action="store_true", help="headless runs + statistics")
  g.add_argument("--runs", type=int, default=8)
  g.add_argument("--fall", choices=("respawn", "dnf"), default=None)
  g.add_argument("--auto-respawn", type=float, default=None, metavar="SEC")
  g.add_argument("--spawn-noise", type=float, default=None)
  g.add_argument("--max-lap-time", type=float, default=600.0)
  g.add_argument("--csv", type=Path, default=MISSION_ROOT / "logs/course_runs.csv")
  g.add_argument("--quiet", action="store_true")
  g.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  a = p.parse_args()
  sys.stdout.reconfigure(line_buffering=True)

  course = CourseCfg()
  headless = a.no_viewer
  if a.teleop and headless:
    sys.exit("--teleop needs the viewer")
  if a.teleop and a.no_gui:
    sys.exit("--teleop drives through the GUI; remove --no-gui")
  if not headless and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    sys.exit("No display found. Use --no-viewer, or run from the desktop session.")
  num_envs = a.runs if headless else 1
  fall_mode = a.fall or ("dnf" if headless else "respawn")
  auto_respawn = a.auto_respawn
  if headless and fall_mode == "respawn" and auto_respawn is None:
    auto_respawn = 1.0
  noise = a.spawn_noise if a.spawn_noise is not None else (0.05 if headless else 0.0)

  PORT.driver_mode = "teleop" if a.teleop else "auto"
  PORT.stage, PORT.gains, PORT.getup_auto_return = a.stage, a.gains, a.getup_auto_return

  env_cfg = make_course_env_cfg(course, num_envs=num_envs, spawn_noise=noise,
                                terminate_on_fall=(fall_mode == "dnf"))
  env = ManagerBasedRlEnv(cfg=env_cfg, device=a.device)
  env = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(k1_course.POLICY_TASK_ID).clip_actions)

  policy = skill_switch.make_policy(env, a.device)

  mode = "teleop" if a.teleop else "custom"
  meta = dict(mode=mode, policy=f"port-s{a.stage}-{policy.gains}", L=round(course.L, 3),
              low_hurdle_h=course.low_hurdle_height, high_hurdle_h=course.high_hurdle_height)
  referee = Referee(env, course, RefereeCfg(
    fall_mode=fall_mode, auto_respawn_delay=auto_respawn, max_lap_time=a.max_lap_time,
    stuck_timeout=40.0 if headless else None, one_shot=headless,
  ), csv_path=a.csv, meta=meta, verbose=not a.quiet)
  PORT.on_respawn_key = referee.request_respawn

  drivers = [port_driver.make_driver(course, i) for i in range(num_envs)]
  ctrl = CourseController(env, policy, referee, drivers)
  print(f"[course] L={course.L:.2f} m  low hurdle={course.low_hurdle_height} m  "
        f"high hurdle={course.high_hurdle_height} m  step={course.step_height} m")
  print(f"[course] driver={mode}  policy={meta['policy']}  envs={num_envs}  fall={fall_mode}  csv={a.csv}")

  if not headless:
    from k1_course.viewer import CourseViewer

    window = None
    if not a.no_gui:
      from gui import SkillGUI

      window = SkillGUI()
      window.start_window()
    try:
      CourseViewer(env, ctrl, referee, extra_hud=hud, key_callback=viewer_keys).run()
    finally:
      if window is not None:
        window.close()
      referee.finalize()
      print(summarize(referee.results))
    return

  obs = env.get_observations()
  limit_steps = int((a.max_lap_time + 120.0) / env.unwrapped.step_dt)
  tic = time.time()
  with torch.inference_mode():
    for step in range(limit_steps):
      obs, _, _, _ = env.step(ctrl(obs))
      if referee.all_done:
        break
      if step % 1500 == 0 and step:
        print(f"[course] sim {step * env.unwrapped.step_dt:6.0f}s  done {sum(referee.retired)}/{num_envs}  "
              f"wall {time.time() - tic:5.0f}s")
  referee.finalize()
  print("\n=== course summary ===")
  print(summarize(referee.results))


if __name__ == "__main__":
  main()
