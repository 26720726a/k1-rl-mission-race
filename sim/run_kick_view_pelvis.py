"""run_kick_view.py with the kick start defined by the PELVIS, and the pelvis yaw alignment.

  source "$KW_RL_ROOT/activate.sh"
  python <repo>/sim/run_kick_view_pelvis.py
  python <repo>/sim/run_kick_view_pelvis.py --x 0.983 --y 9.451 --heading 91.75

Differences from run_kick_view.py (which is not changed):
  * the default start puts the robot pelvis, relative to the ball and the ball -> goal
    direction, where the pelvis of training reference frame 0 is (computed here from the
    motion NPZ).  The old default matched the right ankle and left the pelvis 8.6 cm back
    and 1.3 cm left of the training pose.
  * MimicKickCMURight aligns the reference pelvis yaw to the robot pelvis yaw
    (kick_align.py)
  * the HUD shows the ball from the pelvis

The start is where the course reset puts the robot; the walking skill moves it slightly
before the kick is pressed.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from repo_paths import MOTIONS  # noqa: E402

CLIP = "cmu_kick_right_74_06_e154_k34"
NPZ_PATH = MOTIONS / f"{CLIP}.npz"
# training ball and goal point (env frame of the NPZ),
# cyclo_lab .../k1_rev1/kick_cmu/kick_cmu_env_cfg.py BALL_POSITION / GOAL_POSITION
BALL_TRAIN = (-0.2578, -0.6345)
GOAL_TRAIN = (-0.1543, -2.1109)


def training_pelvis_relation() -> tuple[float, float, float]:
  """(ball ahead of the pelvis, right of it [m], pelvis yaw - kick direction [rad]) at reference frame 0."""
  z = np.load(NPZ_PATH)
  pos = z["body_pos_w"][0, 0]  # body 0 = pelvis
  w, x, y, q = (float(v) for v in z["body_quat_w"][0, 0])
  yaw = math.atan2(2.0 * (w * q + x * y), 1.0 - 2.0 * (y * y + q * q))
  dx, dy = BALL_TRAIN[0] - float(pos[0]), BALL_TRAIN[1] - float(pos[1])
  ahead = dx * math.cos(yaw) + dy * math.sin(yaw)
  right = dx * math.sin(yaw) - dy * math.cos(yaw)
  kick = math.atan2(GOAL_TRAIN[1] - BALL_TRAIN[1], GOAL_TRAIN[0] - BALL_TRAIN[0])
  turn = math.atan2(math.sin(yaw - kick), math.cos(yaw - kick))
  return ahead, right, turn


def course_start(course=None) -> tuple[float, float, float]:
  """(x, y, heading deg) of the pelvis on the course that reproduces the training relation."""
  if course is None:
    from k1_course import CourseCfg

    course = CourseCfg()
  ahead, right, turn = training_pelvis_relation()
  bx, by = course.ball_pos[:2]
  goal_direction = math.atan2(course.top_y1 + course.wall_thickness / 2 - by, course.goal_centre_x - bx)
  h = goal_direction + turn
  x = bx - ahead * math.cos(h) - right * math.sin(h)
  y = by - ahead * math.sin(h) + right * math.cos(h)
  return x, y, math.degrees(h)


def main():
  import torch

  import kick_align
  import practice
  import run_kick_view as kv
  import run_port
  from port_state import PORT

  x0, y0, h0 = course_start()
  ahead0, right0, turn0 = training_pelvis_relation()
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--x", type=float, default=x0, help="pelvis x (default %(default).4f)")
  p.add_argument("--y", type=float, default=y0, help="pelvis y (default %(default).4f)")
  p.add_argument("--heading", type=float, default=h0, help="degrees, north = 90 (default %(default).3f)")
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  a = p.parse_args()
  sys.stdout.reconfigure(line_buffering=True)
  if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    sys.exit("No display found. Run from the desktop session.")

  kick_align.install()
  env, policy, referee, ctrl = kv.build(a.device, a.x, a.y, a.heading)
  print(f"[view] {kv.BANNER}: pelvis start x={a.x:.4f}, y={a.y:.4f}, heading {a.heading:.3f} deg; no CSV")
  print(f"[view] training: ball {ahead0:+.3f} ahead, {right0:+.3f} right of the pelvis, "
        f"pelvis yaw - kick direction {math.degrees(turn0):+.2f} deg")
  print(f"[view] code {practice.KICK_R_CODE} runs {practice.KICK_R}; Enter = robot and ball back "
        "to the kick start; R = course respawn (not the kick start)")

  def hud(env_idx: int) -> list[tuple[str, str]]:
    # ASCII only: the MuJoCo overlay font cannot draw Korean.
    u = env.unwrapped
    d = u.scene["robot"].data
    origin = u.scene.env_origins[0]
    pelvis = (d.root_link_pos_w[0] - origin).tolist()
    ball = (u.scene["ball"].data.root_link_pos_w[0] - origin).tolist()
    yaw = float(d.heading_w[0])
    dx, dy = ball[0] - pelvis[0], ball[1] - pelvis[1]
    ahead = dx * math.cos(yaw) + dy * math.sin(yaw)
    right = dx * math.sin(yaw) - dy * math.cos(yaw)
    goal = math.atan2(policy.goal_centre[1] - ball[1], policy.goal_centre[0] - ball[0])
    turn = math.degrees(math.atan2(math.sin(yaw - goal), math.cos(yaw - goal)))
    return [("VIEW ONLY", "(not a record)"),
            ("Ball from pelvis", f"{ahead:+.3f} {right:+.3f} (train {ahead0:+.3f} {right0:+.3f})"),
            ("Heading-goal", f"{turn:+.1f} deg (train {math.degrees(turn0):+.1f})"),
            *run_port.hud(env_idx)]

  from gui import SkillGUI
  from k1_course.viewer import CourseViewer

  window = SkillGUI()
  window.start_window()
  PORT.set_notice(kv.BANNER)
  try:
    CourseViewer(env, ctrl, referee, extra_hud=hud, key_callback=run_port.viewer_keys).run()
  except KeyboardInterrupt:
    print("[view] interrupted")
  finally:
    window.close()


if __name__ == "__main__":
  main()
