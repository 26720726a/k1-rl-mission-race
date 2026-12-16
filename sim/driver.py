"""Driver plug-in: ``make_driver(course, env_id)`` -> teleop + auto dribble.

  teleop  velocity comes from the skill GUI (practice KeyboardInput semantics:
          normalised -1..1 in 0.1 steps, scaled to the active skill's ranges).
          The GUI "자동 드리블" button hands the command to DribbleTask.
  auto    unattended driving for headless statistics: the course reference
          follower (k1_course.CourseFollower) with its ball tasks replaced by
          DribbleTask, plus walking-skill selection by course section.

NEW CODE: the practice map has no auto dribble and no automatic skill selection,
so neither is a port.  The dribble reads the ball only from
``CourseState.ball_x / ball_y``; the goal position comes from ``CourseCfg``.

Mode: ``run_port.py`` sets it; otherwise env var K1_PORT_DRIVER (default auto).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import practice  # noqa: E402
from port_state import PORT  # noqa: E402
from k1_course import CourseFollower  # noqa: E402

# DribbleTask tuning (metres, m/s, rad/s)
BEHIND = 0.50  # staging point behind the ball
SIDE = 0.60  # side step used to get around the ball
V_MIN = 0.12  # follower.PoseTask: the walking policy ignores tiny commands
V_APPROACH = 0.35
V_PUSH = 0.45
WALL_MARGIN = 0.30
TIMEOUT = 90.0


def _wrap(a: float) -> float:
  return math.atan2(math.sin(a), math.cos(a))


class DribbleTask:
  """Walk behind the ball (as seen from the goal), face the goal, push.

  Same interface as the follower's tasks: ``command(state)`` returns
  (vx, vy, wz), or None when finished (goal or time-out).
  """

  def __init__(self, course, timeout: float = TIMEOUT):
    self.c, self.timeout = course, timeout
    self.goal = np.array([course.goal_centre_x, course.top_y1 + 0.3])
    self.reset()

  def reset(self) -> None:
    self.phase = "approach"
    self.t0: float | None = None
    self.result = ""

  def relocalize(self) -> None:
    self.phase = "approach"

  def _clamp(self, p):
    c, m = self.c, WALL_MARGIN
    return np.array([min(max(p[0], -c.half_w + m), c.L + c.half_w - m),
                     min(max(p[1], c.top_y0 + m), c.top_y1 - m)])

  def _goto(self, s, target, face: float | None):
    """Far: turn toward the target and walk; near: holonomic, facing ``face``."""
    d = target - np.array([s.x, s.y])
    dist = float(np.linalg.norm(d))
    far = dist > 0.45
    yaw_ref = math.atan2(d[1], d[0]) if (far or face is None) else face
    eyaw = _wrap(yaw_ref - s.yaw)
    wz = float(np.clip(2.0 * eyaw, -1.0, 1.0))
    if abs(eyaw) > (0.6 if far else 0.35):
      return 0.0, 0.0, wz
    c, sn = math.cos(s.yaw), math.sin(s.yaw)
    ex, ey = c * d[0] + sn * d[1], -sn * d[0] + c * d[1]
    vx = float(np.clip(1.5 * ex, -0.25, V_APPROACH))
    vy = 0.0 if far else float(np.clip(1.5 * ey, -0.25, 0.25))
    if abs(vx) > 1e-3 and abs(vx) < V_MIN and abs(ex) > 0.05:
      vx = math.copysign(V_MIN, vx)
    if abs(vy) > 1e-3 and abs(vy) < V_MIN and abs(ey) > 0.05:
      vy = math.copysign(V_MIN, vy)
    return vx, vy, wz

  def command(self, s):
    if self.t0 is None or s.t < self.t0:
      self.t0 = s.t
    ball = np.array([s.ball_x, s.ball_y])
    if self.c.ball_scored(*ball):
      self.result = "goal"
      return None
    if s.t - self.t0 > self.timeout:
      self.result = "timeout"
      return None
    pos = np.array([s.x, s.y])
    aim = self.goal - ball
    d = aim / max(float(np.linalg.norm(aim)), 1e-6)  # ball -> goal
    n = np.array([-d[1], d[0]])
    rel = pos - ball
    along, off = float(rel @ d), float(d[0] * rel[1] - d[1] * rel[0])  # off > 0: left of the line
    face = math.atan2(d[1], d[0])
    eyaw = _wrap(face - s.yaw)

    if self.phase == "push":
      if along > -0.12 or abs(off) > 0.30 or float(np.linalg.norm(rel)) > 1.1:
        self.phase = "approach"
      elif s.y > self.c.top_y1 - 0.55:  # close to the goal wall: stop and re-aim
        self.phase = "approach"
      else:
        vy = float(np.clip(-1.0 * off, -0.2, 0.2))
        return V_PUSH, vy, float(np.clip(2.0 * eyaw, -1.0, 1.0))

    stage = self._clamp(ball - d * BEHIND)
    if along > -0.30 and float(np.linalg.norm(rel)) < 0.95:  # beside / past the ball: go round
      side = 1.0 if off >= 0 else -1.0
      way = self._clamp(ball + n * side * SIDE - d * 0.35)
      if float(np.linalg.norm(way - ball)) < 0.4:  # a wall is in the way: other side
        way = self._clamp(ball - n * side * SIDE - d * 0.35)
      return self._goto(s, way, face)
    if float(np.linalg.norm(stage - pos)) < 0.14 and abs(eyaw) < 0.15:
      self.phase = "push"
      return V_PUSH, 0.0, float(np.clip(2.0 * eyaw, -1.0, 1.0))
    if float(np.linalg.norm(stage - pos)) < 0.14:
      return 0.0, 0.0, float(np.clip(2.0 * eyaw, -1.0, 1.0))
    return self._goto(s, stage, face)


class PortDriver:
  def __init__(self, course, env_id: int):
    self.c, self.env_id = course, env_id
    self.mode = PORT.driver_mode or os.environ.get("K1_PORT_DRIVER", "auto")
    if self.mode not in ("teleop", "auto"):
      raise ValueError(f"driver mode must be teleop or auto, got {self.mode!r}")
    self.dribble = DribbleTask(course)
    self.follower = None
    if self.mode == "auto":
      self.follower = CourseFollower(course)
      # replace the follower's line-up + push tasks by the dribble
      self.follower.tasks[1:4] = [DribbleTask(course)]
    self._auto_skill: str | None = None

  # -- hooks called by CourseController -------------------------------------
  def reset(self) -> None:
    with PORT.lock:
      PORT.restarted.add(self.env_id)
      if self.env_id == 0:
        PORT.stop()
    self.dribble.reset()
    self._auto_skill = None
    if self.follower is not None:
      self.follower.reset()

  def on_respawn(self) -> None:
    with PORT.lock:
      PORT.respawned.add(self.env_id)
      if self.env_id == 0:
        PORT.norm = [0.0, 0.0, 0.0]
    self.dribble.relocalize()
    self._auto_skill = None
    if self.follower is not None:
      self.follower.on_respawn()

  # -- command ----------------------------------------------------------------
  def section_skill(self, x: float, y: float) -> str:
    """Walking skill by course section (auto mode only; new, tunable)."""
    c, w = self.c, self.c.half_w + 0.3
    if abs(y) <= w and c.rough_x0 - 0.4 <= x <= c.rough_x1 + 0.3:
      return practice.ROUGH
    if abs(x - c.L) <= w and c.stairs_y0 - 0.5 <= y <= c.stairs_y1 + 0.5:
      return practice.STAIRS
    h = c.low_hurdle_positions
    if abs(x) <= w and min(h) - 0.5 <= y <= max(h) + 0.6:
      return practice.STAIRS
    return practice.FLAT

  def _clip(self, cmd, skill_name: str):
    sk = PORT.available.get(skill_name)
    r = sk.ranges if sk else None
    if not r:
      return cmd if sk is None else (0.0, 0.0, 0.0)
    return tuple(float(np.clip(cmd[k], *r[a])) for k, a in
                 enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z")))

  def command(self, state):
    i = self.env_id
    if self.mode == "auto":
      want = self.section_skill(state.x, state.y)
      if want not in PORT.available and PORT.available:
        want = practice.FLAT
      if want != self._auto_skill:
        self._auto_skill = want
        PORT.request_skill(want, i, from_user=False)
      cmd = self.follower.command(state)
      task = self.follower.tasks[min(self.follower.k, len(self.follower.tasks) - 1)]
      PORT.drive_label[i] = "auto:dribble" if isinstance(task, DribbleTask) else "auto:follow"
      return self._clip(cmd, want)

    if i != 0:
      return 0.0, 0.0, 0.0
    with PORT.lock:
      dribbling, norm = PORT.dribble_on, list(PORT.norm)
    skill = PORT.current_skill(i)
    if dribbling:
      cmd = self.dribble.command(state)
      if cmd is not None:
        PORT.drive_label[i] = f"dribble:{self.dribble.phase}"
        return self._clip(cmd, skill)
      PORT.set_notice(f"자동 드리블 종료: {self.dribble.result}")
      print(f"[port] auto dribble finished: {self.dribble.result}")
      PORT.stop()
      self.dribble.reset()
      return 0.0, 0.0, 0.0
    self.dribble.reset()
    PORT.drive_label[i] = "teleop"
    sk = PORT.available.get(skill)
    if sk is None or not sk.ranges:
      return 0.0, 0.0, 0.0
    return tuple(float(practice.scale_unit_to_axis(norm[k], sk.ranges[a])) for k, a in
                 enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z")))


def make_driver(course, env_id):
  return PortDriver(course, env_id)
