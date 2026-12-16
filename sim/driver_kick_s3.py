"""Auto driver that walks the course, lines up behind the ball, calls selector 203 and walks on.

New code (the port's auto driver pushes the ball by dribbling and never calls a kick).  Built on
driver.PortDriver in "auto" mode: the official follower's route, the per-section walking skill and
the command clipping are the existing ones.  Only the three ball tasks are replaced by KickTask,
and the way back (route_b) starts from where the robot stands after the kick.

KickTask
  stage   walk to a point behind the kick pose and face the kick heading
  settle  stand until still, then judge the pose (training axes)
  burst   one short correction command, then settle again
  kick    selector 203 requested; wait until the policy has left the kick skill
  after   stand for AFTER_S, then hand back to the follower
The kick pose is the pelvis pose of training reference frame 0 relative to the CURRENT ball and the
ball -> goal direction (the same relation run_kick_view_pelvis.py uses at the ball spawn).  If it is
not reached within ALIGN_TIMEOUT the kick is called from where the robot stands (flag "timeout");
the referee counts a run as stuck after 40 s without 0.5 m of movement.

Burst commands follow the measured response of the flat skill (reports/20261129_kick_align.md 5.3):
small commands do not move the robot, a lone right side step is unreliable.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import driver as port_driver  # noqa: E402
import practice  # noqa: E402
import run_kick_view_pelvis as kick_start  # noqa: E402  (training relation; nothing runs on import)
from k1_course.follower import Leg, PathTask  # noqa: E402
from port_state import PORT  # noqa: E402

DT = 0.02
# accepted pose error at the button (training axes), inside the stated +-0.10 m / +-10 deg
ACCEPT_XY = 0.07
ACCEPT_YAW = math.radians(7.0)
STAGE_BACK = 0.25  # staging point this far behind the kick pose [m]
STAGE_TOL, STAGE_YAW = 0.10, math.radians(15)
ALIGN_TIMEOUT = 25.0  # s from the start of KickTask
SETTLE_MIN, SETTLE_MAX = 0.8, 2.5  # s
SETTLE_SPEED = 0.08  # m/s, pelvis, mean over 0.2 s
AFTER_S = 1.0
# The flat skill does not reliably walk on 0.25 m/s: the last leg of the official route under the ball
# commands that, and 3 of 10 runs stood there until the referee's 40 s stuck limit (seed 0, 2026-12-02).
MIN_WALK_VX = 0.30


def _wrap(a: float) -> float:
  return math.atan2(math.sin(a), math.cos(a))


class KickTask:
  def __init__(self, course, env_id: int):
    self.c, self.env_id = course, env_id
    self.relation = kick_start.training_pelvis_relation()  # ball ahead, right, yaw - kick direction
    kick = math.atan2(kick_start.GOAL_TRAIN[1] - kick_start.BALL_TRAIN[1],
                      kick_start.GOAL_TRAIN[0] - kick_start.BALL_TRAIN[0])
    self.train_kick_dir = kick
    self.reset()

  def reset(self) -> None:
    self.phase = "stage"
    self.t0 = None
    self.history: list[tuple[float, float]] = []
    self.burst = ((0.0, 0.0, 0.0), 0.0)
    self.phase_t = 0.0
    self.bursts = 0
    self.timeout = False
    self.entry: dict | None = None  # pose at the button
    self.kick_seen = False
    self.kick_end_t: float | None = None

  def relocalize(self) -> None:
    pass

  # -- geometry -----------------------------------------------------------------
  def goal_direction(self, bx: float, by: float) -> float:
    gy = self.c.top_y1 + self.c.wall_thickness / 2
    return math.atan2(gy - by, self.c.goal_centre_x - bx)

  def target(self, bx: float, by: float) -> tuple[float, float, float]:
    """(x, y, heading) of the pelvis for the current ball."""
    ahead, right, turn = self.relation
    h = self.goal_direction(bx, by) + turn
    return (bx - ahead * math.cos(h) - right * math.sin(h),
            by - ahead * math.sin(h) + right * math.cos(h), h)

  def error_train(self, s) -> tuple[float, float, float]:
    """Pelvis pose minus the kick pose: x, y in the training axes [m], yaw [rad]."""
    tx, ty, h = self.target(s.ball_x, s.ball_y)
    turn = self.goal_direction(s.ball_x, s.ball_y) - self.train_kick_dir
    dx, dy = s.x - tx, s.y - ty
    return (dx * math.cos(turn) + dy * math.sin(turn), -dx * math.sin(turn) + dy * math.cos(turn),
            _wrap(s.yaw - h))

  # -- control --------------------------------------------------------------------
  def _go(self, phase: str, t: float) -> None:
    self.phase, self.phase_t = phase, t

  def _press(self, s) -> None:
    ex, ey, eyaw = self.error_train(s)
    self.entry = dict(t=s.t, x=s.x, y=s.y, yaw_deg=math.degrees(s.yaw), ball_x=s.ball_x, ball_y=s.ball_y,
                      rel_x=ex, rel_y=ey, dyaw_deg=math.degrees(eyaw), align_s=s.t - self.t0,
                      timeout=self.timeout, bursts=self.bursts)
    PORT.request_skill(practice.KICK_R, self.env_id, from_user=False)
    self._go("kick", s.t)

  def _choose_burst(self, s):
    tx, ty, h = self.target(s.ball_x, s.ball_y)
    c, sn = math.cos(s.yaw), math.sin(s.yaw)
    dx, dy = tx - s.x, ty - s.y
    ex, ey = c * dx + sn * dy, -sn * dx + c * dy  # + = target ahead / left
    eyaw = _wrap(h - s.yaw)
    if abs(eyaw) > math.radians(6):
      return (0.0, 0.0, math.copysign(0.6, eyaw)), 1.0 if abs(eyaw) > math.radians(25) else 0.6
    if ex < -0.05:  # past the target
      return (-0.30, 0.0, 0.0), 0.6
    if ey > 0.05:  # left
      return (0.0, 0.30, 0.0), min(0.6 + 6.0 * (ey - 0.05), 1.6)
    if ey < -0.05:  # right: needs forward room (moves about 10 cm forward)
      if ex < 0.07:
        return (-0.30, 0.0, 0.0), 0.6
      return (0.30, -0.30, 0.0), 0.6
    if ex > 0.05:
      return (0.30, 0.0, 0.0), 1.0 if ex > 0.15 else 0.7
    # inside the position band but outside the acceptance (yaw 6..7 deg or the axis rotation)
    return (0.0, 0.0, math.copysign(0.6, eyaw)), 0.4

  def command(self, s):
    if self.t0 is None:
      self.t0 = s.t
      self._go("stage", s.t)
    self.history.append((s.x, s.y))
    del self.history[:-11]
    i = self.env_id

    if self.phase == "kick":
      running = PORT.active.get(i) == practice.KICK_R
      self.kick_seen |= running
      if self.kick_seen and not running:
        self.kick_end_t = s.t
        self._go("after", s.t)
      return 0.0, 0.0, 0.0
    if self.phase == "after":
      return None if s.t - self.phase_t >= AFTER_S else (0.0, 0.0, 0.0)

    if s.t - self.t0 > ALIGN_TIMEOUT:
      self.timeout = True
      self._press(s)
      return 0.0, 0.0, 0.0

    tx, ty, h = self.target(s.ball_x, s.ball_y)
    if self.phase == "stage":
      sx, sy = tx - STAGE_BACK * math.cos(h), ty - STAGE_BACK * math.sin(h)
      dx, dy = sx - s.x, sy - s.y
      eyaw = _wrap(h - s.yaw)
      if math.hypot(dx, dy) < STAGE_TOL and abs(eyaw) < STAGE_YAW:
        self._go("settle", s.t)
        return 0.0, 0.0, 0.0
      wz = float(np.clip(2.0 * eyaw, -1.0, 1.0))
      if abs(eyaw) > 0.35:  # turn first, then translate
        return 0.0, 0.0, wz
      c, sn = math.cos(s.yaw), math.sin(s.yaw)
      ex, ey = c * dx + sn * dy, -sn * dx + c * dy
      vx = float(np.clip(1.5 * ex, -0.30, 0.35)) if abs(ex) > 0.05 else 0.0
      vy = float(np.clip(1.5 * ey, -0.30, 0.30)) if abs(ey) > 0.05 else 0.0
      vx = math.copysign(max(abs(vx), MIN_WALK_VX), vx) if vx else 0.0
      vy = math.copysign(max(abs(vy), 0.30), vy) if vy else 0.0
      return vx, vy, wz

    if self.phase == "burst":
      cmd, seconds = self.burst
      if s.t - self.phase_t < seconds:
        return cmd
      self._go("settle", s.t)
      return 0.0, 0.0, 0.0

    # settle
    still = len(self.history) == 11 and math.dist(self.history[0], self.history[-1]) / (10 * DT) < SETTLE_SPEED
    waited = s.t - self.phase_t
    if waited < SETTLE_MIN or (not still and waited < SETTLE_MAX):
      return 0.0, 0.0, 0.0
    ex, ey, eyaw = self.error_train(s)
    if still and abs(ex) <= ACCEPT_XY and abs(ey) <= ACCEPT_XY and abs(eyaw) <= ACCEPT_YAW:
      self._press(s)
      return 0.0, 0.0, 0.0
    if math.hypot(s.x - tx, s.y - ty) > 0.45:
      self._go("stage", s.t)
      return 0.0, 0.0, 0.0
    self.burst = self._choose_burst(s)
    self.bursts += 1
    self._go("burst", s.t)
    return self.burst[0]


class ReturnTask:
  """The follower's way back (west side, hurdles, stem), planned from the robot's position."""

  def __init__(self, course):
    self.c = course
    self.reset()

  def reset(self) -> None:
    self.path: PathTask | None = None

  def relocalize(self) -> None:
    if self.path is not None:
      self.path.relocalize()

  def command(self, s):
    if self.path is None:
      c = self.c
      self.path = PathTask(c, (s.x, s.y), [
        Leg(0.0, c.L, 0.5), Leg(0.0, 0.0), Leg(0.0, -c.stem_length + 0.4)])
    return self.path.command(s)


class KickDriver(port_driver.PortDriver):
  def __init__(self, course, env_id: int):
    mode, PORT.driver_mode = PORT.driver_mode, "auto"
    try:
      super().__init__(course, env_id)
    finally:
      PORT.driver_mode = mode
    self.kick = KickTask(course, env_id)
    # PortDriver: tasks = [route_a, DribbleTask, route_b]
    self.follower.tasks[1:] = [self.kick, ReturnTask(course)]

  def command(self, state):
    vx, vy, wz = super().command(state)
    c = self.follower.tasks[1].c
    # route_a near the ball (soccer side): a forward command the walking skill responds to
    if (self.follower.k == 0 and abs(state.x - c.ball_pos[0]) < 1.0 and state.y > c.top_y0
        and 0.2 <= vx < MIN_WALK_VX):
      vx = MIN_WALK_VX
    return vx, vy, wz

  def phase(self) -> str:
    k = self.follower.k
    if k == 0:
      return "route"
    if k == 1:
      return self.kick.phase
    return "return"


def make_driver(course, env_id):
  return KickDriver(course, env_id)
