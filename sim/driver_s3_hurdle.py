"""Auto driver, official course: S3 kick -> small-hurdle skill -> finish -> bonus jump (Jump130) -> bonus finish.

NEW FILE.  Built on driver_kick_s3.KickDriver (itself on driver.PortDriver / the official CourseFollower):
everything up to and including the kick is the existing code (route_a, KickTask).  What this file adds:

  KickRetry     wraps the existing KickTask.  After the kick it waits for the ball to rest; if the ball was not in the
                goal (latched, like the referee) and is still kickable, one more attempt from the ball's new position
                (--kick-retries, default 1).  Otherwise the run goes on (a lap without goal ends as "missed 3_goal").
  HurdleRoute   the official return route (west side, hurdles, stem) with 0.4 m/s in the hurdle zone, ending in front
                of the bonus hurdle.
  JumpTask      aligns in front of the bonus hurdle at the take-off distance computed from the training clip
                (jump_60_130), calls selector 205 (Jump130), then walks -y to the bonus finish.
  skill choice  the hurdle zone is walked with SkillHurdle (policy 38300) instead of SkillStairs.  Entry gate:
                inside the corridor |x| <= HZ_X_TOL and heading -y within HZ_YAW_TOL, HZ_LEAD m before the first
                hurdle (the policy was trained with the first ring 1.0-1.1 m ahead, reports/20261127_hurdle_prep.md:133).

Every decision is appended to ``driver.events`` as (t, name, dict), saved with the recording.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import driver_kick_s3 as dk  # noqa: E402
import practice  # noqa: E402
from repo_paths import MOTIONS  # noqa: E402
from k1_course.follower import Leg, PathTask  # noqa: E402
from port_state import PORT  # noqa: E402

DT = 0.02

# ---- hurdle skill entry (policy 38300) ----------------------------------------------------------------
HZ_LEAD = 1.0  # m from the first hurdle's approach face (training ring 1.0-1.1 m)
HZ_X_TOL = 0.50  # m from the corridor centre (training reset +-0.5 m of the tile centre)
HZ_YAW_TOL = math.radians(15.0)  # heading -y
HURDLE_V = 0.40  # m/s in the hurdle zone (reports/20261128_hurdle_official_port.md 9.2: center 0.3 / 0.4)

# ---- jump -----------------------------------------------------------------------------------------------
JUMP_CLIP = MOTIONS / "jump_60_130.csv"
JUMP_ACCEPT_D = 0.08  # m, take-off distance (same size as the kick position tolerance)
JUMP_ACCEPT_X = 0.10  # m from the corridor centre
JUMP_ACCEPT_YAW = math.radians(8.0)
JUMP_STAGE_BACK = 0.30
JUMP_ALIGN_TIMEOUT = 25.0  # s; the bonus clock is 40 s from the lap line (referee.py:63-64)
JUMP_AFTER_S = 0.5  # zero command after the motion (jump130_bonus_test.py --settle default)
FINISH_V = 0.40
STALL_VX = float(__import__("os").environ.get("K1_AUTO_STALL_VX", "0"))


def _wrap(a: float) -> float:
  return math.atan2(math.sin(a), math.cos(a))


def clip_takeoff_distance(thickness: float) -> float:
  """Pelvis -> hurdle approach-face distance [m] that puts the hurdle centre under the apex of the clip.

  Root path of jump_60_130 (columns 0-6: pos, quat xyzw); distance along the clip's start heading from
  frame 0 to the highest root frame, minus half the hurdle thickness.
  """
  m = np.loadtxt(JUMP_CLIP, delimiter=",")
  x, y, z, w = m[0, 3:7]
  yaw0 = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  apex = int(np.argmax(m[:, 2]))
  disp = (m[apex, 0] - m[0, 0]) * math.cos(yaw0) + (m[apex, 1] - m[0, 1]) * math.sin(yaw0)
  return float(disp - thickness / 2)


class KickRetry:
  """Existing KickTask + at most ``retries`` more kicks when the ball did not go in."""

  def __init__(self, course, env_id: int, retries: int = 1, miss_test_deg: float = 0.0):
    self.c, self.env_id, self.retries = course, env_id, retries
    self.kick = dk.KickTask(course, env_id)
    self.miss_test = math.radians(miss_test_deg)
    self.reset()

  def reset(self) -> None:
    self.kick.reset()
    self.attempts = 1
    self.entries: list[dict] = []
    self.scored_t: float | None = None
    self.scored_attempt: int | None = None
    self.waiting = False
    self.wait_t0 = 0.0
    self.rest_since: float | None = None
    self.last_ball = None
    self.events: list = []
    self.retry_reason = ""
    self._skew = self.miss_test  # test only: wrong kick heading on the first attempt
    self.kick.goal_direction = self._goal_direction

  def _goal_direction(self, bx: float, by: float) -> float:
    gy = self.c.top_y1 + self.c.wall_thickness / 2
    return math.atan2(gy - by, self.c.goal_centre_x - bx) + self._skew

  # kept for the recorder / phase labels
  @property
  def phase(self) -> str:
    return "wait_ball" if self.waiting else f"k{self.attempts}:{self.kick.phase}"

  @property
  def entry(self):
    return self.kick.entry

  @property
  def t0(self):
    return self.kick.t0

  @property
  def kick_end_t(self):
    return self.kick.kick_end_t

  @property
  def bursts(self):
    return self.kick.bursts

  def relocalize(self) -> None:
    self.kick.relocalize()

  def _kickable(self, s) -> tuple[bool, str]:
    c = self.c
    m = 0.45  # the robot needs room around the ball
    x0, x1 = -c.half_w + m, c.L + c.half_w - m
    if not (x0 <= s.ball_x <= x1):
      return False, f"ball x {s.ball_x:.2f} outside [{x0:.2f}, {x1:.2f}]"
    if not (c.top_y0 + m <= s.ball_y <= c.top_y1 - m):
      return False, f"ball y {s.ball_y:.2f} outside [{c.top_y0 + m:.2f}, {c.top_y1 - m:.2f}]"
    # the training clip assumes ball and robot in the same open area: stay west of the last fin
    fin = c.fins()[-1]
    if s.ball_x > fin.x - 0.3:
      return False, f"ball x {s.ball_x:.2f} beyond the last fin {fin.x:.2f}"
    return True, ""

  def command(self, s):
    c = self.c
    if self.scored_t is None and c.ball_scored(s.ball_x, s.ball_y):
      self.scored_t, self.scored_attempt = s.t, self.attempts
      self.events.append((s.t, "goal_seen", dict(attempt=self.attempts)))
    if not self.waiting:
      cmd = self.kick.command(s)
      if cmd is not None:
        return cmd
      # the kick task is finished (kick + AFTER_S stand)
      if self.kick.entry is not None:
        self.entries.append(dict(self.kick.entry, attempt=self.attempts))
      if self.scored_t is not None or self.attempts > self.retries:
        return None
      self.waiting, self.wait_t0, self.rest_since, self.last_ball = True, s.t, None, None
      self.events.append((s.t, "no_goal_after_kick", dict(attempt=self.attempts)))
    # waiting for the ball to rest, then retry or give up
    ball = (s.ball_x, s.ball_y)
    if self.last_ball is not None:
      speed = math.dist(ball, self.last_ball) / DT
      if speed < 0.05:
        self.rest_since = s.t if self.rest_since is None else self.rest_since
      else:
        self.rest_since = None
    self.last_ball = ball
    rested = self.rest_since is not None and s.t - self.rest_since >= 0.5
    if rested or s.t - self.wait_t0 > 8.0:
      ok, why = self._kickable(s)
      if not rested:
        ok, why = False, "ball still moving after 8 s"
      if ok:
        self.attempts += 1
        self._skew = 0.0
        self.waiting = False
        self.kick.reset()
        self.events.append((s.t, "retry", dict(attempt=self.attempts, ball=[s.ball_x, s.ball_y])))
        return 0.0, 0.0, 0.0
      self.retry_reason = why
      self.events.append((s.t, "retry_skipped", dict(reason=why, ball=[s.ball_x, s.ball_y])))
      return None
    return 0.0, 0.0, 0.0


class HurdleRoute:
  """The official way back: (0, L) -> (0, 0) -> in front of the bonus hurdle; 0.4 m/s in the hurdle zone."""

  def __init__(self, course, y_end: float):
    self.c, self.y_end = course, y_end
    self.reset()

  def reset(self) -> None:
    self.path: PathTask | None = None

  def relocalize(self) -> None:
    if self.path is not None:
      self.path.relocalize()

  def command(self, s):
    if self.path is None:
      c, y0, y1 = self.c, max(self.c.low_hurdle_positions) + 0.05 + HZ_LEAD, min(self.c.low_hurdle_positions) - 0.5

      class _Path(PathTask):
        def _zone_speed(self, p):
          if abs(float(p[0])) <= c.half_w and y1 <= float(p[1]) <= y0:
            return HURDLE_V
          return super()._zone_speed(p)

      self.path = _Path(c, (s.x, s.y), [Leg(0.0, c.L, 0.5), Leg(0.0, 0.0, 0.5), Leg(0.0, self.y_end, 0.4)])
    return self.path.command(s)


class JumpTask:
  """Stand in front of the bonus hurdle at the clip's take-off distance, call 205, walk to the bonus finish."""

  def __init__(self, course, env_id: int):
    self.c, self.env_id = course, env_id
    self.face_y = course.high_hurdle_y + course.hurdle_thickness / 2  # approach face (-1.95)
    self.d0 = clip_takeoff_distance(course.hurdle_thickness)
    self.y_take = self.face_y + self.d0  # pelvis y at the button
    self.reset()

  def reset(self) -> None:
    self.phase = "stage"
    self.t0: float | None = None
    self.phase_t = 0.0
    self.history: list[tuple[float, float]] = []
    self.burst = ((0.0, 0.0, 0.0), 0.0)
    self.bursts = 0
    self.timeout = False
    self.entry: dict | None = None
    self.seen = False
    self.end_t: float | None = None

  def relocalize(self) -> None:
    if self.phase not in ("jump", "after", "finish"):
      self.phase = "stage"

  def _go(self, phase: str, t: float) -> None:
    self.phase, self.phase_t = phase, t

  def _errors(self, s) -> tuple[float, float, float]:
    """(d error [m], lateral error [m], yaw error [rad]) w.r.t. the take-off pose facing -y."""
    return (s.y - self.face_y) - self.d0, s.x, _wrap(s.yaw + math.pi / 2)

  def _press(self, s) -> None:
    ed, ex, eyaw = self._errors(s)
    self.entry = dict(t=s.t, x=s.x, y=s.y, d=s.y - self.face_y, d_target=self.d0, d_err=ed, x_err=ex,
                      yaw_deg=math.degrees(s.yaw), yaw_err_deg=math.degrees(eyaw),
                      align_s=s.t - self.t0, timeout=self.timeout, bursts=self.bursts, lap=s.lap_status)
    PORT.request_skill(practice.JUMP, self.env_id, from_user=False)
    self._go("jump", s.t)

  def _body(self, s, tx: float, ty: float):
    dx, dy = tx - s.x, ty - s.y
    c, sn = math.cos(s.yaw), math.sin(s.yaw)
    return c * dx + sn * dy, -sn * dx + c * dy  # + = ahead / left

  def _burst(self, s):
    ed, xe, eyaw = self._errors(s)
    ex, ey = self._body(s, 0.0, self.y_take)
    if abs(eyaw) > math.radians(6):
      return (0.0, 0.0, math.copysign(0.6, -eyaw)), 1.0 if abs(eyaw) > math.radians(25) else 0.6
    if ex < -0.05:  # past the point: step back (the flat skill walks backwards)
      return (-0.30, 0.0, 0.0), min(0.6 + 4.0 * (-ex - 0.05), 1.4)
    if abs(ey) > 0.06:
      return (0.0, math.copysign(0.30, ey), 0.0), min(0.6 + 6.0 * (abs(ey) - 0.06), 1.6)
    if ex > 0.05:
      return (dk.MIN_WALK_VX, 0.0, 0.0), 1.0 if ex > 0.15 else 0.7
    return (0.0, 0.0, math.copysign(0.6, -eyaw)), 0.4

  def command(self, s):
    i = self.env_id
    if self.t0 is None:
      self.t0 = s.t
      self._go("stage", s.t)
    self.history.append((s.x, s.y))
    del self.history[:-11]

    if self.phase == "jump":
      running = PORT.active.get(i) == practice.JUMP
      self.seen |= running
      if self.seen and not running:
        self.end_t = s.t
        self._go("after", s.t)
      return 0.0, 0.0, 0.0
    if self.phase == "after":
      if s.t - self.phase_t >= JUMP_AFTER_S:
        self._go("finish", s.t)
      return 0.0, 0.0, 0.0
    if self.phase == "finish":
      if s.y <= self.c.bonus_finish_y - 0.25:
        return None
      # hold the heading -y and stay near the corridor centre (the flat skill ignores vy below ~0.3)
      eyaw = _wrap(-math.pi / 2 - s.yaw)
      wz = float(np.clip(2.0 * eyaw, -1.0, 1.0))
      vy = float(np.clip(1.5 * (-s.x), -0.2, 0.2)) if abs(s.x) > 0.15 and abs(eyaw) < 0.5 else 0.0  # facing -y: left = +x
      return FINISH_V, vy, wz

    if s.t - self.t0 > JUMP_ALIGN_TIMEOUT:
      self.timeout = True
      self._press(s)
      return 0.0, 0.0, 0.0

    ed, xe, eyaw = self._errors(s)
    if self.phase == "stage":
      ex, ey = self._body(s, 0.0, self.y_take + JUMP_STAGE_BACK)
      if math.hypot(ex, ey) < 0.12 and abs(eyaw) < math.radians(15):
        self._go("settle", s.t)
        return 0.0, 0.0, 0.0
      wz = float(np.clip(-2.0 * eyaw, -1.0, 1.0))
      if abs(eyaw) > 0.35:
        return 0.0, 0.0, wz
      vx = float(np.clip(1.5 * ex, -0.30, 0.35)) if abs(ex) > 0.05 else 0.0
      vy = float(np.clip(1.5 * ey, -0.30, 0.30)) if abs(ey) > 0.05 else 0.0
      vx = math.copysign(max(abs(vx), dk.MIN_WALK_VX), vx) if vx else 0.0
      vy = math.copysign(max(abs(vy), 0.30), vy) if vy else 0.0
      return vx, vy, wz

    if self.phase == "burst":
      cmd, seconds = self.burst
      if s.t - self.phase_t < seconds:
        return cmd
      self._go("settle", s.t)
      return 0.0, 0.0, 0.0

    still = len(self.history) == 11 and math.dist(self.history[0], self.history[-1]) / (10 * DT) < dk.SETTLE_SPEED
    waited = s.t - self.phase_t
    if waited < dk.SETTLE_MIN or (not still and waited < dk.SETTLE_MAX):
      return 0.0, 0.0, 0.0
    if still and abs(ed) <= JUMP_ACCEPT_D and abs(xe) <= JUMP_ACCEPT_X and abs(eyaw) <= JUMP_ACCEPT_YAW:
      self._press(s)
      return 0.0, 0.0, 0.0
    if abs(ed) > 0.5 or abs(xe) > 0.4:
      self._go("stage", s.t)
      return 0.0, 0.0, 0.0
    self.burst = self._burst(s)
    self.bursts += 1
    self._go("burst", s.t)
    return self.burst[0]


class AutoDriver(dk.KickDriver):
  retries = 1
  miss_test_deg = 0.0

  def __init__(self, course, env_id: int):
    super().__init__(course, env_id)
    self.retry = KickRetry(course, env_id, self.retries, self.miss_test_deg)
    self.jump = JumpTask(course, env_id)
    self.hurdle = HurdleRoute(course, self.jump.y_take + 0.45)
    # PortDriver/KickDriver: tasks = [route_a, kick, return];  here [route_a, kick+retry, hurdles, jump]
    self.follower.tasks[1:] = [self.retry, self.hurdle, self.jump]
    self.kick = self.retry  # recorder access (entry, t0, kick_end_t, bursts)
    self.events: list = []
    self.hz_on = False
    self._state = None

  def reset(self) -> None:
    super().reset()
    self.hz_on = False
    self.events = []

  def _log(self, t: float, name: str, **kw) -> None:
    self.events.append((t, name, kw))

  # -- skill by section: hurdle zone = SkillHurdle ------------------------------------------------
  def section_skill(self, x: float, y: float) -> str:
    base = super().section_skill(x, y)
    s, c = self._state, self.c
    if s is None or self.follower.k < 2:
      return base
    h = c.low_hurdle_positions
    y_in = max(h) + c.hurdle_thickness / 2 + HZ_LEAD
    y_out = min(h) - 0.5
    if self.hz_on and not (abs(x) <= c.half_w + 0.3 and y_out <= y <= y_in + 0.5):
      self.hz_on = False
      self._log(s.t, "hurdle_zone_exit", x=x, y=y)
    if not self.hz_on and abs(x) <= c.half_w and y_out <= y <= y_in:
      ok = abs(x) <= HZ_X_TOL and abs(_wrap(s.yaw + math.pi / 2)) <= HZ_YAW_TOL
      late = y <= max(h) - 0.2  # about to reach the first hurdle: enter anyway
      if ok or late:
        self.hz_on = True
        self._log(s.t, "hurdle_zone_enter", x=x, y=y, yaw_deg=math.degrees(s.yaw), forced=bool(not ok))
    if self.hz_on and practice.HURDLE in PORT.available:
      return practice.HURDLE
    return practice.FLAT if base == practice.STAIRS and abs(x) <= c.half_w + 0.3 and y < c.L else base

  def command(self, state):
    self._state = state
    vx, vy, wz = super().command(state)
    # DIAGNOSTIC (off by default): the flat skill stands still on 0.25-0.30 m/s (seeds 19, 29: final leg of route_a,
    # 1.1 m from the ball, outside the 1.0 m zone of KickDriver).  K1_AUTO_STALL_VX raises small forward commands
    # on the soccer side up to that value.
    floor = STALL_VX
    if floor > 0 and self.follower.k == 0 and state.y > self.c.top_y0 and 0.15 <= vx < floor:
      vx = floor
    return vx, vy, wz

  def phase(self) -> str:
    k = self.follower.k
    if k == 0:
      return "route"
    if k == 1:
      return self.retry.phase
    if k == 2:
      return "hurdles"
    return f"jump:{self.jump.phase}"


def make_driver(course, env_id):
  return AutoDriver(course, env_id)
