"""Faster flat walking and curve for the whole-course auto driver.  NEW FILE; driver_s3_hurdle.py is not changed.

AutoDriver (driver_s3_hurdle.py) is used as it is.  The only thing that differs is route_a (the first follower
task: start -> rough -> stairs -> curve with fins -> under the ball), which is built again with other leg speeds:

  legs with the official default 0.6 m/s  (k1_course/follower.py Leg.speed: (L,0) and (L,L))   -> FLAT_SPEED
  the curve legs with fins                (follower.py:  Leg(f.x +- 0.3, gap_y, 0.4, ...))       -> CURVE_SPEED
  HurdleRoute, after the 3rd small hurdle (below the hurdle zone, down to the bonus-jump staging point)
                                                                                          -> POST_HURDLE_SPEED
  the two legs under the ball (0.3 / 0.25), the slow zones (rough 0.4, stairs 0.3, hurdle zone HURDLE_V 0.4 and the
  0.3 within 0.8 m of a hurdle, in PathTask._zone_speed), everything before the hurdle zone on the way back (0.5),
  the kick, the jump and FINISH_V stay as they are.

The leg list is copied from CourseFollower.__init__ (follower.py:208-221, read, not modified).  ``selftest()``
rebuilds it with the official speeds and compares path and speeds with the official route_a.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import driver_s3_hurdle as base  # noqa: E402
from k1_course.follower import Leg, PathTask  # noqa: E402

OFFICIAL_FLAT, OFFICIAL_CURVE, OFFICIAL_POST = 0.6, 0.4, 0.5
FLAT_SPEED = 1.0  # m/s, flat walking legs (official 0.6)
CURVE_SPEED = 0.8  # m/s, curve with fins after the stairs (official 0.4)
POST_HURDLE_SPEED = 1.0  # m/s, after the 3rd small hurdle (original driver 0.5)
POST_HURDLE_TAPER = 1.0  # m, linear slow-down 1.0 -> 0.5 m/s over the last metres of the route (0 = off)


def route_a_legs(c, flat: float, curve: float) -> list[Leg]:
  bx, by = c.ball_pos[0], c.ball_pos[1]
  zig = []
  for f in c.fins():
    zig += [Leg(f.x + 0.3, f.gap_y, curve, 0.25, 0.4), Leg(f.x - 0.3, f.gap_y, curve, 0.25, 0.4)]
  under_y = by - 0.55
  return [Leg(c.L, 0.0, flat), Leg(c.L, c.L, flat), *zig,
          Leg(bx + 0.8, under_y, 0.3, 0.3, 0.4), Leg(bx, under_y, 0.25, 0.0, 0.3)]


def make_route_a(c, flat: float, curve: float) -> PathTask:
  return PathTask(c, (0.0, 0.0), route_a_legs(c, flat, curve), 1.0)


def make_hurdle_path(c, start, y_end: float, post: float, taper: float = 0.0) -> PathTask:
  """driver_s3_hurdle.HurdleRoute's path (same legs, same zone speed) with ``post`` below the hurdle zone.

  Original: legs 0.5 / 0.5 / 0.4, zone y1..y0 = HURDLE_V.  Here the second leg gets ``post`` and the part of the way
  that is NOT below the zone (the corner at (0, L) and the stretch before the zone) is capped at 0.5 again, so only
  the samples below the hurdle zone (y < y1) change.

  ``taper`` (m) > 0: below the zone the speed is also capped at 0.5 + 0.5 * (y - y_end) / taper, i.e. it falls
  linearly to the original hand-over speed 0.5 m/s at the end of the route (the jump staging point is 0.15 m
  further).  The 0.6 m look-ahead minimum of PathTask starts the slow-down 0.6 m earlier.  taper = 0: off.  (The last leg's 0.4 is never used by PathTask: samples take
  the speed of the leg that ends at their left end point; kept as in the original.)
  """
  y0 = max(c.low_hurdle_positions) + 0.05 + base.HZ_LEAD
  y1 = min(c.low_hurdle_positions) - 0.5

  class _Path(PathTask):
    def _zone_speed(self, p):
      x, y = float(p[0]), float(p[1])
      if abs(x) <= c.half_w and y1 <= y <= y0:
        return base.HURDLE_V
      if not (abs(x) <= c.half_w and y < y1):
        return min(OFFICIAL_POST, super()._zone_speed(p))
      v = super()._zone_speed(p)
      if taper > 0:
        v = min(v, OFFICIAL_POST + OFFICIAL_POST * (y - y_end) / taper)
      return v

  return _Path(c, start, [Leg(0.0, c.L, OFFICIAL_POST), Leg(0.0, 0.0, post), Leg(0.0, y_end, 0.4)])


class FastHurdleRoute(base.HurdleRoute):
  post_speed = POST_HURDLE_SPEED
  taper = POST_HURDLE_TAPER

  def command(self, s):
    if self.path is None:
      self.path = make_hurdle_path(self.c, (s.x, s.y), self.y_end, self.post_speed, self.taper)
    return self.path.command(s)


def selftest(c) -> bool:
  from k1_course.follower import CourseFollower
  off = CourseFollower(c).tasks[0]
  mine = make_route_a(c, OFFICIAL_FLAT, OFFICIAL_CURVE)
  ok = bool(off.path.shape == mine.path.shape and np.allclose(off.path, mine.path)
            and np.allclose(off.speeds, mine.speeds) and np.allclose(off.lookahead, mine.lookahead))
  print(f"  route_a (flat {OFFICIAL_FLAT}, curve {OFFICIAL_CURVE}): {'same as official' if ok else 'DIFFERENT'}")
  # hurdle route: original HurdleRoute vs. FastHurdleRoute with post = 0.5, from several start poses after the kick
  from types import SimpleNamespace as NS

  y_end = base.JumpTask(c, 0).y_take + 0.45
  ok2 = True
  for x, y, yaw in ((1.2, 9.5, 3.14), (0.3, 9.9, 3.0), (2.0, 10.2, -2.8)):
    st = NS(x=x, y=y, yaw=yaw)
    a, b = base.HurdleRoute(c, y_end), FastHurdleRoute(c, y_end)
    b.post_speed, b.taper = OFFICIAL_POST, 0.0
    a.command(st)
    b.command(st)
    same = bool(a.path.path.shape == b.path.path.shape and np.allclose(a.path.path, b.path.path)
                and np.allclose(a.path.speeds, b.path.speeds) and np.allclose(a.path.lookahead, b.path.lookahead))
    ok2 &= same
  print(f"  hurdle route (post {OFFICIAL_POST}, taper 0): {'same as original' if ok2 else 'DIFFERENT'}")
  # taper on with post 0.5 must not change anything either (the ramp never goes below 0.5)
  ok2b = True
  for x, y, yaw in ((1.2, 9.5, 3.14), (0.3, 9.9, 3.0)):
    st = NS(x=x, y=y, yaw=yaw)
    a, b = base.HurdleRoute(c, y_end), FastHurdleRoute(c, y_end)
    b.post_speed, b.taper = OFFICIAL_POST, POST_HURDLE_TAPER
    a.command(st)
    b.command(st)
    ok2b &= bool(np.allclose(a.path.speeds, b.path.speeds) and np.allclose(a.path.path, b.path.path))
  print(f"  hurdle route (post {OFFICIAL_POST}, taper {POST_HURDLE_TAPER}): {'same as original' if ok2b else 'DIFFERENT'}")
  ok2 &= ok2b
  # and the new default really changes only samples below the hurdle zone
  fast = make_hurdle_path(c, (1.2, 9.5), y_end, POST_HURDLE_SPEED)
  orig = base.HurdleRoute(c, y_end)
  orig.command(NS(x=1.2, y=9.5, yaw=3.14))
  diff = ~np.isclose(fast.speeds, orig.path.speeds)
  y1 = min(c.low_hurdle_positions) - 0.5
  ok3 = bool(diff.any() and np.all(fast.path[diff, 1] < y1) and np.all(fast.speeds[diff] > orig.path.speeds[diff]))
  print(f"  post {POST_HURDLE_SPEED}, taper 0: {int(diff.sum())} samples differ, all below y={y1:.3f}, all faster: {ok3}")
  # taper on: same samples differ, never faster than without taper, last sample = original hand-over speed 0.5
  tap = make_hurdle_path(c, (1.2, 9.5), y_end, POST_HURDLE_SPEED, POST_HURDLE_TAPER)
  diff_t = ~np.isclose(tap.speeds, orig.path.speeds)
  ok4 = bool(np.all(tap.speeds <= fast.speeds + 1e-9) and np.all(tap.path[diff_t, 1] < y1)
             and OFFICIAL_POST - 1e-9 <= tap.speeds[-1] <= OFFICIAL_POST * (1 + 0.1 / POST_HURDLE_TAPER) and tap.speeds[diff_t].max() <= POST_HURDLE_SPEED + 1e-9)
  tail = tap.speeds[-int(POST_HURDLE_TAPER / 0.05) - 13:][::10]
  print(f"  taper {POST_HURDLE_TAPER}: {int(diff_t.sum())} samples differ from the original, never faster than taper 0, "
        f"last sample {tap.speeds[-1]:.2f} m/s (0.5 at y_end, the path stops <0.1 m before it): {ok4}  (every 10th sample of the last {len(tail) * 10}: "
        f"{', '.join(f'{v:.2f}' for v in tail)})")
  return ok and ok2 and ok3 and ok4


class AutoDriver(base.AutoDriver):
  flat_speed = FLAT_SPEED
  curve_speed = CURVE_SPEED
  post_hurdle_speed = POST_HURDLE_SPEED
  post_hurdle_taper = POST_HURDLE_TAPER

  def __init__(self, course, env_id: int):
    super().__init__(course, env_id)
    self.follower.tasks[0] = make_route_a(course, self.flat_speed, self.curve_speed)
    # PortDriver/AutoDriver: tasks = [route_a, kick+retry, hurdles, jump]
    self.hurdle = FastHurdleRoute(course, self.hurdle.y_end)
    self.hurdle.post_speed = self.post_hurdle_speed
    self.hurdle.taper = self.post_hurdle_taper
    self.follower.tasks[2] = self.hurdle


def make_driver(course, env_id):
  return AutoDriver(course, env_id)
