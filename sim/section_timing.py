"""Section / lap timing for the auto drivers (NEW FILE; wraps a driver, changes no command).

Used by run_auto_s3_hurdle_fast.py (--section-times) and by run_auto_s3_hurdle_timed.py (the same for the
unchanged original driver), so both are timed by the same code and the numbers can be compared.

The wrapper only reads ``state`` and ``driver.follower.k`` inside ``command()`` and passes everything else
through (``__getattr__``).  Times are ``state.t`` (seconds since the env reset, the clock the referee uses,
lap_timer.py) so they line up with the lap time in the referee's CSV to within one control step (0.02 s) [estimate].

Sections (course frame, boundaries from CourseCfg; each is the FIRST time the condition holds in a run):
  1 start->rough   until x >= rough_x0
  2 rough          until x >= rough_x1
  3 flat to stairs until y >= stairs_y0 (x > L/2)
  4 stairs         until y >= stairs_y1
  5 flat to curve  until y >= top_y0 (soccer corridor entry)
  6 curve (fins)   until x <= last fin x - 0.3
  7 to ball        until route_a is finished (follower.k >= 1)
  8 kick           until the kick task is finished (follower.k >= 2)
  9 hurdle route   until the lap line (the route task itself ends later, in front of the bonus hurdle)
 lap = from the first state with lap_status == "running" to the first state with status finished/bonus/dnf.
After a respawn the robot may be moved back; an already recorded boundary is not recorded again.
"""

from __future__ import annotations

import atexit
import csv
from pathlib import Path

NAMES = ["start_to_rough", "rough", "flat_to_stairs", "stairs", "flat_to_curve", "curve", "to_ball", "kick",
         "hurdle_route"]


class TimedDriver:
  _rows: list = []
  _csv: Path | None = None
  _hooked = False

  def __init__(self, inner, course, env_id: int, label: str):
    self._inner, self._c, self._env, self._label = inner, course, env_id, label
    self._clear()
    if not TimedDriver._hooked:
      TimedDriver._hooked = True
      atexit.register(TimedDriver._finish)

  @classmethod
  def configure(cls, csv_path: Path | None) -> None:
    if csv_path is not None:
      if csv_path.exists():
        raise SystemExit(f"{csv_path} exists (not overwritten); give a new --section-times file")
      cls._csv = csv_path

  def _clear(self) -> None:
    self._marks: dict[str, float] = {}
    self._t0 = None
    self._lap_end = None
    self._status = ""
    self._printed = False

  def __getattr__(self, name):  # everything else: the wrapped driver
    return getattr(self._inner, name)

  # -- hooks the controller calls ------------------------------------------------------------------------
  def reset(self) -> None:
    self._flush("reset")
    self._clear()
    return self._inner.reset()

  def command(self, s):
    self._observe(s)
    return self._inner.command(s)

  # -- timing -------------------------------------------------------------------------------------------
  def _mark(self, key: str, t: float) -> None:
    self._marks.setdefault(key, t)

  def _observe(self, s) -> None:
    c = self._c
    if self._t0 is None and s.lap_status == "running":
      self._t0 = s.t
    if self._t0 is None:
      return
    if s.x >= c.rough_x0:
      self._mark("rough_in", s.t)
    if s.x >= c.rough_x1:
      self._mark("rough_out", s.t)
    if s.x > c.L / 2 and s.y >= c.stairs_y0:
      self._mark("stairs_in", s.t)
    if s.x > c.L / 2 and s.y >= c.stairs_y1:
      self._mark("stairs_out", s.t)
    if s.y >= c.top_y0 and s.x > c.L / 2:
      self._mark("curve_in", s.t)
    if s.y >= c.top_y0 and s.x <= c.fins()[-1].x - 0.3:
      self._mark("curve_out", s.t)
    k = self._inner.follower.k
    for need, key in ((1, "ball_in"), (2, "kick_out"), (3, "hurdles_out")):
      if k >= need:
        self._mark(key, s.t)
    if self._lap_end is None and s.lap_status in ("finished", "bonus", "dnf"):
      self._lap_end, self._status = s.t, s.lap_status
      self._flush("lap_" + s.lap_status)

  def _durations(self):
    m, t0 = self._marks, self._t0
    if self._lap_end is not None:  # the lap line comes before the hurdle route task ends (it walks on to the bonus hurdle)
      m.setdefault("hurdles_out", self._lap_end)
    chain = [("rough_in", None), ("rough_out", "rough_in"), ("stairs_in", "rough_out"), ("stairs_out", "stairs_in"),
             ("curve_in", "stairs_out"), ("curve_out", "curve_in"), ("ball_in", "curve_out"),
             ("kick_out", "ball_in"), ("hurdles_out", "kick_out")]
    out = []
    for key, prev in chain:
      if key not in m:
        out.append(None)
      elif prev is None:
        out.append(m[key] - t0)
      else:
        out.append(m[key] - m[prev] if prev in m else None)
    return out

  def _flush(self, why: str) -> None:
    if self._printed or self._t0 is None:
      return
    if why == "reset" and not self._marks:
      return
    self._printed = True
    d = self._durations()
    lap = None if self._lap_end is None else self._lap_end - self._t0
    f = lambda v: "  n/a" if v is None else f"{v:6.2f}"  # noqa: E731
    print(f"[timing {self._label} env{self._env}] ({why}) lap {f(lap)} s | " +
          " | ".join(f"{n} {f(v)}" for n, v in zip(NAMES, d)))
    TimedDriver._rows.append([self._label, self._env, why, self._status, "" if lap is None else round(lap, 3),
                              *["" if v is None else round(v, 3) for v in d]])

  @classmethod
  def _finish(cls) -> None:
    if cls._csv is None or not cls._rows:
      return
    with open(cls._csv, "x", newline="") as fh:
      w = csv.writer(fh)
      w.writerow(["driver", "env", "ended_by", "lap_status", "lap_time_s", *[f"{n}_s" for n in NAMES]])
      w.writerows(cls._rows)
    print(f"[timing] section times: {cls._csv}")


def wrap_factory(make_driver, label: str):
  """make_driver(course, env_id) -> the same driver wrapped by TimedDriver."""
  def make(course, env_id):
    return TimedDriver(make_driver(course, env_id), course, env_id, label)
  return make
