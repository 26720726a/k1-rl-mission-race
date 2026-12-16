"""State shared by the port's policy, driver and GUI (one process, several threads).

The three plug-ins are created separately (``make_policy``, ``make_driver``, the
Tk GUI) and only talk to each other through the ``PORT`` object below.

Threading: the GUI thread and the viewer key thread call the ``request_*`` /
``nudge`` methods; the simulation thread (driver, then policy, once per control
step) consumes them.  Everything mutable is guarded by ``PORT.lock``.
"""

from __future__ import annotations

import threading
import time

import practice

# keyboard_mission.yaml velocity_step (read at runtime, see practice.keyboard_config)
DEFAULT_NUDGE = 0.1
NOTICE_S = 4.0


class PortState:
  def __init__(self):
    self.lock = threading.RLock()
    # -- run options (set by run_port.py before the plug-ins are created) --
    self.driver_mode: str | None = None  # "teleop" | "auto" (None: env var / auto)
    self.stage: str = "3"
    self.gains: str | None = None
    self.getup_auto_return = False
    self.on_respawn_key = None  # callable(env_id)
    # -- operator input (env 0) --
    self.norm = [0.0, 0.0, 0.0]  # normalised velocity -1..1 (practice KeyboardInput)
    self.dribble_on = False
    self.nudge_step = float(practice.keyboard_config().get("velocity_step", DEFAULT_NUDGE))
    # -- per env --
    self.requests: dict[int, str] = {}  # env -> skill (state name) to switch to
    self.active: dict[int, str] = {}  # env -> skill the policy is running
    self.walk: dict[int, str] = {}  # env -> last walking skill
    self.command: dict[int, tuple[float, float, float]] = {}  # physical command sent
    self.drive_label: dict[int, str] = {}
    self.respawned: set[int] = set()
    self.restarted: set[int] = set()
    # -- filled by the policy at start-up --
    self.available: dict[str, "practice.Skill"] = {}
    self.gains_mode = "?"
    self.notice, self.notice_until = "", 0.0

  # ---- operator ------------------------------------------------------------
  def stop(self) -> None:
    with self.lock:
      self.norm = [0.0, 0.0, 0.0]
      self.dribble_on = False

  def nudge(self, axis: int, sign: int) -> None:
    with self.lock:
      self.dribble_on = False  # manual input takes over from auto dribble
      v = max(-1.0, min(1.0, self.norm[axis] + sign * self.nudge_step))
      self.norm[axis] = 0.0 if abs(v) < 1e-6 else round(v, 6)

  def request_skill(self, name: str, env_id: int = 0, from_user: bool = True) -> bool:
    """Like a practice GUI skill button: switch skill and zero the velocity."""
    with self.lock:
      if self.available and name not in self.available:
        self.set_notice(f"'{name}' 은(는) 이번 검증 단계에서 불러오지 않았습니다")
        return False
      self.requests[env_id] = name
      if from_user:
        self.norm = [0.0, 0.0, 0.0]
        self.dribble_on = False
      return True

  def set_dribble(self, on: bool, env_id: int = 0) -> None:
    with self.lock:
      self.norm = [0.0, 0.0, 0.0]
      self.dribble_on = bool(on)
      if on:
        # The dribble needs side steps and turning on the spot: flat skill.
        self.request_skill(practice.FLAT, env_id, from_user=False)

  def respawn(self, env_id: int = 0) -> None:
    cb = self.on_respawn_key
    if cb is not None:
      cb(env_id)

  def set_notice(self, text: str) -> None:
    with self.lock:
      self.notice, self.notice_until = text, time.monotonic() + NOTICE_S

  # ---- queries ---------------------------------------------------------------
  def current_skill(self, env_id: int = 0) -> str:
    """The skill that will run this step (a pending request wins)."""
    with self.lock:
      return self.requests.get(env_id) or self.active.get(env_id, practice.FLAT)

  def snapshot(self, env_id: int = 0) -> dict:
    with self.lock:
      now = time.monotonic()
      return {
        "skill": self.active.get(env_id),
        "norm": tuple(self.norm),
        "command": self.command.get(env_id, (0.0, 0.0, 0.0)),
        "dribble": self.dribble_on,
        "label": self.drive_label.get(env_id, ""),
        "gains": self.gains_mode,
        "notice": self.notice if now < self.notice_until else "",
      }


PORT = PortState()
