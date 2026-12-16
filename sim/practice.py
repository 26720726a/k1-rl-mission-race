"""Read-only access to the practice-map deployment layout (here: ``policies/`` of this repository).

Nothing here writes to the practice tree.  Skill list, gains, default poses,
action scales, observation layouts, speed ranges, motion files and GUI names are
read from the same files the practice stack reads:

  ai_sapiens_sim2real/config/k1_mission_config.yaml   skills, mimic defaults, blend
  ai_sapiens_sim2real/assets/k1/**/params/sim2real.yaml, exported/policy.onnx
  ai_sapiens_sim2real/config/teleop/keyboard_mission.yaml   velocity step
  tools/skill_gui.yaml                                       Korean names / hints

Set ``K1_PRACTICE_ROOT`` if the tree lives elsewhere.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from repo_paths import MOTIONS, POLICY_ROOT, require_kw_rl_root

require_kw_rl_root()

ROOT = Path(os.environ.get("K1_PRACTICE_ROOT", POLICY_ROOT))
S2R = ROOT / "ai_sapiens_sim2real"
ROOT_CFG = S2R / "config/k1_mission_config.yaml"
KBD_CFG = S2R / "config/teleop/keyboard_mission.yaml"
GUI_CFG = ROOT / "tools/skill_gui.yaml"

FLAT, ROUGH, STAIRS = "SkillFlat", "SkillRough", "SkillStairs"
GETUP = "SkillGetup"
KICK_L, JUMP = "MimicKickLeft", "MimicJump"
HURDLE = "SkillHurdle"

# The right-kick box is selector code 203 of the practice config.  Which state
# (MimicKickRight / MimicKickCMURight) it runs is read from that table, so the one
# line there switches both GUIs.
KICK_R_CODE = 203


def _selector_state(code: int) -> str:
  with open(ROOT_CFG, "r", encoding="utf-8") as f:
    return str(yaml.safe_load(f)["selectors"]["motion_selector"]["table"][code])


KICK_R = _selector_state(KICK_R_CODE)

# Walking skills that are not registered in the practice tree.  Files are read
# straight from the training run, which has the same layout as an asset
# (exported/policy.onnx, params/sim2real.yaml).  Command ranges come from the
# ``ranges_from`` practice skill: with the run's own lin_vel_x [0.3, 0.5] the
# command clip would turn a zero command into 0.3 m/s.
HURDLE_RUN = POLICY_ROOT / "runs/hurdle_relh"
LOCAL_SKILLS = {
  HURDLE: {"code": 103, "label": "작은 허들", "run_dir": HURDLE_RUN, "ranges_from": STAIRS,
           "hint": "작은 허들: 0.3~0.5 m/s, Q/E로 방향 유지"},
}

# Policy behind the jump box (state JUMP).  "jump130": policy.onnx and
# sim2real.yaml of the Jump130 run with the jump_60_130 motion.  "practice": the
# practice tree's asset (jump_50_50, policy.onnx md5 d62a95e5).  Select with the
# environment variable K1_PORT_JUMP.  State name, code, fps, time window and
# on_complete come from the practice config in both cases.
JUMP_CHOICE = os.environ.get("K1_PORT_JUMP", "jump130")
if JUMP_CHOICE not in ("jump130", "practice"):
  raise ValueError(f"K1_PORT_JUMP must be jump130 or practice, got {JUMP_CHOICE!r}")
JUMP130_RUN = POLICY_ROOT / "runs/jump130"
JUMP130_MOTION = MOTIONS / "jump_60_130.csv"

# GUI boxes requested for the port (title, skills in button order).
BOXES = (
  ("보행 모드", (FLAT, ROUGH, STAIRS, HURDLE)),
  ("동작 스킬", (GETUP,)),
  ("동작 스킬 2", (KICK_R, KICK_L, JUMP)),
)
# Verification stages (task step 4): which skills get loaded.
STAGES = {
  "1": (FLAT,),
  "2": (FLAT, ROUGH, STAIRS),
  "3": (FLAT, ROUGH, STAIRS, GETUP, KICK_R, KICK_L, JUMP, HURDLE),
}


def _yaml(path: Path) -> dict:
  with open(path, "r", encoding="utf-8") as f:
    return yaml.safe_load(f) or {}


@lru_cache(maxsize=None)
def root_config() -> dict:
  return _yaml(ROOT_CFG)


@lru_cache(maxsize=None)
def keyboard_config() -> dict:
  return _yaml(KBD_CFG) if KBD_CFG.exists() else {}


@lru_cache(maxsize=None)
def gui_config() -> dict:
  return _yaml(GUI_CFG) if GUI_CFG.exists() else {}


@dataclass(frozen=True)
class Skill:
  name: str  # state name in the practice state machine
  code: int  # motion_selector code
  label: str  # Korean GUI name
  kind: str  # "policy" | "mimic"
  onnx: Path
  yaml_path: Path
  joints: tuple[str, ...]  # policy joint order
  step_dt: float
  default_pos: np.ndarray  # policy order
  stiffness: np.ndarray
  damping: np.ndarray
  action_scale: np.ndarray
  action_offset: np.ndarray
  obs_terms: tuple[tuple[str, int, np.ndarray | None, tuple | None], ...]  # name, history, scale, clip
  ranges: dict | None  # lin_vel_x / lin_vel_y / ang_vel_z
  motion_file: Path | None = None
  fps: float = 50.0
  time_start: float = 0.0
  time_end: float | None = None
  on_complete: str | None = None
  obs_params: dict | None = None  # observation term -> its sim2real.yaml params
  motion_velocity: str = "forward"  # reference joint velocity: "forward" | "central"

  @property
  def is_mimic(self) -> bool:
    return self.kind == "mimic"


def _asset_dir(asset: str) -> Path:
  roots = root_config().get("policy_asset_roots", [])
  roots = [roots] if isinstance(roots, str) else roots
  for r in roots:
    p = Path(r)
    cand = (p if p.is_absolute() else ROOT_CFG.parent / p) / asset
    if cand.is_dir():
      return cand.resolve()
  raise FileNotFoundError(f"practice asset not found: {asset} (roots {roots})")


def load_skill(name: str) -> Skill:
  cfg = root_config()
  local = LOCAL_SKILLS.get(name)
  if local:
    beh, code, asset = {"kind": "policy"}, local["code"], local["run_dir"]
    label = local["label"]
  else:
    state = cfg["state_machine"]["states"][name]
    beh = cfg["state_behaviors"][state["run"]]
    table = cfg["selectors"]["motion_selector"]["table"]
    # -1: a state no button maps to (e.g. the kick not selected for code 203)
    code = next((int(c) for c, s in table.items() if s == name), -1)
    asset = _asset_dir(str(beh["asset"]))
    label = str((gui_config().get("names") or {}).get(name, name))
  jump130 = name == JUMP and JUMP_CHOICE == "jump130"
  if jump130:
    asset = JUMP130_RUN
  yaml_path = asset / "params/sim2real.yaml"
  y = _yaml(yaml_path)
  joints = tuple(y["policy_joints"])
  props = y["joint_properties"]
  col = lambda k: np.array([float(props[j][k]) for j in joints], dtype=np.float64)  # noqa: E731
  act = y["actions"]["joint_pos"]
  if act.get("clip"):
    raise NotImplementedError(f"{name}: action clip is not ported")
  terms, obs_params = [], {}
  for term, tc in y["observations"].items():
    if term in ("scale_first", "use_gym_history"):
      continue
    obs_params[term] = tc.get("params") or {}
    scale = tc.get("scale")
    clip = tc.get("clip")
    terms.append((term, int(tc.get("history_length") or 1),
                  None if scale is None else np.asarray(scale, dtype=np.float32),
                  None if clip is None else tuple(clip)))
  rng = (((y.get("commands") or {}).get("base_velocity") or {}).get("ranges")) or None
  if local:
    rng = load_skill(local["ranges_from"]).ranges
  if rng:
    rng = {k: (float(rng[k][0]), float(rng[k][1])) for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")}
  kw = {}
  if beh["kind"] == "mimic":
    md = cfg.get("mimic_defaults", {})
    end = beh.get("time_end", md.get("time_end", "auto"))
    kw = dict(
      motion_file=JUMP130_MOTION if jump130 else asset / "params" / beh["motion"],
      fps=float(beh.get("fps", md.get("fps", 50))),
      time_start=float(beh.get("time_start", md.get("time_start", 0.0))),
      time_end=None if end in (None, "auto") else float(end),
      on_complete=str(beh.get("on_complete", md.get("on_complete", FLAT))),
      motion_velocity=str(beh.get("motion_velocity", "forward")),
    )
  return Skill(
    name=name, code=code, label=label,
    kind=str(beh["kind"]), onnx=asset / "exported/policy.onnx", yaml_path=yaml_path,
    joints=joints, step_dt=float(y["step_dt"]), default_pos=col("default_position"),
    stiffness=col("stiffness"), damping=col("damping"),
    action_scale=np.asarray(act["scale"], dtype=np.float64),
    action_offset=np.asarray(act["offset"], dtype=np.float64),
    obs_terms=tuple(terms), ranges=rng, obs_params=obs_params, **kw,
  )


def robot_joint_order() -> tuple[str, ...]:
  return tuple(root_config()["robot_joint_order"])


def transition_duration() -> float:
  t = root_config().get("policy_action_transition") or {}
  return float(t.get("duration", 0.0)) if t.get("enabled") else 0.0


def hint(name: str) -> str:
  if name in LOCAL_SKILLS:
    return LOCAL_SKILLS[name]["hint"]
  return str((gui_config().get("hints") or {}).get(name, ""))


def scale_unit_to_axis(normalized: float, rng: tuple[float, float]) -> float:
  """Same as ai_sapiens_sim2real/axis_range.hpp (positive -> x max, negative -> x -min)."""
  return normalized * rng[1] if normalized >= 0.0 else -normalized * rng[0]
