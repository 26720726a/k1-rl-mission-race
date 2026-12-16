"""In-memory override of the CMU right kick (selector 203) for the official course: ONNX and time_end.

``apply()`` replaces ``practice.load_skill`` so that the skill named in kick_s3_deploy.yaml gets that
ONNX and that time_end, and wraps ``skill_switch.make_policy`` so that the values the created policy
really uses are printed (ONNX md5, time_end, number of motion steps).  Observations, PD handling,
blend, reference CSV and the return to the walking skill are the existing code.  The pelvis yaw
alignment (kick_align.py) is installed by the entry files, not here.  No file is written.

Call ``apply()`` before the policy is created (before run_port.main() / run_kick_view.build()).
"""

from __future__ import annotations

import dataclasses
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import practice  # noqa: E402

DEFAULT_YAML = HERE / "kick_s3_deploy.yaml"
KEYS = ("skill", "onnx", "time_end", "sim2real_yaml", "reference_csv")
_ORIGINAL_LOAD = practice.load_skill


def md5(path) -> str:
  return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _path(value) -> Path:
  p = Path(value).expanduser()
  return (p if p.is_absolute() else ROOT / p).resolve()


def load(path=DEFAULT_YAML, onnx=None, time_end=None) -> dict:
  """The deploy file, with optional replacements (command line)."""
  with open(path, encoding="utf-8") as f:
    cfg = yaml.safe_load(f) or {}
  if sorted(cfg) != sorted(KEYS):
    raise ValueError(f"{path}: keys must be {KEYS}, got {tuple(cfg)}")
  if onnx is not None:
    cfg["onnx"] = str(Path(onnx).expanduser().resolve())
  if time_end is not None:
    cfg["time_end"] = time_end
  for key in ("onnx", "sim2real_yaml", "reference_csv"):
    cfg[key] = _path(cfg[key])
    if not cfg[key].is_file():
      raise FileNotFoundError(f"{key}: no file {cfg[key]}")
  cfg["time_end"] = float(cfg["time_end"])
  cfg["source"] = Path(path).resolve()
  return cfg


def motion_steps(model, step_dt: float) -> int:
  """Policy steps the motion runs: the clock of policies.SkillRunner.step (float32)."""
  n, elapsed = 0, np.float32(0.0)
  while model.t_start + elapsed <= model.t_end:
    n += 1
    elapsed = elapsed + np.float32(step_dt)
  return n


def apply(path=DEFAULT_YAML, onnx=None, time_end=None, log=print) -> dict:
  import skill_switch

  cfg = load(path, onnx, time_end)
  name = cfg["skill"]
  if practice.KICK_R != name:
    raise RuntimeError(f"selector {practice.KICK_R_CODE} runs {practice.KICK_R}, the deploy file is for {name}")

  def load_skill(skill_name):
    skill = _ORIGINAL_LOAD(skill_name)
    if skill_name != name:
      return skill
    for key, used in (("sim2real_yaml", skill.yaml_path), ("reference_csv", skill.motion_file)):
      if Path(used).resolve() != cfg[key]:
        raise RuntimeError(f"{name}: the port reads {used}, the deploy file says {cfg[key]}")
    duration = sum(1 for line in open(skill.motion_file) if line.strip()) / skill.fps
    # (a header line, if any, only makes this bound one frame longer)
    if not skill.time_start < cfg["time_end"] <= duration + 1e-6:
      raise ValueError(f"time_end {cfg['time_end']} outside ({skill.time_start}, {duration:.2f}]")
    return dataclasses.replace(skill, onnx=cfg["onnx"], time_end=cfg["time_end"])

  practice.load_skill = load_skill

  original_make = getattr(skill_switch.make_policy, "_original", skill_switch.make_policy)

  def make_policy(env, device):
    policy = original_make(env, device)
    model = policy.models[name]
    if Path(model.skill.onnx) != cfg["onnx"] or abs(float(model.t_end) - cfg["time_end"]) > 1e-5:
      raise RuntimeError(f"override not applied: onnx {model.skill.onnx}, t_end {float(model.t_end)}")
    steps = motion_steps(model, policy.dt)
    log(f"[kick-s3] APPLIED to skill {model.skill.code} {name} (from {cfg['source'].name})")
    log(f"[kick-s3]   onnx      {model.skill.onnx}")
    log(f"[kick-s3]   onnx md5  {md5(model.skill.onnx)}")
    log(f"[kick-s3]   time_end  {float(model.t_end):.4f} s -> {steps} motion steps "
        f"(t = 0 .. {(steps - 1) * policy.dt:.2f} s), walking from t = {steps * policy.dt:.2f} s; "
        f"clip length {float(model.motion.duration):.4f} s")
    log(f"[kick-s3]   sim2real  {model.skill.yaml_path} md5 {md5(model.skill.yaml_path)}")
    log(f"[kick-s3]   motion    {model.skill.motion_file} md5 {md5(model.skill.motion_file)}")
    return policy

  make_policy._original = original_make
  skill_switch.make_policy = make_policy
  return cfg
