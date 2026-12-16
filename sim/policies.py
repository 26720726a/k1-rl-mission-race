"""Per-skill ONNX runtime: rebuild each policy's training observation and turn its
action back into joint targets, the way the practice deployment stack does.

Pure numpy / onnxruntime (no simulator), so it can be checked against the
practice stack's own tick logs (checks/check_against_practice_logs.py).

Ported from ``ai_sapiens/ai_sapiens_sim2real`` (read, not modified):
  src/policy/policy_runtime.cpp        enter -> reset history; per step: observe, infer, act, clock
  include/.../observation_term_cfg.hpp history per term, oldest -> newest; clip then scale
  src/observation/observations.cpp     observation terms
  src/policy/motion_reference.cpp      motion CSV, frame seek / blend, finite-difference velocity
  src/policy/mimic_policy_runtime.cpp  yaw alignment on entry, end of motion window

All "robot order" arrays use ``practice.robot_joint_order()``.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

import practice

F32 = np.float32
WAIST = "waist_yaw_joint"


# -- quaternions (w, x, y, z) -------------------------------------------------
def q_mul(a, b):
  w1, x1, y1, z1 = a
  w2, x2, y2, z2 = b
  return np.array([
    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
  ])


def q_conj(q):
  return np.array([q[0], -q[1], -q[2], -q[3]])


def q_matrix(q):
  w, x, y, z = q / np.linalg.norm(q)
  return np.array([
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ])


def q_rz(angle):
  return np.array([math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)])


def q_yaw(q):
  w, x, y, z = q
  return q_rz(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def q_slerp(q0, q1, t):
  """Eigen::Quaternion::slerp (also used with t slightly outside [0, 1])."""
  d = float(np.dot(q0, q1))
  ad = abs(d)
  if ad >= 1.0 - float(np.finfo(F32).eps):
    s0, s1 = 1.0 - t, t
  else:
    th = math.acos(ad)
    s0 = math.sin((1.0 - t) * th) / math.sin(th)
    s1 = math.sin(t * th) / math.sin(th)
  if d < 0:
    s1 = -s1
  return s0 * q0 + s1 * q1


# -- motion reference ---------------------------------------------------------
class MotionRef:
  """Reference motion CSV: root pos(3), root quat xyzw(4), joint positions."""

  def __init__(self, path, fps: float, fallback_joints, velocity: str = "forward"):
    if velocity not in ("forward", "central"):
      raise ValueError(f"{path}: motion_velocity must be forward or central, got {velocity!r}")
    with open(path, newline="") as f:
      rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    joints = list(fallback_joints)
    try:
      float(rows[0][0])
      float(rows[0][-1])
    except ValueError:
      joints = [c.strip() for c in rows[0][7:]]
      rows = rows[1:]
    data = np.array([[float(c) for c in r] for r in rows], dtype=F32)
    if data.shape[1] != len(joints) + 7:
      raise ValueError(f"{path}: row width {data.shape[1]} != 7 + {len(joints)} joints")
    self.joints = tuple(joints)
    self.dt = F32(1.0) / F32(fps)
    self.n = len(data)
    self.duration = F32(self.n) * self.dt
    self.root_quat = data[:, [6, 3, 4, 5]].astype(np.float64)
    self.pos = data[:, 7:]
    vel = np.zeros_like(self.pos)
    if self.n > 1:
      vel[:-1] = (self.pos[1:] - self.pos[:-1]) / self.dt
      vel[-1] = vel[-2]
      if velocity == "central":
        # inside: central difference; ends stay one-sided (training NPZ,
        # torch.gradient).  The forward result already holds both end values.
        vel[1:-1] = (self.pos[2:] - self.pos[:-2]) / (F32(2.0) * self.dt)
    self.vel = vel
    self.seek(F32(0.0))

  def seek(self, t):
    t = F32(t)
    phase = min(max(float(t / self.duration), 0.0), 1.0)
    x = float(F32(phase) * F32(self.n - 1))
    i0 = int(math.floor(x + 0.5))  # std::round for x >= 0
    self.i0 = max(0, min(i0, self.n - 1))
    self.i1 = min(self.i0 + 1, self.n - 1)
    if self.n > 1:
      b = float((t - F32(self.i0) * self.dt) / self.dt * F32(1e5))
      b = math.copysign(math.floor(abs(b) + 0.5), b)
      self.blend = F32(b) / F32(1e5)
    else:
      self.blend = F32(0.0)

  def joint_pos(self):
    return self.pos[self.i0] * (F32(1) - self.blend) + self.pos[self.i1] * self.blend

  def joint_vel(self):
    return self.vel[self.i0] * (F32(1) - self.blend) + self.vel[self.i1] * self.blend

  def quat(self):
    return q_slerp(self.root_quat[self.i0], self.root_quat[self.i1], float(self.blend))


# -- sensors / runner ---------------------------------------------------------
@dataclass
class Sensors:
  ang_vel: np.ndarray  # (3,) pelvis gyro
  gravity: np.ndarray  # (3,) projected gravity, base frame
  q: np.ndarray  # joint positions, robot order
  qd: np.ndarray  # joint velocities, robot order
  quat: np.ndarray  # (4,) pelvis orientation in world, wxyz
  # Simulator ground truth, one common world frame; only the ball / goal terms
  # read it.  None = unknown (the terms then use the training fallback values).
  torso_pos: np.ndarray | None = None  # (3,) torso_link position
  torso_quat: np.ndarray | None = None  # (4,) torso_link orientation, wxyz
  ball_pos: np.ndarray | None = None  # (3,) ball centre
  goal_centre: np.ndarray | None = None  # (3,) or (2,) centre of the goal mouth


class OnnxActor:
  def __init__(self, path):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    self.sess = ort.InferenceSession(str(path), sess_options=opt, providers=["CPUExecutionProvider"])
    inp, out = self.sess.get_inputs(), self.sess.get_outputs()
    if len(inp) != 1:
      raise ValueError(f"{path}: expected one ONNX input, got {[i.name for i in inp]}")
    self.inp, self.out = inp[0].name, out[0].name
    self.obs_size = int(inp[0].shape[-1])
    self.act_size = int(out[0].shape[-1])

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    return self.sess.run([self.out], {self.inp: obs[None].astype(F32)})[0][0]


class SkillModel:
  """Everything about one skill that is shared between envs."""

  def __init__(self, skill: practice.Skill, robot_joints=None):
    self.skill = skill
    self.robot_joints = tuple(robot_joints or practice.robot_joint_order())
    self.n = len(self.robot_joints)
    if sorted(skill.joints) != sorted(self.robot_joints):
      raise ValueError(f"{skill.name}: policy joints differ from the robot joints")
    self.idx = np.array([self.robot_joints.index(j) for j in skill.joints])  # policy -> robot
    self.actor = OnnxActor(skill.onnx)
    self.kp = self.to_robot(skill.stiffness)
    self.kd = self.to_robot(skill.damping)
    self.default_q = self.to_robot(skill.default_pos)
    self.motion = None
    if skill.is_mimic:
      self.motion = MotionRef(skill.motion_file, skill.fps, practice.robot_joint_order(),
                              skill.motion_velocity)
      self.motion_idx = np.array([self.motion.joints.index(j) for j in skill.joints])
      self.motion_waist = self.motion.joints.index(WAIST)
      end = self.motion.duration if skill.time_end is None else F32(skill.time_end)
      self.t_start = min(max(F32(skill.time_start), F32(0)), self.motion.duration)
      self.t_end = min(max(end, F32(0)), self.motion.duration)

  def to_robot(self, policy_values) -> np.ndarray:
    out = np.zeros(self.n)
    out[self.idx] = policy_values
    return out


class SkillRunner:
  """One env's episode of one skill (``enter`` then ``step`` at 50 Hz)."""

  def __init__(self, model: SkillModel):
    self.m = model
    self.last_action = np.zeros(model.n, dtype=F32)  # policy order
    self.episode_time = F32(0.0)
    self.history: list[list[np.ndarray]] = []
    self.init_quat = np.array([1.0, 0.0, 0.0, 0.0])
    self.last_obs = None
    # latched at entry for the ball / goal terms (None = unknown)
    self.ball_entry: np.ndarray | None = None
    self.goal_centre_entry: np.ndarray | None = None

  @property
  def uses_ball(self) -> bool:
    return any(t[0] == "ball_position_b" for t in self.m.skill.obs_terms)

  def enter(self, s: Sensors, command) -> None:
    m = self.m
    self.last_action[:] = 0.0
    self.episode_time = F32(0.0)
    if m.motion is not None:
      m_ref = m.motion
      m_ref.seek(m.t_start)
      ref_yaw = q_yaw(m_ref.quat())
      robot_yaw = q_yaw(self._torso(s))
      self.init_quat = q_mul(robot_yaw, q_conj(ref_yaw))
    self.ball_entry = self.goal_centre_entry = None
    if self.uses_ball and s.torso_pos is not None and s.ball_pos is not None:
      self.ball_entry = np.array(s.ball_pos, dtype=np.float64)
      if s.goal_centre is not None:
        self.goal_centre_entry = np.array(s.goal_centre, dtype=np.float64)
    self.history = []
    for name, hist, scale, clip in m.skill.obs_terms:
      first = self._process(self._term(name, s, command), scale, clip)
      self.history.append([first] * hist)

  def step(self, s: Sensors, command):
    """-> (raw action in policy order, joint targets in robot order), or None
    when a mimic motion has finished (no inference on that step)."""
    m = self.m
    if m.motion is not None:
      t = m.t_start + self.episode_time
      if t > m.t_end:
        return None
      m.motion.seek(t)
    parts = []
    for k, (name, hist, scale, clip) in enumerate(m.skill.obs_terms):
      buf = self.history[k]
      buf.append(self._process(self._term(name, s, command), scale, clip))
      del buf[:-hist]
      parts.extend(buf)
    obs = np.concatenate(parts).astype(F32)
    if obs.size != m.actor.obs_size:
      raise ValueError(f"{m.skill.name}: observation size {obs.size} != ONNX input {m.actor.obs_size}")
    self.last_obs = obs
    raw = m.actor(obs)
    self.last_action = raw.astype(F32).copy()
    target = m.to_robot(m.skill.action_offset + m.skill.action_scale * raw)
    self.episode_time = self.episode_time + F32(m.skill.step_dt)
    return raw, target

  # -- observation terms ------------------------------------------------------
  def _torso(self, s: Sensors):
    return q_mul(s.quat, q_rz(float(s.q[self.m.robot_joints.index(WAIST)])))

  @staticmethod
  def _process(v, scale, clip):
    v = np.asarray(v, dtype=F32)
    if clip is not None:
      v = np.clip(v, clip[0], clip[1])
    if scale is not None:
      v = v * scale
    return v

  def _term(self, name: str, s: Sensors, command):
    m = self.m
    if name == "base_ang_vel":
      return s.ang_vel
    if name == "projected_gravity":
      return s.gravity
    if name == "velocity_commands":
      return np.asarray(command, dtype=F32)
    if name in ("joint_pos", "joint_pos_rel"):
      return (s.q - m.default_q)[m.idx]
    if name in ("joint_vel", "joint_vel_rel"):
      return s.qd[m.idx]
    if name in ("actions", "last_action"):
      return self.last_action
    if name == "motion_command":
      return np.concatenate([m.motion.joint_pos()[m.motion_idx], m.motion.joint_vel()[m.motion_idx]])
    if name == "motion_anchor_ori_b":
      ref = m.motion
      ref_torso = q_mul(ref.quat(), q_rz(float(ref.joint_pos()[m.motion_waist])))
      rot = q_mul(q_conj(q_mul(self.init_quat, ref_torso)), self._torso(s))
      T = q_matrix(rot).T
      return np.array([T[0, 0], T[0, 1], T[1, 0], T[1, 1], T[2, 0], T[2, 1]])
    if name == "ball_position_b":
      if self.ball_entry is None or s.torso_pos is None or s.ball_pos is None:
        return self._fallback(name)
      return in_torso_frame(s, s.ball_pos)
    if name == "goal_position_b":
      goal = self.goal_point()
      if goal is None or s.torso_pos is None:
        return self._fallback(name)
      return in_torso_frame(s, goal)
    raise NotImplementedError(f"observation term '{name}' is not ported")

  # -- ball / goal (cyclo_lab .../k1_rev1/kick_cmu/ball_goal.py) ---------------
  def _fallback(self, name: str) -> np.ndarray:
    """Training value (torso frame, reference frame 0) from sim2real.yaml."""
    value = np.asarray(self.m.skill.obs_params[name]["fallback_b"], dtype=np.float64)
    if value.shape != (3,):
      raise ValueError(f"{self.m.skill.name}: {name} params.fallback_b must be [x, y, z]")
    return value

  def goal_point(self) -> np.ndarray | None:
    """Goal point in the world: goal_distance from the ball (position at entry)
    toward the goal centre, at height goal_height.  Fixed during the episode."""
    if self.ball_entry is None or self.goal_centre_entry is None:
      return None
    p = self.m.skill.obs_params["goal_position_b"]
    to_goal = self.goal_centre_entry[:2] - self.ball_entry[:2]
    length = float(np.linalg.norm(to_goal))
    if length < 1e-6:
      return None
    xy = self.ball_entry[:2] + to_goal * (float(p["goal_distance"]) / length)
    return np.array([xy[0], xy[1], float(p["goal_height"])])


def in_torso_frame(s: Sensors, point_w) -> np.ndarray:
  """R(torso_quat)^T (point - torso_pos): Isaac subtract_frame_transforms."""
  return q_matrix(np.asarray(s.torso_quat, dtype=np.float64)).T @ (
    np.asarray(point_w, dtype=np.float64) - s.torso_pos)


def smoothstep(u: float) -> float:
  u = min(max(u, 0.0), 1.0)
  return u * u * (3.0 - 2.0 * u)
