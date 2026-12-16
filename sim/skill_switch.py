"""Policy plug-in: ``make_policy(env, device)`` -> practice skills on the course.

  python run_port.py --teleop ...                                  (with the GUI)
  python scripts/run_course.py --policy <repo>/sim/skill_switch.py:make_policy \
                               --driver <repo>/sim/driver.py:make_driver

Each control step, per env: apply a pending skill request, build that skill's own
training observation from the course observation (gyro, gravity, joint pos/vel)
and the root orientation, run its ONNX, and convert the joint targets back into
the course action  a = (target - offset) / scale.

PD gains.  The course robot has fixed gains (76.5 / 22.3); the practice walking
and get-up policies were trained with 120 / 200 / 20 / 40.  ``gains`` selects:
  compensate  (default) leave the robot untouched; shift the 50 Hz position target
              so that the official PD gives the policy's PD torque at the start of
              each control step (between the 200 Hz substeps it is approximate)
  official    leave the robot untouched; targets are passed as they are
              (walking skills fall often, kept for comparison)
  practice    write the skill's kp / kd into the simulator model at run time, as
              the practice simulator does.  This changes the course robot's
              actuator gains (the repository marks the robot model PROTECTED).
Set it with ``run_port.py --gains`` or the environment variable K1_PORT_GAINS.
The kick / jump policies already use the official gains, so all three modes are
identical for them.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import policies  # noqa: E402
import practice  # noqa: E402
from port_state import PORT  # noqa: E402

GAIN_MODES = ("official", "compensate", "practice")
# Practice GUI: from a mimic skill, another skill is entered through SkillFlat
# (skill_gui.py route() == "via"); the intermediate state lasts about one
# mode_status period (0.1 s).
VIA_FLAT_STEPS = 5
# get-up auto return (off by default; the practice map has no automatic return)
GETUP_UPRIGHT_GZ = -0.94
GETUP_UPRIGHT_STEPS = 50


class _EnvState:
  def __init__(self):
    self.runner: policies.SkillRunner | None = None
    self.skill: str | None = None
    self.walk = practice.FLAT
    self.via: tuple[str, int] | None = None  # (target, steps left in flat)
    self.command = np.zeros(3)
    self.last_target = None  # last published joint target (robot order)
    self.last_kp = None
    self.last_kd = None
    self.blend_from = None  # (q, kp, kd)
    self.blend_step = 0
    self.fresh = True  # next entry blends from the measured pose
    self.upright = 0
    self.last_ep = -1


class SkillSwitchPolicy:
  def __init__(self, env, device, gains: str | None = None, stage: str | None = None,
               course=None):
    self.env, self.u, self.device = env, env.unwrapped, device
    self.gains = gains or PORT.gains or os.environ.get("K1_PORT_GAINS", "compensate")
    if self.gains not in GAIN_MODES:
      raise ValueError(f"gains must be one of {GAIN_MODES}, got {self.gains!r}")
    stage = stage or PORT.stage or os.environ.get("K1_PORT_STAGE", "3")
    self.n = self.u.num_envs
    self.dt = float(self.u.step_dt)
    self.course = course
    robot = self.u.scene["robot"]
    self.robot = robot
    joints = tuple(robot.joint_names)

    # obs["actor"] layout (names from the observation manager, not hard coded)
    om = self.u.observation_manager
    self.slices, start = {}, 0
    for name, dims in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
      size = int(np.prod(dims))
      self.slices[name] = slice(start, start + size)
      start += size
    for need in ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel"):
      if need not in self.slices:
        raise RuntimeError(f"course obs has no term '{need}': {list(self.slices)}")
    self.default_q = robot.data.default_joint_pos[0].detach().cpu().numpy().astype(np.float64)

    # course action term: target = offset + scale * action
    term = self.u.action_manager.get_term("joint_pos")
    names = list(getattr(term, "target_names", None) or term._target_names)
    if tuple(names) != joints:
      raise RuntimeError("course action joint order differs from the robot joint order")
    self.scale = self._per_joint(term._scale)
    self.offset = self._per_joint(term._offset)

    # official actuator gains and the model indices that hold them
    m = self.u.sim.mj_model
    ctrl = {}
    for act in robot.actuators:
      ids = act.global_ctrl_ids if hasattr(act, "global_ctrl_ids") else act.ctrl_ids
      for name, cid in zip(act.target_names, ids.tolist()):
        ctrl[name] = int(cid)
    self.ctrl_ids = np.array([ctrl[j] for j in joints])
    self.kp_off = np.array([m.actuator_gainprm[c, 0] for c in self.ctrl_ids], dtype=np.float64)
    self.kd_off = np.array([-m.actuator_biasprm[c, 2] for c in self.ctrl_ids], dtype=np.float64)
    if self.gains == "practice":
      self.u.sim.expand_model_fields(("actuator_gainprm", "actuator_biasprm"))
      self._ctrl_t = torch.as_tensor(self.ctrl_ids, device=self.u.device, dtype=torch.long)
      print("[port] gains=practice: writing per-skill kp/kd into the course robot's actuators "
            "(differs from the official robot model)")
    self._written: list[tuple | None] = [None] * self.n

    # ball / goal ground truth for policies with ball_position_b (course frame)
    self.torso_id = int(robot.find_bodies("torso_link")[0][0])
    self.ankle_id = int(robot.find_bodies("right_ankle_roll_link")[0][0])
    self.ball = self.u.scene["ball"] if "ball" in self.u.scene.entities else None
    if course is None:
      from k1_course import CourseCfg  # run_port.py always runs the default course

      course = CourseCfg()
    # centre of the goal mouth: the post line (k1_course/terrain.py _goal)
    self.goal_centre = np.array(
      [course.goal_centre_x, course.top_y1 + course.wall_thickness / 2, 0.0])

    # skills
    names = practice.STAGES[str(stage)]
    self.models = {}
    for name in names:
      sk = practice.load_skill(name)
      if abs(sk.step_dt - self.dt) > 1e-9:
        raise RuntimeError(f"{name}: step_dt {sk.step_dt} != course step_dt {self.dt}")
      self.models[name] = policies.SkillModel(sk, joints)
      print(f"[port] skill {sk.code} {name:15s} {sk.kind:6s} obs={self.models[name].actor.obs_size:3d} "
            f"{sk.onnx}")
    self.blend_time = practice.transition_duration()
    with PORT.lock:
      PORT.available = {n: mod.skill for n, mod in self.models.items()}
      PORT.gains_mode = self.gains
      PORT.requests.clear()
    self.envs = [_EnvState() for _ in range(self.n)]
    print(f"[port] gains={self.gains}  stage={stage}  blend={self.blend_time}s  envs={self.n}")

  # -------------------------------------------------------------------------
  def _per_joint(self, v) -> np.ndarray:
    if isinstance(v, torch.Tensor):
      v = v.detach().cpu().numpy()
      v = v[0] if v.ndim == 2 else v
    return np.broadcast_to(np.asarray(v, dtype=np.float64), (len(self.default_q),)).copy()

  def reset(self) -> None:
    self.envs = [_EnvState() for _ in range(self.n)]
    with PORT.lock:
      PORT.requests.clear()
      PORT.active.clear()

  def _sensors(self, x, quat, i, truth=None) -> policies.Sensors:
    s = self.slices
    return policies.Sensors(
      ang_vel=x[i, s["base_ang_vel"]].astype(np.float64),
      gravity=x[i, s["projected_gravity"]].astype(np.float64),
      q=x[i, s["joint_pos"]].astype(np.float64) + self.default_q,
      qd=x[i, s["joint_vel"]].astype(np.float64),
      quat=quat[i],
      **({k: (None if v is None else v[i]) for k, v in truth.items()} if truth else {}),
    )

  def _ground_truth(self) -> dict:
    """Per-env torso pose, ball centre and goal centre in the course frame."""
    d = self.robot.data
    origins = self.u.scene.env_origins
    np64 = lambda t: t.detach().cpu().numpy().astype(np.float64)  # noqa: E731
    ball = None
    if self.ball is not None:
      ball = np64(self.ball.data.root_link_pos_w - origins)
    return {
      "torso_pos": np64(d.body_link_pos_w[:, self.torso_id] - origins),
      "torso_quat": np64(d.body_link_quat_w[:, self.torso_id]),
      "ball_pos": ball,
      "goal_centre": np.tile(self.goal_centre, (self.n, 1)),
    }

  def _report_ball_entry(self, runner: policies.SkillRunner, i: int,
                         s: policies.Sensors) -> None:
    """Print how the robot stands relative to the ball when a ball skill starts."""
    pre = f"[env {i:02d}] " if self.n > 1 else ""
    if runner.ball_entry is None:
      print(f"{pre}[port] WARNING: no ball: ball_position_b / goal_position_b use the "
            "training values (params.fallback_b) for this episode")
      return
    ball = runner.ball_entry
    d = self.robot.data
    ankle = (d.body_link_pos_w[i, self.ankle_id] - self.u.scene.env_origins[i]).cpu().numpy()
    w, x, y, z = s.quat
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    rel = ball[:2] - ankle[:2]
    ahead = rel[0] * np.cos(yaw) + rel[1] * np.sin(yaw)
    right = rel[0] * np.sin(yaw) - rel[1] * np.cos(yaw)
    turn = float("nan")  # no goal known
    if runner.goal_centre_entry is None:
      print(f"{pre}[port] WARNING: no goal: goal_position_b uses the training value")
    else:
      to_goal = runner.goal_centre_entry[:2] - ball[:2]
      turn = np.degrees(yaw - np.arctan2(to_goal[1], to_goal[0]))
      turn = (turn + 180.0) % 360.0 - 180.0
    b = policies.in_torso_frame(s, ball)
    ref = runner.m.skill.obs_params["ball_position_b"]["fallback_b"]
    # training (kick_cmu_env_cfg.py): ball 0.707 ahead / 0.155 right of the start
    # right ankle; start heading 3.25 deg right of the ball -> goal direction
    print(f"{pre}[port] kick entry: ball from right ankle ahead {ahead:+.3f} right {right:+.3f} m "
          f"(training +0.707 +0.155); heading - goal direction {turn:+.1f} deg (training -3.2); "
          f"ball in torso frame ({b[0]:+.3f}, {b[1]:+.3f}, {b[2]:+.3f}), training reference "
          f"({ref[0]:+.3f}, {ref[1]:+.3f}, {ref[2]:+.3f})")

  def _clip_command(self, skill: practice.Skill, cmd) -> np.ndarray:
    r = skill.ranges
    if not r:
      return np.zeros(3)
    return np.array([np.clip(cmd[k], *r[a]) for k, a in
                     enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z"))], dtype=np.float64)

  def _enter(self, st: _EnvState, i: int, name: str, s: policies.Sensors) -> None:
    model = self.models[name]
    prev = st.command if model.skill.ranges else np.zeros(3)
    st.runner = policies.SkillRunner(model)
    st.runner.enter(s, prev)
    if st.fresh or st.last_target is None:
      st.blend_from = (s.q.copy(), model.kp.copy(), model.kd.copy())
      st.fresh = False
    else:
      st.blend_from = (st.last_target.copy(), st.last_kp.copy(), st.last_kd.copy())
    st.blend_step = 0
    st.upright = 0
    if st.skill != name:
      pre = f"[env {i:02d}] " if self.n > 1 else ""
      print(f"{pre}[port] skill -> {model.skill.label} ({name})")
    if st.runner.uses_ball:
      self._report_ball_entry(st.runner, i, s)
    st.skill = name
    if not model.skill.is_mimic and name != practice.GETUP:
      st.walk = name

  def __call__(self, obs) -> torch.Tensor:
    x = obs["actor"].detach().cpu().numpy()
    quat = self.robot.data.root_link_quat_w.detach().cpu().numpy().astype(np.float64)
    ep = self.u.episode_length_buf.detach().cpu().numpy()
    truth = self._ground_truth()
    actions = np.zeros((self.n, len(self.default_q)), dtype=np.float32)
    kp = np.tile(self.kp_off, (self.n, 1))
    kd = np.tile(self.kd_off, (self.n, 1))

    for i in range(self.n):
      st = self.envs[i]
      with PORT.lock:
        restarted = i in PORT.restarted
        respawned = i in PORT.respawned
        PORT.restarted.discard(i)
        PORT.respawned.discard(i)
      if restarted or (st.last_ep >= 0 and ep[i] < st.last_ep):  # new run -> flat
        st = self.envs[i] = _EnvState()
        with PORT.lock:
          PORT.requests.pop(i, None)
      st.last_ep = int(ep[i])

      if respawned:
        # The observation is from before the teleport and the controller zeroes
        # this action anyway: drop any motion skill and start the walking skill
        # on the next, fresh observation.
        walk = st.walk
        st = self.envs[i] = _EnvState()
        st.walk, st.last_ep = walk, int(ep[i])
        with PORT.lock:
          PORT.requests[i] = walk
          PORT.active[i] = walk
          PORT.command[i] = (0.0, 0.0, 0.0)
        mod = self.models[walk]
        kp[i], kd[i] = mod.kp, mod.kd
        continue

      s = self._sensors(x, quat, i, truth)
      with PORT.lock:
        req = PORT.requests.pop(i, None)
      if req is not None and req in self.models:
        cur = self.models[st.skill].skill if st.skill else None
        if cur is not None and cur.is_mimic and req != practice.FLAT:
          st.via = (req, VIA_FLAT_STEPS)
          self._enter(st, i, practice.FLAT, s)
        else:
          st.via = None
          self._enter(st, i, req, s)
      elif st.via is not None:
        target, left = st.via
        if left <= 1:
          st.via = None
          self._enter(st, i, target, s)
        else:
          st.via = (target, left - 1)
      if st.runner is None:
        self._enter(st, i, st.walk, s)

      skill = self.models[st.skill].skill
      st.command = self._clip_command(skill, x[i, self.slices["velocity_commands"]])
      out = st.runner.step(s, st.command)
      if out is None:  # motion finished -> practice on_complete (SkillFlat)
        done = skill.on_complete if skill.on_complete in self.models else practice.FLAT
        st.via = None
        self._enter(st, i, done, s)
        skill = self.models[st.skill].skill
        st.command = np.zeros(3)
        out = st.runner.step(s, st.command)
      _, target = out
      model = self.models[st.skill]

      # 0.1 s blend of position target and gains (policy_action_transition),
      # evaluated at the middle of each 20 ms control step.
      u = 1.0 if self.blend_time <= 0 else (st.blend_step * self.dt + 0.5 * self.dt) / self.blend_time
      a = policies.smoothstep(u)
      q0, kp0, kd0 = st.blend_from
      q_cmd = (1 - a) * q0 + a * target
      kp_cmd = (1 - a) * kp0 + a * model.kp
      kd_cmd = (1 - a) * kd0 + a * model.kd
      st.blend_step += 1
      st.last_target, st.last_kp, st.last_kd = q_cmd, kp_cmd, kd_cmd

      send = q_cmd
      if self.gains == "compensate":
        send = (s.q + (kp_cmd / self.kp_off) * (q_cmd - s.q)
                + ((self.kd_off - kd_cmd) / self.kp_off) * s.qd)
      elif self.gains == "practice":
        kp[i], kd[i] = kp_cmd, kd_cmd
      actions[i] = (send - self.offset) / self.scale

      if st.skill == practice.GETUP and PORT.getup_auto_return:
        st.upright = st.upright + 1 if s.gravity[2] < GETUP_UPRIGHT_GZ else 0
        if st.upright >= GETUP_UPRIGHT_STEPS:
          PORT.request_skill(practice.FLAT, i, from_user=False)

      with PORT.lock:
        PORT.active[i] = st.skill
        PORT.walk[i] = st.walk
        PORT.command[i] = tuple(float(v) for v in st.command)

    if self.gains == "practice":
      self._write_gains(kp, kd)
    return torch.from_numpy(actions).to(self.device)

  def _write_gains(self, kp: np.ndarray, kd: np.ndarray) -> None:
    model = self.u.sim.model
    for i in range(self.n):
      key = (kp[i].tobytes(), kd[i].tobytes())
      if key == self._written[i]:
        continue
      self._written[i] = key
      p = torch.as_tensor(kp[i], device=self.u.device, dtype=torch.float32)
      d = torch.as_tensor(kd[i], device=self.u.device, dtype=torch.float32)
      model.actuator_gainprm[i, self._ctrl_t, 0] = p
      model.actuator_biasprm[i, self._ctrl_t, 1] = -p
      model.actuator_biasprm[i, self._ctrl_t, 2] = -d


def make_policy(env, device):
  return SkillSwitchPolicy(env, device)
