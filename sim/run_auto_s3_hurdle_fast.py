"""FAST variant of run_auto_s3_hurdle.py (which is unchanged and still runs as before).

Same whole-course unattended run, but the driver is driver_s3_hurdle_fast.py: flat walking legs 1.0 m/s (official 0.6)
and the curve with fins after the stairs 0.8 m/s (official 0.4).  Everything else (kick, hurdles, jump, slow zones,
skill switching) is the same code.  Extra options:
  --flat-speed V         flat walking legs (default 1.0)
  --curve-speed V        curve with fins after the stairs (default 0.8)
  --post-hurdle-speed V  after the 3rd small hurdle, down to the jump staging point (default 1.0; original 0.5)
  --post-hurdle-taper M  slow down linearly from V to 0.5 m/s over the last M metres of that route, so the robot
                         arrives at the jump staging point at the original hand-over speed (default 1.0 m; 0 = off)
  --section-times [CSV]  print the time of every section and the lap per run (also written to CSV if given; new file)
  --selftest             check that --flat-speed 0.6 --curve-speed 0.4 --post-hurdle-speed 0.5 (taper 0 and 1) rebuild the official / original
                         routes exactly (and that the defaults change only the intended samples), then exit
Default referee CSV: official_port/auto_s3_hurdle_fast_runs.csv (not the original's CSV).

Original header follows.
Whole official course, unattended: ... -> S3 kick -> small hurdles (SkillHurdle) -> finish -> bonus jump (Jump130).

NEW FILE (copy of run_mission_s3.py, which is unchanged).  Same flow as run_port.py with the S3 kick deploy
(kick_s3_deploy.yaml) and the driver driver_s3_hurdle.py.  Nothing in the practice tree or the course repository
is written.

  source "$KW_RL_ROOT/activate.sh"
  python <repo>/sim/run_auto_s3_hurdle_fast.py --section-times                  # viewer (GUI)
  python <repo>/sim/run_auto_s3_hurdle_fast.py --no-viewer --runs 10 --seed 0 --device cpu \\
      --section-times <new csv> --record <new dir>                              # headless, logged

Own options (all others go to run_port.py unchanged; headless defaults to --fall respawn, README's own
statistics command, auto-respawn after 1 s):
  --deploy FILE          deploy file (default official_port/kick_s3_deploy.yaml)
  --kick-onnx FILE       other ONNX than the deploy file's
  --kick-time-end SEC    other time_end than the deploy file's (default: the file's, 3.70)
  --kick-accept-xy M     kick entry position tolerance (default 0.08)
  --kick-accept-yaw DEG  kick entry heading tolerance (default 8)
  --kick-retries N       extra kicks when the ball did not go in (default 1)
  --kick-miss-test DEG   TEST ONLY: first kick aimed DEG off the goal, to exercise the retry
  --seed N               course env seed (startup randomization and spawn noise)
  --record DIR           with --no-viewer: per-step log of every run into DIR (new directory)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import kick_align  # noqa: E402
import kick_s3_deploy  # noqa: E402


def make_recorder(base, directory: Path):
  """CourseController that also keeps what happens in every env."""
  import practice

  class Recorder(base):
    instance = None

    def __init__(self, env, policy, referee, drivers):
      super().__init__(env, policy, referee, drivers)
      Recorder.instance = self
      self.log = []
      self.qpos = []
      self.ep_last = np.zeros(self.n, int)

    def __call__(self, obs):
      u = self.u
      origins = u.scene.env_origins
      pos = (self.robot.data.root_link_pos_w - origins).cpu().numpy().astype(np.float64)
      yaw = self.robot.data.heading_w.cpu().numpy().astype(np.float64)
      ball = (self.ball.data.root_link_pos_w - origins).cpu().numpy().astype(np.float64)
      tilt_cos = (-self.robot.data.projected_gravity_b[:, 2]).cpu().numpy().astype(np.float64)
      ep = u.episode_length_buf.cpu().numpy().astype(int)
      wall = self.referee._wall_contact()
      retired = list(self.referee.retired)
      qpos = u.sim.data.qpos.detach().cpu().numpy().astype(np.float32).copy()
      actions = super().__call__(obs)  # referee, driver, policy for this state
      rows = []
      for i, d in enumerate(self.drivers):
        tm = self.referee.timers[i]
        z = float(pos[i, 2])
        ground = self.referee.c.ground_height(float(pos[i, 0]), float(pos[i, 1]))
        rows.append(dict(
          x=float(pos[i, 0]), y=float(pos[i, 1]), z=z, height=z - ground, yaw=float(yaw[i]),
          tilt_deg=float(np.degrees(np.arccos(np.clip(tilt_cos[i], -1, 1)))),
          ball_x=float(ball[i, 0]), ball_y=float(ball[i, 1]), wall=bool(wall[i]),
          ep=int(ep[i]), retired_before=bool(retired[i]), retired=bool(self.referee.retired[i]),
          status=tm.status, checkpoints=tm.checkpoints, cp=[v is not None for v in tm.cp_times],
          wall_hits=tm.wall_hits, fail_reason=tm.fail_reason, goal=tm.goal_scored,
          respawns=int(tm.respawns), fallen=self.referee.fallen_since[i] is not None,
          lap_time=float("nan") if tm.lap_time is None else float(tm.lap_time),
          bonus_time=float("nan") if tm.bonus_time is None else float(tm.bonus_time),
          t_start=float(tm.t_start) if tm.started else float("nan"),
          cp_t=[float("nan") if v is None else float(v) for v in tm.cp_times],
          skill=self.policy.envs[i].skill, phase=d.phase(),
        ))
      self.log.append(rows)
      self.qpos.append(qpos)
      return actions

    def save(self, meta: dict) -> None:
      keys = list(self.log[0][0])
      data = {k: np.array([[row[i][k] for i in range(self.n)] for row in self.log]) for k in keys
              if k not in ("fail_reason", "skill")}
      for k in ("fail_reason", "skill", "phase", "status"):
        data[k] = np.array([[str(row[i][k]) for i in range(self.n)] for row in self.log])
      np.savez_compressed(directory / "mission_log.npz", qpos=np.array(self.qpos),
                          origins=self.u.scene.env_origins.cpu().numpy(), **data)
      meta["drivers"] = [dict(
        entry=d.retry.entries or ([d.kick.entry] if d.kick.entry else []), kick_task_start=d.kick.t0,
        kick_end=d.kick.kick_end_t, bursts=d.kick.bursts, final_phase=d.phase(),
        kick_events=[[t, n, k] for t, n, k in d.retry.events], retry_reason=d.retry.retry_reason,
        scored_t=d.retry.scored_t, scored_attempt=d.retry.scored_attempt,
        events=[[t, n, k] for t, n, k in d.events],
        jump=d.jump.entry, jump_end_t=d.jump.end_t, jump_d_target=d.jump.d0, jump_y_target=d.jump.y_take,
        jump_phase=d.jump.phase) for d in self.drivers]
      meta["results"] = self.referee.results
      meta["kick_skill"] = practice.KICK_R
      (directory / "mission.json").write_text(json.dumps(meta, indent=1))

  return Recorder


def main():
  p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
  p.add_argument("--deploy", type=Path, default=kick_s3_deploy.DEFAULT_YAML)
  p.add_argument("--kick-onnx", type=Path)
  p.add_argument("--kick-time-end", type=float)
  p.add_argument("--kick-accept-xy", type=float, default=0.08)
  p.add_argument("--kick-accept-yaw", type=float, default=8.0)
  p.add_argument("--kick-retries", type=int, default=1)
  p.add_argument("--kick-miss-test", type=float, default=0.0)
  p.add_argument("--seed", type=int)
  p.add_argument("--record", type=Path)
  p.add_argument("--flat-speed", type=float, default=1.0)
  p.add_argument("--curve-speed", type=float, default=0.8)
  p.add_argument("--post-hurdle-speed", type=float, default=1.0)
  p.add_argument("--post-hurdle-taper", type=float, default=1.0)
  p.add_argument("--section-times", nargs="?", const="", default=None)
  p.add_argument("--selftest", action="store_true")
  p.add_argument("-h", "--help", action="store_true")
  a, rest = p.parse_known_args()
  if a.help:
    print(__doc__)
    sys.argv = [sys.argv[0], "--help"]
    import run_port

    return run_port.main()
  if "--teleop" in rest:
    sys.exit("this file drives by itself; remove --teleop")
  if a.record and "--no-viewer" not in rest:
    sys.exit("--record needs --no-viewer")
  if "--no-viewer" in rest and not any(x == "--fall" or x.startswith("--fall=") for x in rest):
    rest += ["--fall", "respawn"]
  if a.record and (a.record / "mission.json").exists():
    sys.exit(f"{a.record} already holds a recording")

  import driver as port_driver
  import practice
  import run_port

  cfg = kick_s3_deploy.apply(a.deploy, onnx=a.kick_onnx, time_end=a.kick_time_end)
  kick_align.install()
  import math

  import driver_kick_s3
  import driver_s3_hurdle_fast as driver_s3_hurdle  # the only switch to the fast driver (module-level names unchanged)
  import section_timing

  if a.selftest:
    import k1_course

    ok = driver_s3_hurdle.selftest(k1_course.CourseCfg())
    print(f"[auto-s3-fast] selftest: {'OK' if ok else 'MISMATCH'}")
    sys.exit(0 if ok else 1)
  driver_s3_hurdle.AutoDriver.flat_speed = a.flat_speed
  driver_s3_hurdle.AutoDriver.curve_speed = a.curve_speed
  driver_s3_hurdle.AutoDriver.post_hurdle_speed = a.post_hurdle_speed
  if a.post_hurdle_taper < 0:
    sys.exit("--post-hurdle-taper must be >= 0 (0 = off)")
  driver_s3_hurdle.AutoDriver.post_hurdle_taper = a.post_hurdle_taper
  if a.section_times is not None:
    section_timing.TimedDriver.configure(Path(a.section_times) if a.section_times else None)
    driver_s3_hurdle.make_driver = section_timing.wrap_factory(driver_s3_hurdle.make_driver, "fast")

  driver_kick_s3.ACCEPT_XY = a.kick_accept_xy
  driver_kick_s3.ACCEPT_YAW = math.radians(a.kick_accept_yaw)
  driver_s3_hurdle.AutoDriver.retries = a.kick_retries
  driver_s3_hurdle.AutoDriver.miss_test_deg = a.kick_miss_test
  port_driver.make_driver = driver_s3_hurdle.make_driver
  print(f"[auto-s3] FAST: flat legs {a.flat_speed} m/s, curve {a.curve_speed} m/s, "
        f"after hurdle 3 {a.post_hurdle_speed} m/s (taper {a.post_hurdle_taper} m)")
  print(f"[auto-s3] driver_s3_hurdle: kick accept +-{a.kick_accept_xy} m / +-{a.kick_accept_yaw} deg, "
        f"retries {a.kick_retries}, hurdle skill {practice.HURDLE}, jump {practice.JUMP} "
        f"(K1_PORT_JUMP={practice.JUMP_CHOICE})")
  if a.seed is not None:
    original_cfg = run_port.make_course_env_cfg

    def seeded(*args, **kwargs):
      env_cfg = original_cfg(*args, **kwargs)
      env_cfg.seed = a.seed
      return env_cfg

    run_port.make_course_env_cfg = seeded
  recorder = None
  if a.record:
    a.record.mkdir(parents=True, exist_ok=True)
    recorder = make_recorder(run_port.CourseController, a.record)
    run_port.CourseController = recorder
  if not any(x == "--csv" or x.startswith("--csv=") for x in rest):
    csv = a.record / "course_runs.csv" if a.record else HERE / "auto_s3_hurdle_fast_runs.csv"
    rest += ["--csv", str(csv)]
  sys.argv = [sys.argv[0], *rest]
  run_port.main()
  if recorder is not None:
    recorder.instance.save(dict(
      argv=rest, seed=a.seed, onnx=str(cfg["onnx"]), onnx_md5=kick_s3_deploy.md5(cfg["onnx"]),
      time_end=cfg["time_end"]))
    print(f"[auto-s3] recording in {a.record}")


if __name__ == "__main__":
  main()
