"""Entry yaw alignment between the same body for the CMU right kick (new file; nothing existing is edited).

``policies.SkillRunner.enter`` turns the reference so that its *pelvis* yaw matches the
robot's *torso* yaw.  For the skills listed here the robot *pelvis* yaw is matched to the
reference pelvis yaw instead, as the stage-2 training task does
(cyclo_lab .../k1_rev1/kick_cmu_s2/kick_command.py, align_policy_reference_yaw).
The two differ by the robot's waist angle at entry.  Every other skill is untouched.

Nothing happens on import; call ``install()`` (run_kick_view_pelvis.py, run_port_aligned.py
and skill_switch_aligned.py do).  The existing launchers keep the old alignment.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import policies  # noqa: E402

PELVIS_ALIGNED_SKILLS = ("MimicKickCMURight",)

_ORIGINAL_ENTER = policies.SkillRunner.enter


def _enter(self, s, command) -> None:
  _ORIGINAL_ENTER(self, s, command)
  skill = self.m.skill
  if skill.name not in PELVIS_ALIGNED_SKILLS or self.m.motion is None:
    return
  # the original enter() left the motion at its start time
  reference_yaw = policies.q_yaw(self.m.motion.quat())  # reference root = pelvis
  self.init_quat = policies.q_mul(policies.q_yaw(s.quat), policies.q_conj(reference_yaw))
  # history entries filled by the original enter() used the old alignment
  for k, (name, hist, scale, clip) in enumerate(skill.obs_terms):
    if name == "motion_anchor_ori_b":
      first = self._process(self._term(name, s, command), scale, clip)
      self.history[k] = [first] * hist


def install() -> None:
  if policies.SkillRunner.enter is not _enter:
    policies.SkillRunner.enter = _enter
    print(f"[port] entry yaw alignment pelvis <-> pelvis for: {', '.join(PELVIS_ALIGNED_SKILLS)}")


def uninstall() -> None:
  policies.SkillRunner.enter = _ORIGINAL_ENTER
