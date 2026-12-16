"""Repository-relative locations and the KW_RL_ROOT check (the only path logic of this repo).

Layout (repository root = parent of this folder):
  policies/   practice-tree layout (config/, assets/, tools/) + runs/ + kick_cmu_s3/   (K1_PRACTICE_ROOT default)
  motions/    reference motions read by the drivers
KW_RL_ROOT must point to the official course repository (lab-dream/kw_rl_termprj_2026) with its .venv
activated (``source "$KW_RL_ROOT/activate.sh"``); it provides k1_course, mjlab, MuJoCo and the robot model.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_ROOT = REPO_ROOT / "policies"
MOTIONS = REPO_ROOT / "motions"


def require_kw_rl_root() -> Path:
  value = os.environ.get("KW_RL_ROOT")
  if not value:
    raise SystemExit(
      "KW_RL_ROOT is not set. Clone https://github.com/lab-dream/kw_rl_termprj_2026 (commit "
      "6ebcef6b1016a73b18d10a312cba8c515a702a4d), run its setup.sh, then:\n"
      "  export KW_RL_ROOT=<path to that clone>\n  source \"$KW_RL_ROOT/activate.sh\"")
  root = Path(value).expanduser().resolve()
  if not (root / "mission/src/k1_course").is_dir():
    raise SystemExit(f"KW_RL_ROOT={root} is not the official course repository (mission/src/k1_course missing)")
  return root
