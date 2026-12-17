<h1 align="center">K1 RL Mission Race</h1>

<p align="center">
  <b>RL-based locomotion & motion skills for ROBOTIS AI Sapiens K1</b><br>
  Trained in Isaac Lab (cyclo_lab) · Autonomous mission run in MuJoCo
</p>

<p align="center">
  JiSeong KIM · Kwangwoon University, Robotics
</p>

<p align="center">
  <a href="https://26720726a.github.io/k1-rl-mission-race/"><img src="https://img.shields.io/badge/Project-Page-black?style=for-the-badge"></a>
  <a href="#demo"><img src="https://img.shields.io/badge/Demo-Video-red?style=for-the-badge"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick-Start-blue?style=for-the-badge"></a>
  <a href="reports/"><img src="https://img.shields.io/badge/Docs-Reports-green?style=for-the-badge"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB">
  <img src="https://img.shields.io/badge/MuJoCo-3.5.0-orange">
  <img src="https://img.shields.io/badge/Isaac%20Lab-cyclo__lab-76B900">
  <img src="https://img.shields.io/badge/License-Apache--2.0-lightgrey">
</p>

---

## Demo

Full official course, autonomous run (uncut).

https://github.com/user-attachments/assets/bd543eec-9bfd-4858-9406-a11c27d07ed2

## Overview

The K1 humanoid runs the official course (rough terrain → stairs → soccer shot → hurdles → bonus jump) by switching between skill policies. Each skill is a separate policy trained in Isaac Lab and deployed in MuJoCo.

```mermaid
flowchart LR
  A[Isaac Lab<br>cyclo_lab] -->|train skill policies| B[ONNX policies]
  B --> C[MuJoCo<br>official course]
  C --> D[Autonomous driver<br>section-based skill switching]
```

## Skills

| Skill | Method | Reference motion |
|---|---|---|
| Flat / Rough / Stairs / Hurdle | Reward-based RL (locomotion) | – |
| Soccer kick (right) | Motion imitation + goal reward | CMU mocap 74_06 |
| Jump (bonus hurdle) | Motion imitation | NVIDIA Kimodo (jump_60_130) |

Skill switching order in a run: Flat → Rough → Flat → Stairs → Flat → Kick → Flat → Hurdle → Flat → Jump → Flat

## Results

Headless evaluation on a clean clone (official course repo @ 6ebcef6b, CPU, seeds 0–4).

| Metric | Result |
|---|---|
| Course completion | 5 / 5 |
| Goal scored | 5 / 5 |
| Bonus hurdle cleared | 5 / 5 |
| Lap time (mean / min / max) | 112.30 s / 98.22 s / 122.62 s |
| Finish incl. bonus (mean) | 124.50 s |

Note: the headless log reports a fall after the bonus jump; in the viewer the robot lands and stays up. The cause of the log entry is not investigated yet.

---

# K1 RL Mission Race

> **요약 (한국어)**
> 1. ROBOTIS AI Sapiens K1 로봇의 보행·모션 스킬을 Isaac Lab(cyclo_lab)에서 학습하고, MuJoCo 공식 맵에서 구간별 스킬 전환으로 자율 주행합니다.
> 2. 이 레포는 학습된 ONNX 정책과 자율 주행 코드만 담고, 공식 코스 레포(kw_rl_termprj_2026)는 직접 clone 해야 합니다(아래 Quick Start).
> 3. `reports/` 문서 속 경로(`/home/...`, `~/rl_project`)는 작성 당시 로컬 기준입니다.

RL-based locomotion & motion skills for ROBOTIS AI Sapiens K1 — trained in Isaac Lab (cyclo_lab), autonomous mission run in MuJoCo


https://github.com/user-attachments/assets/bd543eec-9bfd-4858-9406-a11c27d07ed2

**Demo** — full official course, autonomous run (uncut, 1 seed)

## Quick Start

### Requirements
| Item | Value |
|---|---|
| OS | Ubuntu 24.04 (verified) |
| Python | 3.11 (created by the official `setup.sh` via [uv](https://docs.astral.sh/uv/)) |
| Key packages | mujoco 3.5.0, mjlab 1.2.0, onnxruntime 1.32.0 (pinned: official `requirements.lock.txt` + `requirements.txt` here) |
| Compute | Verified with `--device cpu` only; the GPU path was not part of the verification |
| Official repo | https://github.com/lab-dream/kw_rl_termprj_2026 at commit `6ebcef6b1016a73b18d10a312cba8c515a702a4d` (no license file → not redistributed here) |

### Install and run
```bash
# 1. official course repo, pinned commit, its own environment (same venv is reused)
git clone https://github.com/lab-dream/kw_rl_termprj_2026.git
cd kw_rl_termprj_2026
git checkout 6ebcef6b1016a73b18d10a312cba8c515a702a4d
./setup.sh                                  # needs uv; creates .venv (Python 3.11)
cd ..

# 2. this repository
git clone https://github.com/26720726a/k1-rl-mission-race.git
export K1_REPO="$PWD/k1-rl-mission-race"
export KW_RL_ROOT="$PWD/kw_rl_termprj_2026"

# 3. activate the official venv (it cds into mission/) and add the two extra packages
source "$KW_RL_ROOT/activate.sh"
uv pip install -r "$K1_REPO/requirements.txt"

# 4a. headless (no window), CPU; one run per seed (this is what was verified: seeds 0-4)
for s in 0 1 2 3 4; do
  python "$K1_REPO/sim/run_auto_s3_hurdle_fast.py" --kick-time-end 3.2 --section-times \
      --no-viewer --runs 1 --seed $s --device cpu --csv /tmp/k1_runs_$s.csv
done

# 4b. with the MuJoCo viewer (needs a display)
python "$K1_REPO/sim/run_auto_s3_hurdle_fast.py" --kick-time-end 3.2 --section-times
```
`KW_RL_ROOT` is checked at start-up (clear error if it is missing). Without `--csv` the lap log is written to
`sim/auto_s3_hurdle_fast_runs.csv` (git-ignored). `--kick-time-end 3.2` shortens the S3 kick motion
(deploy file default: 3.70 s). `--section-times` prints the time of each section. Defaults: flat legs 1.0 m/s, curve 0.8 m/s,
after the 3rd small hurdle 1.0 m/s (`--flat-speed`, `--curve-speed`, `--post-hurdle-speed`; `run_auto_s3_hurdle_fast.py` docstring).

### Verified results
Clean-room check on 2026-12-16: official repo freshly cloned at the pinned commit, `setup.sh` run, this repo cloned
into a separate directory, commands exactly as above (4a, seeds 0-4, `--device cpu`, Ubuntu 24.04, Python 3.11.16).
`strace` over all five runs showed **0** file opens under the author's original working directories.
Times are simulation seconds.

| Seed | Goal scored | Lap finished | Goal time | Lap time | Bonus (jump) finish | Wall hits |
|---|---|---|---|---|---|---|
| 0 | yes | yes | 79.08 | 110.06 | yes, 123.86 | 1 |
| 1 | yes | yes | 81.14 | 110.36 | yes, 124.16 | 0 |
| 2 | yes | yes | 92.26 | 122.62 | yes, 134.06 | 0 |
| 3 | yes | yes | 88.84 | 120.26 | yes, 131.64 | 0 |
| 4 | yes | yes | 71.14 | 98.22 | yes, 108.78 | 2 |

Lap completion 5/5, goal 5/5, bonus 5/5. Lap time: mean 112.30 s, min 98.22 s, max 122.62 s (bonus-finish mean 124.50 s).
Seed 0 gave the same lap time (110.06 s) in the author's original environment and in this clean-room check. Other machines were not tested.
A "[lap] fell at ..." line is printed after the bonus jump in every run, including the author's original run (cause not investigated); respawns were 0 in all five runs.

## Skills
All policies are exported ONNX actors under `policies/` (practice-tree layout: `policies/ai_sapiens_sim2real/assets/k1/...`).
Training-run names come from the local `SOURCE.txt` / run folders; fields not recorded are TODO.

| Skill (state) | Training method | Reference motion | Policy file |
|---|---|---|---|
| SkillFlat | reward-based RL (cyclo_lab velocity task `k1_rev1_velocity`, run `flat_10k-15k`, ckpt model_14997) | – | `policies/ai_sapiens_sim2real/assets/k1/locomotion/velocity/skill_flat/exported/policy.onnx` |
| SkillRough | reward-based RL (`k1_mission_rough`, run `rough_20k-25k`, model_24995) | – | `.../skill_rough/exported/policy.onnx` |
| SkillStairs | reward-based RL (`k1_mission_stairs_relh`, run `stairs_cmd03_34300-35k`, model_35000) | – | `.../skill_stairs/exported/policy.onnx` |
| SkillHurdle | reward-based RL (`k1_mission_hurdle_relh`, run `hurdle_relh_top_35k-40k`; driver docstring says "policy 38300") | – | `policies/runs/hurdle_relh/exported/policy.onnx` |
| SkillGetup | reward-based RL (`k1_getup`, model_5999, resumed from model_1000 of a first run); reset-pose tables built from the falldown clips (`motion_clip/build_getup_reset_table.py`) — loaded, not used in the auto run | falldown_front/side/back (Kimodo) — as reset poses | `.../skill_getup/exported/policy.onnx` |
| MimicKickCMURight (S3, model_12000) | mimic (motion tracking, stage 3 of 3-stage curriculum `kick_cmu` → `s2`/`s2b` → `s3`) | CMU mocap 74_06 (`cmu_kick_right_74_06_e154_k34`) | `policies/kick_cmu_s3/model_12000/policy.onnx` |
| MimicKickLeft | mimic | `kick_left` (hand-authored) — loaded, not used in the auto run | `.../mimic/kick_left/exported/policy.onnx` |
| MimicJump (jump130) | mimic (`jump130`, from scratch) | `jump_60_130` (Kimodo) | `policies/runs/jump130/exported/policy.onnx` |

## Autonomous run structure
Section → skill, as implemented in code (`sim/driver.py:172-182`, `sim/driver_s3_hurdle.py`, `sim/driver_kick_s3.py`):

| Section | Skill |
|---|---|
| Rough-terrain strip | SkillRough |
| Stairs | SkillStairs |
| Everything else on the way (flat legs, curve with fins) | SkillFlat |
| Under the ball (aligned entry gate: ±0.08 m, ±8°) | MimicKickCMURight (selector 203), then SkillFlat; one retry if the ball did not score (`--kick-retries`) |
| Return route, small-hurdle zone (entered inside the corridor, heading −y) | SkillHurdle at 0.4 m/s; otherwise SkillFlat |
| In front of the bonus hurdle (take-off distance from the `jump_60_130` clip) | MimicJump (selector 205), then walk to the bonus finish with SkillFlat |

The driver is `AutoDriver` in `sim/driver_s3_hurdle.py` (speeds replaced in `sim/driver_s3_hurdle_fast.py`); the official
`k1_course` follower supplies the route. Official course/referee code is imported from the official repo, not copied.

## Repository layout
```
sim/          autonomous-run code (entry: run_auto_s3_hurdle_fast.py) + kick_s3_deploy.yaml + repo_paths.py
policies/     8 ONNX policies + sim2real.yaml + skill config (K1_PRACTICE_ROOT default)
motions/      jump_60_130.csv, cmu_kick_right_74_06_e154_k34.npz (read by the drivers)
training/     cyclo_lab overlay + patch (reference only, not run-verified)
motion_clip/  clip sources (json, bvh, csv, npz) and conversion scripts
reports/      selected reports (docs/ = project page) (Korean, original text)
```
`reports/` was written locally: paths such as `/home/...` or `~/rl_project` inside **reports 의 경로는 작성 당시 로컬 기준**입니다 (not edited).

## Training (optional, not verified)
Needs Isaac Sim / Isaac Lab through cyclo_lab (Docker) and `git lfs`.
```bash
git clone https://github.com/ROBOTIS-GIT/cyclo_lab.git
cd cyclo_lab
git checkout a44392325d2ccb250ba77ece3237b55ba1f206e1
git submodule update --init --recursive      # see THIRD_PARTY.md for submodule commits
git lfs install && git lfs pull
cp -r ../k1-rl-mission-race/training/overlay/. .
git apply ../k1-rl-mission-race/training/patches/cyclo_lab.patch
```
Task registration lives in the patched `source/cyclo_lab/cyclo_lab/manager_based/mimic/config/k1_rev1/__init__.py`;
mission tasks (rough/stairs/hurdle/ball) are under `.../locomotion/velocity/config/k1_mission/` (see its README).
Exact training commands per skill: TODO (not collected in this repository). This was not executed during verification.

## Data sources
- The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217. (CMU clip 74_06.)
- Clips generated with NVIDIA Kimodo: `jump_50_50`, `jump_60_130`, `falldown_front`, `falldown_side`, `falldown_back` (stated by the author).
- Hand-authored clips: `kick_left`, `kick_right`.

## License
Apache-2.0 (`LICENSE`). Third-party components: `THIRD_PARTY.md`. The official course repo has no license file and is not included.
