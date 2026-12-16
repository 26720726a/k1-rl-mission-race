# Third-party components

Nothing below is copied into this repository except where stated. License facts were read from the LICENSE files of
the local checkouts used to produce this work (first line of each file; full texts not compared).

## Required to run (not included — clone yourself)
| Component | Source | Pinned commit | License |
|---|---|---|---|
| Official course repo (course `k1_course`, mjlab task wiring, K1 robot model/meshes via its `third_party/`) | https://github.com/lab-dream/kw_rl_termprj_2026 | `6ebcef6b1016a73b18d10a312cba8c515a702a4d` | **No LICENSE file found in that repository** — therefore none of its files are redistributed here. |

Packages installed by the official `setup.sh` (mjlab 1.2.0, MuJoCo 3.5.0, torch, ...) keep their own licenses.
This repository adds only `onnxruntime` and `flatbuffers` (`requirements.txt`).

## Training (optional) — referenced, not included
| Component | Source | Commit used | License (from its LICENSE file) |
|---|---|---|---|
| cyclo_lab | https://github.com/ROBOTIS-GIT/cyclo_lab | `a44392325d2ccb250ba77ece3237b55ba1f206e1` | Apache-2.0 (+ `LICENSE-IsaacLab`, BSD-3-Clause) |
| submodule IsaacLab | https://github.com/isaac-sim/IsaacLab | `3c6e67bb5c7ada942a6d1884ab69338f57596f77` | BSD-3-Clause (+ LICENSE-mimic) |
| submodule IsaacLab-Arena | https://github.com/isaac-sim/IsaacLab-Arena | `aad4f25f44cc439c363c2b60f1fd170dfd10d2a5` | Apache-2.0 |
| submodule zenoh_ros2_sdk | https://github.com/ROBOTIS-GIT/zenoh_ros2_sdk | `be2c4d4595305a9c282fca09820a8b3bfb8076a3` | Apache-2.0 |
| submodule ai_sapiens | https://github.com/ROBOTIS-GIT/ai_sapiens | `611a070fad83d2a9ef9c1bc82213988450cf471c` | Apache-2.0 |

`training/overlay/` contains only files that are new relative to cyclo_lab; `training/patches/cyclo_lab.patch` is the
diff of the one modified upstream file. cyclo_lab's `.gitattributes` uses Git LFS for some assets (needs `git lfs`).

## Motion data
- CMU Graphics Lab Motion Capture Database: "The data used in this project was obtained from mocap.cs.cmu.edu. The
  database was created with funding from NSF EIA-0196217." (clip 74_06 and the raw BVH files in `motion_clip/bvh/cmu/`).
- NVIDIA Kimodo-generated clips (`jump_50_50`, `jump_60_130`, `falldown_front/side/back`) — stated by the repository
  author; the repository files themselves do not record this (unverified in-repo). Kimodo's license terms are TODO.
- `kick_left`, `kick_right`: hand-authored by the repository author.
- Conversion tooling referenced by `motion_clip/*.py` / `convert_cmu_npz.sh` (e.g. soma-retargeter, Apache-2.0 per its
  LICENSE) is not included.
