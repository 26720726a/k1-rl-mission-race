# 공식 맵 이식: 설치 · 분석 · 구현 · 검증 (2026-11-27)

표기: **[확인]** 소스·설정·실행으로 확인 / **[추정]** / **[미확인]**.
경로 약어: `OFF` = `~/rl_project/official/kw_rl_termprj_2026`, `AIS` = `~/rl_project/ai_sapiens`, `S2R` = `AIS/ai_sapiens_sim2real`, `CYC` = `~/rl_project/cyclo_lab`, `PORT` = `~/rl_project/official_port`, `K1C` = `OFF/mission/src/k1_course`, `CM` = `OFF/third_party/cyclo_mjlab/source`.
파일명은 작업 지시에 적힌 이름을 따랐다(CLAUDE.md 의 `<YYYYMMDD>_<주제>.md` 규칙과 다름).

## 0. 현재 상태와 결정이 필요한 것

| 단계 | 상태 |
|---|---|
| 1. 설치 | 완료. `pytest -q tests` 17 passed [확인] |
| 2. 분석 | 이 문서 1~3절 |
| 3. 구현 | `PORT/` 에 새 파일만 작성. 헤드리스 점검 완료(5절) |
| 4-1. 평지 teleop 검증 | **사용자 확인 대기** (6절 명령) |
| 4-2 ~ 4-5 | 4-1 확인 후 진행. 명령은 6절에 미리 기록 |

**먼저 알아야 할 것**
1. **보행·기상 정책은 PD 게인이 공식 로봇과 다르다** [확인]. 그대로 넣으면 평면에서도 32개 중 20개가 넘어졌다. 기본값은 로봇을 바꾸지 않는 `compensate` 방식이다(3.2절).
2. **연습용 맵에는 자동 드리블 코드가 없다** [확인] (2.6절). `PORT/driver.py` 의 자동 드리블은 새로 만든 것이다.
3. **기상 정책(v1)은 이 시험에서 한 번도 일어서지 못했다**(0/16, 앞·뒤 모두). 연습용 학습 지표와 일치하는 자세다(5.3절).
4. 기상은 연습용에서 mimic 이 아니라 보행형 정책이고 **자동 복귀가 없다** [확인]. 기본값은 연습용과 같이 수동 복귀다(`--getup-auto-return` 으로 켤 수 있음).
5. 연습용 GUI 에서 기상(206)은 현재 "동작 스킬 2" 칸에 있다(`AIS/tools/skill_gui.yaml:51`). 이식 GUI 는 지시대로 "동작 스킬: 기상 / 동작 스킬 2: 오른발 킥·왼발 킥·점프" 로 만들었다.

## 1. (a) 공식 레포 규격 (커밋 `6ebcef6`)

### 1.1 actor obs 80차원 [확인: `OFF/README.md:357-367`, `CM/tasks/velocity/velocity_env_cfg.py:57-72`, 실행 시 observation manager 출력]
| 구간 | 항 | 크기 | 비고 |
|---|---|---|---|
| 0–2 | base_ang_vel | 3 | `robot/imu_ang_vel` 센서 |
| 3–5 | projected_gravity | 3 | |
| 6–8 | velocity_commands | 3 | CourseController 가 덮어씀 (`K1C/controller.py:116-121`) |
| 9–10 | gait_phase | 2 | sin, cos |
| 11–33 | joint_pos − default | 23 | |
| 34–56 | joint_vel | 23 | |
| 57–79 | actions(직전) | 23 | |
- history 1, scale 없음. course env(play 설정)에서 관측 노이즈 꺼짐 (`CM/tasks/velocity/config/k1_rev1/env_cfgs.py:238`; 실행 시 `enable_corruption=False`).
- **gait phase**: 주기 0.6 s (`velocity_env_cfg.py:61-68`), 각도 = `(episode_length_buf × step_dt) mod 0.6`; `|v_xy| + |wz| ≤ 0.1` 이면 (0, 0) (`CM/tasks/velocity/mdp/observations.py:29-53`).

### 1.2 관절 순서 · default pose · action scale [확인]
- 순서(23): 왼다리(hip pitch, roll, yaw, knee, ankle pitch, roll), 오른다리(동일), waist yaw, 왼팔(shoulder pitch, roll, yaw, elbow, wrist roll), 오른팔(동일) (`OFF/README.md:373`, 실행 시 `robot.joint_names`, action term 순서 동일).
- default pose (`CM/assets/robots/robotis_k1/k1_rev1.py:68-81`): hip pitch −0.3, knee 0.63, ankle pitch −0.33, elbow 0.95, shoulder pitch 0.2, shoulder roll ±0.2, 나머지 0. 루트 높이 0.78.
- action scale = `0.25 × effort_limit / stiffness` (`k1_rev1.py:231-243`): 다리(pitch/roll/yaw/knee)·ankle pitch·waist 0.3167, ankle roll·팔 0.530. 목표 = default + scale × action. `clip_actions = None` (실행 시 rl cfg 값).
- PD: kp/kd = 76.45/4.87 (다리·ankle pitch·waist), 22.30/1.42 (ankle roll·팔). 토크 한계 96.864 / 47.277, armature 0.01937 / 0.00565 (`k1_rev1.py:55-133`, 실행 시 mj_model 값). `BuiltinPositionActuator`, `ctrllimited=False`.
- 파일 머리말: 로봇 모델은 **[PROTECTED]** (`k1_rev1.py:1-2`), README "모든 팀이 같은 로봇·시뮬레이터" (`OFF/README.md:306`).

### 1.3 제어 주기 [확인]
정책 50 Hz(`step_dt` 0.02), 물리 200 Hz(timestep 0.005, decimation 4), integrator implicitfast (`OFF/README.md:375`, 실행 시 값).

### 1.4 한 control step (`K1C/controller.py:101-126`) [확인]
`referee.step()` → restarted 면 `driver.reset()`, respawned 면 `driver.on_respawn()`(있을 때) → respawn 이 아닌 env 만 `driver.command(state)` → 명령을 command term 과 `obs["actor"]` 에 씀 → `policy(obs)` → respawn env 의 action 을 0 으로.

### 1.5 플러그인 지점 [확인]
| 지점 | 형식 | 근거 |
|---|---|---|
| `--policy file.py:fn` | `make_policy(env, device) -> policy(obs) -> (N,23)` | `K1C/policy.py:72-91`, `scripts/run_course.py:92` |
| `--driver file.py:fn` | `make_driver(course, env_id)` → `reset()`, `command(state)->(vx,vy,wz)`, 선택 `on_respawn()` | `run_course.py:120-121`, `controller.py:101-113` |
| `CourseState` | env_id, t, dt, x, y, z, yaw, ball_x, ball_y, lap_status, checkpoints (course 좌표) | `controller.py:26-45` |
| `extra_hud(env_idx)->[(label,value)]` | 좌하단 표시 | `K1C/viewer.py:36-60` |
| `key_callback(keycode)` | 뷰어 스레드에서 호출. R 은 respawn 이 가로챔 | `viewer.py:62-66`, mjlab `viewer/native/viewer.py` (`Enter, Space, - = , . P R A →` 사용) |

### 1.6 course env 의 시작 시 랜덤화 [확인: 실행 시 event manager]
startup 이벤트 `foot_friction`(0.3~1.2, `velocity_env_cfg.py:159-168`), `encoder_bias`(±0.015 rad), `base_com`(torso) 이 course env 에도 남아 있다. 실행마다 값이 달라지는지(seed 처리)는 [미확인].

## 2. (b) 연습용 맵 쪽 현재 구성 (읽기만 함)

### 2.1 스킬 GUI [확인]
- `AIS/tools/skill_gui.py`: ROS `KeyboardInput` 을 20 Hz 로 발행. 버튼 = selector 코드 + input_code 4 두 샘플(`:307-331, 355-374`). 속도는 정규화 −1~1, 0.1 단계(`:333-338`, `S2R/config/teleop/keyboard_mission.yaml:9`), 스킬 버튼을 누르면 속도 0(`:311`).
- 칸: 코드 범위(보행 100~199, 동작 200~209) + 커스텀 `groups`(`skill_gui.yaml:42-51`). 현재: 보행 평지·험지·계단 / 동작 스쿼트·댄스1·댄스2 / 동작 스킬 2 오른발 킥(203)·왼발 킥(204)·점프(205)·기상(206).
- mimic 실행 중 다른 스킬 → 평지 경유(`skill_gui.py:162-183`).

### 2.2 정책 파일 (md5 앞 8자리, 2026-11-27 시점) [확인: md5 = 학습 런 `exported/policy.onnx`]
`S2R/assets/k1/` 아래, 학습 런은 `CYC/logs/rsl_rl/` 아래.
| 스킬(코드) | asset | 학습 런 | md5 |
|---|---|---|---|
| 평지(100) | `locomotion/velocity/skill_flat` | `k1_rev1_velocity/2026-11-18_16-31-36_flat_10k-15k` | 794c3f92 |
| 험지(101) | `.../skill_rough` | `k1_mission_rough/2026-11-18_23-48-09_rough_20k-25k` | 99209ea1 |
| 계단(102) | `.../skill_stairs` | `k1_mission_stairs_relh/2026-11-21_13-24-27_stairs_cmd03_34300-35k` | 9af98f27 |
| 기상(206) | `.../skill_getup` (v1) | `k1_getup/2026-11-25_00-57-58_getup_v1_resume` | bb286254 |
| 오른발 킥(203) | `mimic/kick_right` | `cyclo_mimic_k1_rev1_kickright/2026-11-21_22-29-24` | 5354a582 |
| 왼발 킥(204) | `mimic/kick_left` | `cyclo_mimic_k1_rev1_kickleft/2026-11-22_02-50-42` | e5aaae8c |
| 점프(205) | `mimic/jump` | `cyclo_mimic_k1_rev1_jump/2026-11-23_22-57-21` | d62a95e5 |

### 2.3 보행형 정책(평지·험지·계단·기상) [확인]
- obs 390 = 항별 history 5(오래된→최신) 를 항 순서로 이어붙임: base_ang_vel(3), projected_gravity(3), velocity_commands(3), joint_pos−default(23), joint_vel(23), 직전 raw action(23). gait phase 없음 (`skill_flat/params/sim2real.yaml:156-190`, `S2R/include/.../observation_term_cfg.hpp:60-137`).
- 정책 관절 순서는 좌우 교차(left_hip_pitch, right_hip_pitch, waist_yaw, …) (`sim2real.yaml:1-24`). 로봇 순서(`k1_mission_config.yaml:1-24`)는 공식과 같다.
- action: 목표 = offset(default) + 0.25 × action. default: hip pitch −0.18, knee 0.36, ankle pitch −0.18, shoulder roll ±0.25, elbow 0.95, wrist ±0.15.
- PD: hip·waist 120/3, knee 200/5, ankle 20/2, 팔 40/2. armature 는 학습(Isaac) 0.01 (`CYC/source/cyclo_lab/cyclo_lab/assets/robots/K1_rev1.py:87-193`, 네 런의 `params/env.yaml` actuator 블록 md5 동일). 연습용 MuJoCo 의 `k1.xml` 은 공식 레포의 것과 같은 파일(diff 없음)이라 armature 는 0.0194/0.0056.
- 속도 범위(`sim2real.yaml:142-148`): 평지 vx −0.5~1.0, vy ±0.3, wz ±1.0 / 험지 0~0.8, ±0.2, ±0.5 / 계단 0~0.5, ±0.1, ±0.5 / 기상 0.
  - 계단 asset 의 `lin_vel_x [0.0, 0.5]` 는 학습 런의 `[0.3, 0.5]` 와 다르다. 이식은 연습용 GUI 가 읽는 asset 값을 그대로 쓴다.

### 2.4 mimic 정책(킥 L/R·점프) [확인]
- obs 124, history 1: motion_command(참조 관절 위치 23 + 속도 23), motion_anchor_ori_b(6), base_ang_vel(3), joint_pos−default(23), joint_vel(23), last_action(23) (`jump/params/sim2real.yaml:150-182`, `S2R/src/observation/observations.cpp:96-239`).
- default: hip pitch −0.3, knee 0.63, ankle pitch −0.33, **elbow 0.6**, shoulder roll ±0.2, wrist 0. scale 0.317 / 0.53. PD 76.5/4.87, 22.3/1.42 → **공식 게인과 같음**.
- 참조 모션: CSV(루트 pos, quat xyzw, 관절은 로봇 순서), 50 fps, 선형 보간 + 전방 차분 속도 (`src/policy/motion_reference.cpp:42-235`). 진입 시 로봇 torso yaw 에 정렬, 창이 끝나면 `SkillFlat` (`mimic_policy_runtime.cpp:90-113`, `k1_mission_config.yaml:33-37`).

### 2.5 전환·제어 [확인]
- 전환 시 관측 history·last_action 초기화(`policy_runtime.cpp:91-98, 132-143`), 위치·kp·kd 를 0.1 s smoothstep blend (`k1_mission_config.yaml:26-28`, `include/.../command_transition.hpp`).
- 속도: 정규화 입력 × 활성 스킬 범위 (`policy_runtime.cpp:198-220`, `axis_range.hpp:59-66`).
- 시뮬: actuator `biasprm` 을 명령의 kp/kd 로 매 step 덮어씀(암시적 PD) (`AIS/ai_sapiens_mujoco/src/mujoco_simulation.cpp:81-92, 216-229`), timestep 0.002, 비동기 1 kHz 루프 (`reports/jump_gui_failure_diag.md:21`).

### 2.6 자동 드리블 · 공 위치 [확인]
- **자동 드리블 구현 없음.** `AIS`·`CYC/source` 검색 결과는 문서와 옛 GUI 백업의 "준비 중" 버튼뿐이다(`reports/model_structure_survey.md:34` 와 동일). 현재 GUI 에는 그 버튼도 없다.
- 정책·sim2real 은 공 위치를 읽지 않는다(킥은 open-loop, `skill_gui.yaml` 안내문). 공 위치 토픽(`/kick_probe/ball_pose`)은 킥 시험용 별도 하드웨어 플러그인에만 있었다(`reports/kick_ball_test2.md` 3절).
- 공 랜덤 스폰은 맵 생성기(`AIS/mission_map/gen_mission.py:90-104`). 지시대로 가져오지 않았다.

## 3. (c) 비교와 변환

### 3.1 정책별 표
| 항목 | 평지·험지·계단·기상 | 킥 L/R·점프 |
|---|---|---|
| obs 차원 | 불일치 390↔80 → `policies.py` 가 course obs 의 gyro·gravity·q·qd 로 재구성(history 5) | 불일치 124↔80 → 같은 방법 + 참조 모션 + pelvis quat(`robot.data.root_link_quat_w`) |
| gait phase | 사용 안 함(공식 항 무시) | 사용 안 함 |
| 관절 순서 | 불일치(교차) → 이름으로 재배열 | 불일치(교차) → 이름으로 재배열 |
| default pose | 불일치(hip −0.18, knee 0.36, ankle −0.18, shoulder roll ±0.25, wrist ±0.15) → obs 는 정책 default 기준으로 다시 계산 | elbow 만 불일치(0.6↔0.95) → 동일 방법 |
| action scale·offset | 불일치(0.25) → 목표각 계산 후 `a = (목표 − 공식 offset) / 공식 scale` | 수치상 일치(0.317/0.53, 반올림). offset 은 elbow 불일치 → 동일 변환 |
| PD 게인 | **불일치** → 3.2절 | 일치 |
| 토크 한계 | 일치(96.864 / 47.277) | 일치 |
| armature | 학습(Isaac) 0.01 ↔ 공식 0.0194/0.0056. 연습용 MuJoCo 도 공식과 같음 | 일치 |
| 제어 주기 | 일치(50 Hz) | 일치(50 Hz) |
| 물리 timestep | 공식 0.005, 연습용 0.002, 학습 0.005 → 변환 불가(시뮬 고정) | 같음 |
| 발 마찰·센서 지연 | 공식은 발 마찰 0.6 에 시작 시 랜덤화. 연습용 장면의 마찰 값은 [미확인]. 연습용은 1~2 ms 지연, 공식 루프는 지연 항 없음(관측 delay 0) | 같음. 점프는 지연에 민감(`jump_gui_failure_diag.md` 0절) |
| 속도 명령 | 범위 불일치 → 스킬 범위로 clip(teleop 은 연습용과 같은 환산) | 없음 |

### 3.2 PD 게인 처리 (`--gains`, `PORT/skill_switch.py`)
| 방식 | 내용 | 공식 로봇 변경 |
|---|---|---|
| `compensate` (**기본**) | 50 Hz 마다 `q_send = q + (kp/kp_off)(q_tgt − q) + ((kd_off − kd)/kp_off)·qd`. step 시작 시점의 토크가 정책 PD 와 같다. 200 Hz substep 사이에서는 근사 | 없음 (action 만 다름) |
| `practice` | 실행 중 `sim.model.actuator_gainprm/biasprm` 을 스킬 게인으로 덮어씀. 연습용 시뮬과 같은 방식 | **있음.** 파일은 안 바꾸지만 PROTECTED 로봇의 게인이 달라진다 |
| `official` | 변환 없이 목표각만 전달 | 없음. 비교용 |
- `practice` 를 평가에 써도 되는지는 [미확인] — README 문구상 로봇 변경에 해당할 가능성이 커 보인다 [추정]. 쓰려면 담당 교수/조교 확인이 필요하다.
- `compensate` 가 규정상 허용되는지도 명시 규정은 없다 [미확인]. 정책 출력(action)만 계산하고 q·qd 는 관측에 있는 값이다.

## 4. 구현 (`PORT/`, 전부 새 파일)
| 파일 | 내용 |
|---|---|
| `practice.py` | 연습용 설정·정책·모션을 **읽기 전용**으로 로드(`K1_PRACTICE_ROOT` 로 경로 변경 가능). 연습용 asset 을 바꾸면 이식 동작도 바뀐다 |
| `policies.py` | 정책별 ONNX, obs 재구성, history, 모션 참조, 목표각 (C++ 이식) |
| `skill_switch.py` | `make_policy(env, device)`: 스킬 전환, mimic 종료 → 평지, 평지 경유 0.1 s, 0.1 s blend, 게인 방식, respawn/새 run 처리, action 역변환 |
| `driver.py` | `make_driver(course, env_id)`: teleop(GUI 속도) + `DribbleTask`; 무인(`auto`) 은 공식 `CourseFollower` 의 공 작업을 드리블로 바꾸고 구간별 보행 스킬 선택 |
| `port_state.py` | 정책·드라이버·GUI 공유 상태 |
| `gui.py` | 연습용 GUI 배치의 별도 창. venv Tk 는 Xft 가 없어(한글 글꼴 불가) `/usr/bin/python3` 별도 프로세스로 띄우고 파이프로 통신 |
| `run_port.py` | `run_course.py` 와 같은 흐름, `CourseController`·`Referee` 그대로 사용, `extra_hud`·`key_callback` 연결 |
| `checks/*.py` | 점검 스크립트(5절) |

**연습용과 다른 점**
- Damping·준비 자세 버튼, 스쿼트·댄스 버튼 없음. "리스폰", "자동 드리블" 버튼 추가.
- ROS 상태 머신 대신 파이썬 전환. blend 는 1 kHz 가 아니라 50 Hz(각 step 중간값)로 계산.
- 연습용의 action 크기 한계 검사(`policy_runtime.cpp:283-293`)와 입력 타임아웃 → Damping 은 이식하지 않음.
- GUI 창을 닫으면 Damping 대신 속도 0.
- 자동 드리블, 무인 모드의 구간별 스킬 선택은 **새 코드**(수치는 `driver.py` 상단·`section_skill`). 드리블을 켜면 평지 스킬로 바꾼다.
- respawn 하면 직전 보행 스킬로 돌아가고 동작 스킬은 중단. Enter(새 run)는 평지.
- 뷰어 키: PageUp/PageDown 보행 모드, End 자동 드리블(teleop).
- CSV 의 `mode` = teleop / custom, `policy` = `port-s<단계>-<게인>`.

**공식 `run_course.py` 로도 연결 가능** [확인: 헤드리스 2 run, CP1 통과 후 30 s 제한 DNF, CSV 기록]:
`python scripts/run_course.py --policy ~/rl_project/official_port/skill_switch.py:make_policy --driver ~/rl_project/official_port/driver.py:make_driver` (이 경로는 GUI 없음, 무인 모드).

## 5. 구현 점검 결과 (헤드리스. 4단계 검증을 대신하지 않음)

### 5.1 관측·action 이식 정확도 [확인]
`checks/check_against_practice_logs.py`: 연습용 sim2real 의 tick 로그(`reports/jump_gui_diag/{t00,gui_test,hl_w2/t01,hl_w2/t10}`)의 센서 값을 넣어 비교. 평지 413~418 tick × 4, 점프 123 tick × 4.
- 최대 오차: obs ≤ 3e-7, action ≤ 3e-6, 목표각 ≤ 8e-7.
- 점프는 로그 당시 정책(`policy_20000.onnx.bak`, ee7ee1bd) 사용. 현재 점프 정책(d62a95e5)과는 action 이 다르다(정상).
- 입력으로 준 값: projected_gravity·velocity command 는 로그의 값(gravity 는 quat 로 재계산해 ≤ 2e-7 일치). 험지·계단·기상·킥은 같은 코드 경로지만 로그가 없어 대조 [미확인].

### 5.2 평면에서 보행 (`checks/flat_walk_test.py`, 이 스크립트에서만 지형을 평면으로 교체, 10 s, 명령당 4 env, 마지막 6 s 평균)
| 조건 | 넘어짐 |
|---|---|
| 평지 `official` (seed 1, 8명령) | **20/32** |
| 평지 `compensate` (seed 1·2·3, 10명령) | 0/40, 0/40, 0/40 |
| 평지 `practice` (seed 1·2·3) | 0/40, 0/40, 0/40 |
| 험지 `compensate` / `practice` (seed 1) | 0/40 / 0/40 |
| 계단 `compensate` / `practice` (seed 1) | 0/40 / 0/40 |
(`official` 은 seed 1, `compensate`·`practice` 의 첫 시험(8명령, 0/32)도 같은 결과.)

명령 → 평균 실제 속도(평지 정책, seed 1, compensate / practice): 전진 0.3 → 0.27 / 0.23, 0.5 → 0.46 / 0.45, 0.8 → 0.73 / 0.75, 후진 0.3 → −0.23 / −0.29, 회전 0.5 → 0.39 / 0.38, 회전 1.0 → 1.01 / 0.99, **좌 0.2 → 0.00 / 0.00**, 좌 0.3 → 0.20 / 0.19.
- 작은 옆걸음(0.2)에 반응하지 않는 것은 두 방식 모두 같다. GUI 에서 A/D 는 3번(0.3 × 0.3 = 0.09 m/s)으로는 부족하고 끝까지(10번 = 0.3) 올려야 움직일 수 있다 [추정: 환산식과 위 결과].
- 험지 정책은 후진·옆걸음에 반응 없음(0.00). 계단 정책은 제자리 회전이 약함(0.5 → 0.12, 1.0 → 0.07~0.10), 전진 상한 약 0.4.

### 5.3 동작 스킬 (`checks/skill_smoke_test.py`, 평면, 16 env, seed 1)
| 스킬 | compensate | practice |
|---|---|---|
| 오른발 킥: 평지 복귀 / 넘어짐 | 16/16 / 0 | 16/16 / 0 |
| 왼발 킥 | 16/16 / 0 | 16/16 / 0 |
| 점프(평지 위, 장애물 없음) | 16/16 / **7** | 16/16 / **4** |
| 기상(앞·뒤 눕힘, 8 s) | **0/16** | **0/16** |
- 점프: 연습용 ROS 스택에서도 성공률 35%(`jump_gui_failure_diag.md:8`; 당시 정책은 현재와 다름). 허들을 넘는지는 [미확인].
- 기상: 8 s 뒤 골반 중앙값 0.68 m, 직립도(−g_z) −0.54 (상체가 아래를 향함, compensate). 연습용 v1 학습 지표 stand_pose 0.0085/2.0, 골반 약 0.66 m 의 "브리지 자세"(`20261125_CHANGES_getup_reward_v2.md:27`)와 비슷하다 → 이식 오류보다 정책 한계로 보인다 [추정]. 연습용 MuJoCo 에서 기상 성공은 검증된 적이 없다(`20261125_CHANGES_getup_mujoco_register.md:4`).
- 킥이 공을 맞히는지, 골 방향인지는 시험하지 않음 [미확인].

### 5.4 공식 코스에서 배선 점검 (`checks/headless_flow_test.py`, 1 env)
- 속도 nudge, 보행 전환, PageDown 키 함수, 킥 중 험지 요청 → 평지 경유, 킥·점프 종료 → 평지, 기상 중 W 무시(cmd 0), respawn 1회 집계 후 보행 복귀, env reset → 평지: 동작 [확인].
- `compensate` 에서 모델 knee kp 76.5 유지, `practice` 에서 보행 200 / 킥 76.5 로 바뀜 [확인].
- 같은 실행에서 **험지로 갔다가 곧바로 누른 왼발 킥은 넘어졌다**(1회, 출발점 근처). 5.3절의 평지→킥과 진입 조건이 다르다. 원인 [미확인].
- 자동 드리블: 공 남쪽에서 시작해 약 35 s 안에 골(referee `goal_scored=True`) — **1회 결과**. 성공률 [미확인].
- GUI: `gui.py --check` 글꼴 NanumGothic, 버튼 8, 창 1040×700 안에 배치. `checks/gui_pipe_test.py` PASS(버튼·키 → 시뮬 전달).
- `run_port.py --teleop --stage 1` 을 40 s 띄워 시작 오류 없음 확인(조작은 안 함, 종료는 SIGINT). GLFW 의 Wayland 창 위치 경고 1건.
- 전체 코스 완주는 시험하지 않음 [미확인].

## 6. 4단계 검증 명령
공통(새 터미널):
```bash
docker ps --format '{{.Names}}'        # cyclo_lab(Isaac) 이 있으면 먼저 중지
source ~/rl_project/official/kw_rl_termprj_2026/activate.sh
```

**4-1 평지 teleop (지금 확인할 것)**
```bash
python ~/rl_project/official_port/run_port.py --teleop --stage 1
```
- GUI 창을 클릭하고 W/S/A/D/Q/E(한 번에 0.1), Space 정지. MuJoCo 창 R = respawn, Enter = 새 run.
- **평지 구간이 좁다**: 출발점에서 동쪽은 x = 1.4 부터 험지. 왼쪽 통로(x = 0)는 북쪽 첫 허들 y ≈ 3.1, 남쪽 높은 허들 y = −2.0. 이 범위에서 확인.
- 볼 것: 서 있기, 전진 0.3~0.5, 후진, 회전(Q/E 끝까지), 옆걸음(A/D 끝까지), HUD 좌하단 Skill/Cmd/Gains.
- 게인 방식 비교(선택): `--gains practice` 또는 `--gains official`.

**4-2 험지·계단 + 전환** (4-1 확인 후)
```bash
python ~/rl_project/official_port/run_port.py --teleop --stage 2
```
**4-3 킥·점프·기상**
```bash
python ~/rl_project/official_port/run_port.py --teleop --stage 3
```
**4-4 자동 드리블**
```bash
python ~/rl_project/official_port/run_port.py --teleop --stage 3     # 공 근처에서 GUI "자동 드리블"
python ~/rl_project/official_port/run_port.py --stage 3              # 전 구간 무인(뷰어)
```
**4-5 헤드리스 통계 + CSV**
```bash
python ~/rl_project/official_port/run_port.py --no-viewer --runs 8 --fall respawn
tail -n 9 ~/rl_project/official/kw_rl_termprj_2026/mission/logs/course_runs.csv
```
(`mission/logs/` 는 공식 `.gitignore` 대상이고 아직 생성되지 않았다. 지금까지의 점검 CSV 는 임시 폴더에 썼다.)

점검 스크립트 재실행:
```bash
python ~/rl_project/official_port/checks/check_against_practice_logs.py
python ~/rl_project/official_port/checks/flat_walk_test.py --gains compensate practice
python ~/rl_project/official_port/checks/skill_smoke_test.py
python ~/rl_project/official_port/checks/headless_flow_test.py
python ~/rl_project/official_port/checks/gui_pipe_test.py
```

## 7. 설치와 레포 무변경 확인 [확인]
- `git clone` → `./setup.sh`(exit 0, Python 3.11.16) → `source activate.sh` → `pytest -q tests`: **17 passed**, 경고 3.
- 모든 실행 뒤: `git status --porcelain` 출력 없음, `git diff HEAD` 0줄, HEAD `6ebcef6`. 무시 대상 산출물만 생김: `.venv/`, `*.egg-info/`, `.pytest_cache/`, `__pycache__/`.
- 연습용: `AIS` 에서 clone 이후 수정된 파일 없음(`find -newer` 결과 없음, `core` 제외). `CYC` 는 읽기만 했다(쓰는 명령 없음).
- Isaac(`cyclo_lab`) 컨테이너는 띄우지 않았다. 작업 중 `docker ps` 에는 `ai_sapiens` 만 있었고 건드리지 않았다(파일 검색용 `docker exec grep` 1회).

## 8. 미확인 목록
1. 4단계 전 항목의 실제 화면 동작(사용자 확인).
2. `practice`·`compensate` 게인 방식의 평가 규정 허용 여부.
3. 공식 코스에서 험지·계단·허들 통과율, 완주율, 점프의 허들 통과, 킥의 공 접촉·방향.
4. 험지·계단·기상·킥의 관측을 연습용 실측 로그와 대조(로그 없음).
5. 연습용 장면의 접촉 마찰 값, 공식 startup 랜덤화의 seed 고정 여부.
6. 연습용 GUI 의 실제 화면 배치와 이식 GUI 의 육안 비교.
