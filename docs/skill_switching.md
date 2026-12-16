# 평지/험지 스킬 전환 구조 — 점검·변경 보고서 (2026-11-19)

표기: **[확인]**(파일:줄) 소스·명령 출력으로 직접 확인 / **[확인 필요]** 미확인 / **[유도]** 확인한 사실에서의 추론.
경로 약칭: `S2R` = `ai_sapiens/ai_sapiens_sim2real`, `HW` = `ai_sapiens/ai_sapiens_hardware_interfaces/mujoco_hardware_interface/src`.

## 0. 작업 경과 및 지시 위반 고지 (먼저 읽을 것)

- 작업 중 "3단계 금지 / ai_sapiens 컨테이너 사용 금지" 지시가 왔다. **그 시점 이전에 3단계를 부분적으로 실행했다.**
  - `ai_sapiens` 컨테이너는 내가 시작하기 전부터 `Up`(약 25분) 상태였다(`docker ps`). 나는 `docker start`를 하지 않았고, `docker exec`로 접속했다.
  - 내가 한 일: `docker exec`로 `tools/run_mission_tmux.sh --no-viewer --detach`(CPU 12-15 고정, 뷰어 없음)을 2회 실행 → ROS 노드 기동·정책 로딩·Damping 상태까지 확인. **키 입력·gantry 해제·전환 시험은 하지 않았다.**
  - 첫 정리 시도에서 `pkill -f`가 자기 셸을 종료시켜 1회 실패했고, 이후 `tmux kill-server`로 내 세션을 정리했다. 컨테이너 안에 임시 파일은 만들지 않았다.
  - 지시에 따라 정리 후 **`docker stop ai_sapiens` 실행 — 현재 정지 상태**(`docker ps`에는 `cyclo_lab Up 22 minutes`만 남음). 학습 프로세스(PID 10319, VRAM 5466 MiB)는 계속 실행 중임을 확인했다.
  - colcon 빌드는 하지 않았다. `cyclo_lab` 컨테이너와 `logs/rsl_rl/`는 읽기만 했다.
- 위 부분 실행에서 얻은 사실(전부 같은 로그, 시험 결과가 아님): 미션 설정이 소스 트리 경로에서 로드됨, 정책 6개(`velocity_policy`, `skill_flat`, `skill_rough`, mimic 3) 로드, 평지/험지 관측 크기 390, 시작 상태 Damping, 상태 로그 `cmd=[0,0,0]`. 이 로드 확인으로 "재빌드 불필요"가 **실행으로 확인**되었다(1단계 5번).

## 1. 0단계 — 동시 실행 점검 (읽기 전용, 호스트)

| 항목 | 결과 | 근거 |
|---|---|---|
| VRAM | 사용 6.1–6.2 GiB / 8.15 GiB, 학습 프로세스 5466 MiB, 여유 ≈1.9 GiB | `nvidia-smi` (3회 샘플 6112/6106/6102 MiB, GPU 76–84%) |
| CPU | 16코어, 유휴 ≈90%, 학습 python ≈140%(코어 1.4개), load avg ≈2 | `top`, `nproc` |
| 동기화 방식 | **벽시계 기반 비동기.** `ros2_control_node` 1000 Hz 루프가 측정 주기를 `advance(period)`에 넘기고, MuJoCo는 그만큼 `mj_step`(dt 0.002)을 돌린다. 정책 노드는 별도 프로세스의 `steady_clock` 1000 Hz 루프, 정책은 50 Hz 누적기로 실행 | `HW/mujoco_hardware_interface.cpp:165`, `ai_sapiens_mujoco/src/mujoco_simulation.cpp:231-241`, `ai_sapiens_bringup/config/k1_rev1/k1_rev1_controllers.yaml:4`, `S2R/src/control_loop.cpp:171,240,457`, `S2R/src/policy/policy_runtime.cpp:188` |
| CPU 부하 영향 | 시뮬 시간은 벽시계를 따라가지만 정책↔시뮬 지연·지터는 CPU 경합에 따라 변할 수 있음 | **[유도]** 위 구조에서 |
| 컨테이너 | `ai_sapiens` privileged + `CAP_SYS_NICE`, SCHED_FIFO(ros2_control 80 / sim2real 50) | `docker inspect`; 로그 "Enabled FIFO RT scheduling with priority 50"; 컨트롤러 yaml `thread_priority: 80` |

결론(작성 시점의 판단): CPU 여유는 충분하나, 뷰어를 켜면 VRAM/GPU를 추가로 쓰고(학습 GPU 사용률 80%대), RT 우선순위 스레드가 학습 스레드와 같은 코어에서 경합할 수 있다. 권장은 `--no-viewer` + `MISSION_CPUS`로 코어 고정이었으나, **이후 지시로 동시 실행은 금지되었고 학습을 멈춘 뒤 검증한다.** 뷰어의 VRAM 사용량은 **[확인 필요]**(측정하지 않음).

## 2. 1단계 — 코드 확인 (호스트 소스 기준)

### 1) 기존 ONNX / sim2real.yaml
- 평지 후보 `logs/rsl_rl/k1_rev1_velocity/2026-11-18_16-31-36_flat_10k-15k`: `exported/policy.onnx`(611,139 B, 18:50), `params/sim2real.yaml` 존재. 마지막 체크포인트 `model_14997.pt`(18:04) → export가 이후 시각. 
- 험지 후보 `logs/rsl_rl/k1_mission_rough/2026-11-18_23-48-09_rough_20k-25k`: `exported/policy.onnx`(11-19 11:05), `params/sim2real.yaml` 존재. 마지막 체크포인트 `model_24995.pt`(01:48).
- 이미 ai_sapiens 에셋에 같은 파일이 있음(`cmp`/md5 일치): `walk_kjs_15k` = 평지 onnx(md5 794c3f92…) + yaml(bf580b4c…), `rough_kjs_25k` = 험지 onnx(99209ea1…) + yaml(1694f10d…). 위 에셋 경로: `S2R/assets/k1/locomotion/velocity/`.
- ⚠️ **어느 체크포인트에서 export 했는지는 런 폴더에 기록이 없다 [확인 필요]**. 파일 시각이 마지막 체크포인트 이후라는 것만 확인(체크포인트 이름 비교는 torch가 없어 불가). `k1_mission_rough/…_16-31-36_flat_10k-15k`는 `k1_rev1_velocity` 런의 복사본(파일 시각 21:30:47)이다.
- 두 yaml의 차이는 명령 범위뿐(diff): 평지 `lin_vel_x [-0.5,1.0] / y [-0.3,0.3] / yaw [-1.0,1.0]`, 험지 `[0.0,0.8] / [-0.2,0.2] / [-0.5,0.5]`. 관절 기본자세·게인·관측 구성은 동일(diff 무출력).
- 만들지 않은 것: export는 하지 않았다. 계단 런(`k1_mission_stairs_relh/2026-11-19_17-14-19_stairs_25k-30k`)에는 `exported/`가 없고 학습 중이다.

### 2) 정책 → 정책 전환 수단
- **selectors가 맞다.** transition의 `select:`는 selector 표에서 현재 `selector_code`로 목표 상태 이름을 얻어 상태로 보낸다. 목표가 mimic인지 policy인지 검사하지 않는다(`S2R/include/ai_sapiens_sim2real/mode_runtime/mode_state_machine.hpp:107-109,121-135`, `mode_state_machine.cpp:196-200`; 목표 종류는 `behavior_kind_for_state`로만 결정). → ANALYSIS의 미확인 "비-mimic 정책을 가리키는 selector 동작"은 **상태 전환까지는 확인됨**. 검증기는 비추상 상태만 요구(`root_config_validator.cpp:139-150`).
- `teleop_conditions`는 입력 코드 1–4 고정 조건(`k1_mission_config.yaml:57-65`)으로, 키보드가 보낼 수 있는 코드도 4개뿐(`keyboard_teleop.cpp:228-236` 고유 코드 4개 강제). policy→policy 용도로는 코드가 모자라 selector를 쓴다.
- 정책 → 정책은 허용 전환(`mode_controller.cpp:963-979`, Policy→Policy 허용).
- keyboard `selector_navigation`: `selector:` 이름을 root config의 `selectors.<이름>.table`에서 읽어 (코드, 라벨=상태 이름)로 옵션을 만들고(`keyboard_teleop.cpp:120-167`), ←/→(ESC [ D/C)로 이동(`:313-319,573-580`). **한 번에 한 selector만 탐색 가능.** `[4]`는 `input_code=4`를 2샘플 동안만 보내고(`:34,603`) 이후 직전 모드 코드(3)로 돌아간다(`take_message`, `:~395-410`). 선택한 코드는 메시지에 항상 실린다(`:407`).
- 키보드 노드는 기본으로 설치 트리의 `k1_config.yaml`을 읽는다(`keyboard_teleop_node.cpp:105-107`) → 미션 설정을 쓰려면 `root_config_path` 파라미터가 필요하다.
- edge 트리거: 직전 샘플이 유효하고 조건을 만족하지 않았을 때만 발화(`mode_state_machine.cpp:174-182`). 스킬 상태의 `MimicRequested`는 edge로 두었다.

### 3) 전환 순간의 처리
| 항목 | 동작 | 근거 |
|---|---|---|
| 관측 history | **초기화.** `enter()`가 `obs_manager_->reset()` → 각 term을 현재 관측으로 시딩(이전 정책 history 이월 없음) | `policy_runtime.cpp:91-98`, `observation_manager.cpp:38-45` |
| actions 관측 | **0으로 초기화** | `policy_runtime.cpp:132-141`(`last_action` fill 0) |
| 명령 범위 | **정책 진입 시 재적용** (`active_velocity_command_ranges` ← 그 정책의 yaml 범위) | `policy_runtime.cpp:127-130` |
| 텔레옵 입력→명령 스케일 | 정규화 입력 × 현재 범위(양수는 max, 음수는 −입력×min) → 같은 키 입력이라도 정책에 따라 m/s가 다름 | `axis_range.hpp:59-66` |
| PD 게인·기본자세 | 진입 시 해당 정책 값으로 재설치(그 정책이 제어하는 관절 슬롯) | `policy_runtime.cpp:100-125` |
| 출력 전환 | 0.1 s 블렌드 사용 여부는 `can_blend_from_previous_`에 달림(아래 설명) | `policy_controller.cpp:58-61,93-103`; 설정 `policy_action_transition: {enabled: true, duration: 0.1}` |
- 블렌드 설명: `enter_policy`는 `can_blend_from_previous_ && enabled`일 때 0.1 s를 쓰고(`:94-95`) 끝에서 true로 세팅(`:102`), Posture 아닌 상태(Policy)에서는 `update()`가 이 플래그를 건드리지 않으므로(`:56-62`는 비-Policy일 때만) 정책→정책은 **블렌드 적용**으로 읽힌다 **[유도]**; 실제 거동은 **[확인 필요]**.
- 같은 스킬을 다시 선택하면 같은 상태로 재진입(전환 카운트 증가 → episode 리셋)한다 **[유도]** (`policy_controller.cpp:81-86`).
- 평지/험지 gains·기본자세가 동일하므로(yaml diff) 이 두 스킬 사이에서는 게인 변화 없음. 속도 명령은 같은 정규화 입력(예 0.3)이 평지 0.30 m/s, 험지 0.24 m/s로 바뀐다.
- 전환 직후 실패 후보: (a) actions 0 + history 재시딩으로 첫 몇 스텝 입력 불연속, (b) 명령 스케일 변화(평지 0.3→험지 0.24 m/s), (c) 방향 오류로 `BadOrientation` 페일세이프(투영 중력 각도 > 2.0 rad, `mode_controller.cpp:942-950`) → Damping.

### 4) 실행 시 설정 파일 경로
- `run_k1_tmux.sh`는 설정 경로 인자가 없다(옵션은 `--sim --keyboard` 등만, `run_k1_tmux.sh:35-44,66-96`). 원본 스크립트는 수정하지 않음.
- 런치 `ai_sapiens_sim2real.launch.py`는 `robot` 인자로 `<share>/config/<robot>_config.yaml`을 만든다(`:37-41`)이고 노드 파라미터 `config_path`로 전달(`:152`). `config_dir_`은 설정 파일 위치 기준(`root_config.cpp:147-148`), 에셋은 `policy_asset_roots: ../assets/k1`로 해석.
- 새 파일은 설치 트리에 없지만(설치 트리의 config는 빌드 시점 파일의 심볼릭 링크 — 컨테이너 `ls -la`로 확인), `robot:=<설치 config에서 소스 config까지의 상대경로>/k1_mission`으로 **소스 트리 파일을 직접 지정**할 수 있다. 이 때 에셋도 소스 트리(`…/config/../assets/k1`)에서 로드된다 — 부분 실행 로그로 **확인**(`Model: …/src/ai_sapiens/ai_sapiens_sim2real/config/../assets/k1/locomotion/velocity/skill_flat/exported/policy.onnx`). `tools/run_mission_tmux.sh`가 이 경로 계산을 한다.
- 키보드: `teleop_input_plugin:=ai_sapiens_sim2real/KeyboardTeleopInputPlugin`, `teleop_input_config_path:=<keyboard_mission.yaml>`, 키보드 노드에 `-p config_path:=… -p root_config_path:=…`.

### 5) 재빌드 필요 여부
- 설치 트리의 `config/`는 개별 파일 심볼릭 링크, 에셋은 디렉터리 복사 형태로 확인(`ls -la`: `assets/k1/locomotion/velocity`에 `rough_kjs_25k, walk_*`만 있고 새 `skill_*` 없음). `CMakeLists.txt:229-246`에 `install(DIRECTORY config/ assets/ …)`.
- **설치 트리 경로로 실행하려면 재빌드 필요**, **`tools/run_mission_tmux.sh`(소스 경로 직접 지정)는 재빌드 불필요 — 부분 실행으로 확인.**

## 3. 2단계 — 추가한 파일 (원본 수정 없음)

| 파일 | 내용 |
|---|---|
| `S2R/config/k1_mission_config.yaml` | `k1_config.yaml` 복사 + 스킬 상태. diff는 아래 |
| `S2R/config/teleop/keyboard_mission.yaml` | `keyboard.yaml` 복사, `selector: motion_selector`, `velocity_step 0.1` |
| `S2R/assets/k1/locomotion/velocity/skill_flat/{exported/policy.onnx, params/sim2real.yaml, SOURCE.txt}` | 평지 런 `…16-31-36_flat_10k-15k`에서 `add_skill.sh`로 복사 |
| `S2R/assets/k1/locomotion/velocity/skill_rough/{…}` | 험지 런 `…23-48-09_rough_20k-25k`에서 복사 |
| `ai_sapiens/tools/add_skill.sh`, `tools/skill_check.py` | 스킬 추가·검사 |
| `ai_sapiens/tools/run_mission_tmux.sh` | 미션 설정으로 sim+keyboard 실행(tmux). 옵션 `--no-viewer --detach`, env `MISSION_CPUS`, `SIM2REAL_EXTRA` |
| `ai_sapiens/tools/README.md` | 스킬 추가 5단계 |

`k1_config.yaml` → `k1_mission_config.yaml` diff 요약(전체 `diff` 출력 기준):
```
mimic_defaults.on_complete: Velocity -> SkillFlat
authority.api_entry.allowed_from_states: + SkillFlat, + SkillRough
authority.default_velocity_state: Velocity -> SkillFlat
selectors: + motion_selector {100: SkillFlat, 101: SkillRough, 200: MimicSquat, 201: MimicDance1, 202: MimicDance2}  (mimic_selector 유지)
state ReadyPose / ZeroPose: VelocityRequested -> SkillFlat ; MimicRequested select: mimic_selector -> motion_selector
state Mimic(abstract): VelocityRequested -> SkillFlat
+ states SkillFlat / SkillRough (Damping, ReadyPose, MimicRequested[edge]->motion_selector 전환)
+ state_behaviors skill_flat / skill_rough (kind: policy, asset: locomotion/velocity/skill_*)
```
- 기존 `Velocity` 상태·`velocity_policy`(rough_kjs_25k)는 "기존 항목 유지" 지시에 따라 **그대로 남겼으나 이 설정에서는 어떤 키로도 진입하지 못한다**(죽은 항목, 주석 표시, onnx 한 벌 추가 로드). 정리를 원하면 알려 달라.
- YAML 문법은 `yaml.safe_load`로 확인했고, 노드 로드는 위 부분 실행에서 오류 없이 통과했다.
- 원본 미수정 확인: 작업 전 `md5sum`(319개, `.git` 제외)과 작업 후 비교 → **기존 파일 변경 0건, 신규 11개 파일만 추가**. `git status`도 기존 항목은 동일(추가 항목은 새 파일들뿐). `k1_config.yaml`과 C++ 소스는 그대로(참고: `k1_config.yaml`은 작업 이전부터 git 상 modified였음).
- `add_skill.sh` 검사: 호스트에 `onnx`가 없어 `skill_check.py`가 ONNX protobuf를 직접 파싱한다(표준 라이브러리 + PyYAML). **실행 확인함**: 평지·험지 쌍 통과(입력 [1,390]=yaml 390, 출력 [1,23]=관절 23), history_length를 4로 바꾼 yaml은 거부(312≠390), `ball_pos` 포함 yaml은 거부, 런에 `exported/`가 없으면(계단 학습 중) 거부, 이미 있는 스킬 덮어쓰기 거부. ⚠️ **같은 런 판정은 한계가 있다**: 인자가 런 폴더 1개라 구조상 같은 폴더이고, 시각 순서(yaml이 onnx보다 먼저, onnx가 최신 체크포인트 이후)만 검사한다. 다른 런의 파일을 같은 폴더로 복사해 둔 경우나 `walk_default` 같은 다른 구성의 390차원 모델은 **차원 검사로 걸러지지 않는다.** 가중치-체크포인트 일치 확인은 torch/onnx 없이 불가 **[확인 필요]**.

## 4. 키 배정표 (근거: `keyboard_teleop.cpp:83-100,308-320`, `k1_mission_config.yaml:57-77`)

| 키 | 동작 |
|---|---|
| `1` | Damping |
| `2` | Ready Pose |
| `3` | 기본 스킬(SkillFlat)로 진입 (ReadyPose/ZeroPose/Mimic에서) |
| `←` / `→` | 선택 목록 이동: SkillFlat(100) · SkillRough(101) · MimicSquat · MimicDance1 · MimicDance2 |
| `4` | 선택한 항목으로 전환 (평지↔험지 어느 쪽에서든. 스킬→스킬은 [←/→ → 4] 2키) |
| `W/S` 전/후, `A/D` 좌/우, `Q/E` 회전 | 속도 ±0.1(정규화) 단계 (`keyboard_mission.yaml`) |
| `Space` | 속도 0 |
| `P` / `H` | Manual↔API / 안내 새로고침 |
- 스킬 상태에서 `3`을 눌러도 아무 일도 없다(의도: 키보드가 코드 3을 유지하므로 전환 직후 되돌아가는 것을 막기 위해 `VelocityRequested`를 스킬 상태에 두지 않음). 평지로 복귀는 `←/→`로 SkillFlat 선택 후 `4`, 또는 `2`→`3`.
- 직접 키로 스킬 지정(`5`,`6` 등)은 키 매핑이 C++에 고정(`keyboard_teleop.cpp:83-100`)이라 불가 → 사용하지 않음.

## 5. 계단 스킬 추가 절차
`tools/README.md` 참조. 요약: (학습 종료·export 후) `tools/add_skill.sh stairs <계단 런 폴더>` → 출력된 YAML 조각을 `k1_mission_config.yaml`에 붙여넣기(코드 102) → 재빌드 불필요(`run_mission_tmux.sh`) → `←/→`, `4`.
계단 런은 관측에 `relh`가 있는지 **[확인 필요]**: 해당 런의 `params/sim2real.yaml`을 `add_skill.sh`가 검사해 C++ 미지원 관측이면 거부한다.

---

## A. 직접 점검용 실행 절차 (터미널을 처음 연 상태 기준)

「호스트」= 일반 터미널, 「컨테이너」= `ai_sapiens` 컨테이너 안.

### A-1. 사전 조건 — 학습 컨테이너 정지 (호스트)
```bash
# 학습이 끝났는지 확인 (아직 학습 중이면 여기서 멈춤)
nvidia-smi --query-compute-apps=pid,used_memory --format=csv      # python3 프로세스가 사라졌는지
ls ~/rl_project/cyclo_lab/logs/rsl_rl/k1_mission_stairs_relh/2026-11-19_17-14-19_stairs_25k-30k | sort -V | tail -3   # 마지막 model_*.pt (flat/rough 런 패턴으로 보아 29995~29999 근처 [유도])
docker stop cyclo_lab        # 학습 중이면 체크포인트(100 iter마다)까지만 저장됨
docker ps                    # cyclo_lab 이 목록에 없어야 함
```
근거: 저장 간격 `save_interval: 100`(런의 `params/agent.yaml`), `max_iterations` 5000 단위 런. 학습 종료 로그 형식은 **[확인 필요]** → `docker logs --tail 20 cyclo_lab` 로 직접 확인.

### A-2. 컨테이너 시작 → (필요 시 재빌드) → 환경 source
```bash
# 호스트
xhost +local:                          # 뷰어를 쓸 때. 마운트: /tmp/.X11-unix, /tmp/.docker.xauth (docker inspect 확인)
docker start ai_sapiens
docker exec -it ai_sapiens bash        # 컨테이너 (대화형 셸은 ~/.bashrc:100-101에서 ROS와 ws를 source)
# 컨테이너 — 새 터미널에서 source 되었는지 확인
ros2 pkg prefix ai_sapiens_sim2real    # 경로가 나오면 OK. 안 나오면 아래 두 줄
source /opt/ros/jazzy/setup.bash && source /root/ros2_ws/install/setup.bash
```
- 재빌드: **`tools/run_mission_tmux.sh`로 실행하면 불필요**(부분 실행으로 확인). 설치 트리로 `run_k1_tmux.sh`를 쓸 때만:
  `cd /root/ros2_ws && colcon build --symlink-install --packages-select ai_sapiens_sim2real && source install/setup.bash` (컨테이너; 근거 `CMakeLists.txt:229-246`).
- 주의: 비대화형 `bash -lc`는 ROS를 source하지 않아 `ros2: command not found`가 났다(위 부분 실행에서 겪음). 반드시 `docker exec -it … bash` 로 들어가거나 위 source 두 줄을 실행.
- `DISPLAY` 설정은 **[확인 필요]**: 뷰어가 안 뜨면 컨테이너에서 `echo $DISPLAY`, 필요 시 `export DISPLAY=:0`. 대안: `--no-viewer`(화면 없이 로그로만 점검).

### A-3. 새 설정 파일로 MuJoCo 실행 (컨테이너)
```bash
cd /root/ros2_ws/src/ai_sapiens
SIM2REAL_EXTRA="status_log_enabled:=true" tools/run_mission_tmux.sh      # 뷰어 있음, tmux에 attach 됨
```
- 내부 동작(근거): 브링업 `ros2 launch ai_sapiens_bringup k1_mujoco.launch.py mujoco_viewer:=true`(`k1_mujoco.launch.py:34-37`), sim2real `ros2 launch ai_sapiens_sim2real ai_sapiens_sim2real.launch.py robot:=<상대경로>/k1_mission teleop_input_plugin:=ai_sapiens_sim2real/KeyboardTeleopInputPlugin teleop_input_config_path:=…/keyboard_mission.yaml`(`launch.py:37-41,152`), 키보드 `keyboard_teleop_node --ros-args -p config_path:=… -p root_config_path:=…`(`keyboard_teleop_node.cpp:105-109`).
- `status_log_enabled:=true`는 상태/명령 로그(`control_loop.cpp:496-530`)를 켠다(기본 false: `sim2real_node.cpp:71`).
- tmux 창: 왼쪽 위부터 zenoh / 브링업 / sim2real / **키보드(마지막)**. 키 입력은 키보드 창이 포커스일 때만 전달된다: `Ctrl-b` 후 화살표로 이동.
- 시작 시 정책 6개 로딩(`Loading behavior: skill_flat`…, `Total observation size: 390`)과 `[ModeController] Damping reason(reset)`이 sim2real 창에 나와야 한다(부분 실행에서 확인).
- 설정 확인 대안(로딩 로그): `Model:` 경로에 `skill_flat/exported/policy.onnx`가 소스 트리(`/src/ai_sapiens/…`) 경로로 찍혀야 한다.

### A-4. gantry 해제
```bash
# 컨테이너 — tmux 새 창(Ctrl-b c) 또는 다른 터미널(docker exec -it ai_sapiens bash)에서
ros2 service call /mujoco_sim/gantry/release std_srvs/srv/Trigger
```
- 근거: 서비스 정의 `HW/gantry_service_node.cpp:59-60`, 해제 동작 `mujoco_simulation.cpp:361`(weld 해제). 기본 gantry 활성: `k1_mujoco.launch.py:36-37`. 대안: MuJoCo 뷰어 UI의 release 버튼(`mujoco_viewer_ui.cpp:112-122`, ANALYSIS §3.6).
- 순서 권장: 키보드 창에서 `2`(ReadyPose, 3초) → gantry 해제 → `3`(SkillFlat). 시작 게이트가 Damping/ReadyPose 입력을 먼저 요구한다(`mode_controller.cpp:166-180`).

### A-5. 키 배정
위 4절 표 참조 (전환: `←/→` + `4`, 이동: `W/S/A/D/Q/E`, 정지 `Space`, 비상 `1`).

### A-6. 종료 및 컨테이너 정지
```bash
# 컨테이너: 키보드 창에서 Ctrl-C → 아래로 tmux 세션 정리
tmux kill-session -t ai_sapiens_mission
exit
# 호스트
docker stop ai_sapiens
# (학습 재개는 사용자 판단) docker start cyclo_lab  — 재개 명령은 [확인 필요]
```

## B. 직접 점검 체크리스트 (결과 칸은 비워 둠)

| # | 항목 | 기대 결과 | 실패 시 의심할 원인 (1단계 결과 연결) | 결과 기록 |
|---|---|---|---|---|
| 1 | 평지로 시작해서 보행 | `2`→gantry 해제→`3` 후 sim2real 로그 `mode=SkillFlat`, `W` 시 `cmd=[0.1,0,0]` 형태, 넘어지지 않고 보행 | 로딩 오류(관측 크기 불일치 시 노드가 시작 안 함, ANALYSIS F.2-6), gantry 미해제, 시뮬/정책 지터(벽시계 비동기, 0단계) , `BadOrientation`→Damping(`mode_controller.cpp:942-950`) | |
| 2 | 정지 상태에서 평지 → 험지 → 평지 | `→`로 SkillRough 선택 후 `4` → `mode=SkillRough`(전환 카운트 +1) 후 서 있음. `←`로 SkillFlat 선택 후 `4` → 복귀. 로그 `[ModeController] … reason(…)` | actions 0·history 재시딩 불연속(`policy_runtime.cpp:132-141, 91-98`), 키 `4` 펄스가 2샘플뿐이라 전환 누락(`keyboard_teleop.cpp:34`), 스킬 상태에 `VelocityRequested` 추가 시 되돌아감 | |
| 3 | 약 0.3 m/s로 걷는 중 전환 | `W`를 3번(정규화 0.3) → 평지 `cmd x=0.300`. 걷는 중 험지 전환 후 `cmd x=0.240`, 계속 보행 | 명령 스케일 변화 0.30→0.24 m/s(`axis_range.hpp:59-66`), 정책 진입 시 actions 0·관측 재시딩(`:132-141`), 정책 간 0.1 s 블렌드 동작 미확인([확인 필요]), 큰 자세 변화 시 `BadOrientation` | |
| 4 | 전환 후 명령 범위가 해당 정책 범위로 바뀌는지 | 같은 입력에서 sim2real 창 `cmd=[x,y,z]`가 바뀜: `W×3` → 평지 x=0.300 / 험지 x=0.240; `D×3`(y 정규화 −0.3) → 평지 −0.090 / 험지 −0.060; `S` 1회(−0.1) → 평지 x=−0.050 / **험지 0.000**(험지 min=0.0, 후진 불가). 확인할 로그: `[status:… ] behavior=Policy mode=<상태>` 다음 줄 `cmd=[…]` (`control_loop.cpp:512,525`, `status_log_enabled:=true` 필요) | 범위 미갱신 시 `install_velocity_command_ranges`(`policy_runtime.cpp:127-130`)가 호출되지 않은 것: `entered_transition_count_`(`policy_controller.cpp:78-86`) 확인. 범위 갱신을 직접 보는 별도 로그는 없다 → `cmd=` 값으로 간접 확인(`[확인 필요]`: 값이 위 계산과 다르면 `status_log` 주기 1 Hz라 안정 시점에 읽을 것) | |
| 5 | 미션 맵 험지 구간을 험지 스킬로 통과 | 험지 구간 앞에서 `←/→`+`4`로 SkillRough, `W`로 전진해 구간 통과(뷰어 육안). 맵은 `scene_mission.xml`(gantry=true 시 사용, ANALYSIS §3.5-3.6) | 지형 마찰·충돌 형상 Isaac↔MuJoCo 차이(ANALYSIS 불일치표, 마찰 미확인), 험지 정책 전진 한계 0.8 m/s·후진 불가, 지형 높이 정책(blind, 390차원)의 한계, 걷는 중 전환 시 위 3번 원인 | |

---
**미확인 목록 요약**: 어느 체크포인트로 export 했는지 / 정책→정책 블렌드의 실제 거동 / 전환 시험 결과 일체 / 뷰어 VRAM 사용량 / 컨테이너 안 `DISPLAY` 설정 / 학습 종료 로그 형식 / 계단 런의 관측 호환성.
