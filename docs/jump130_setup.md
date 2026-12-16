# Jump130 (jump_60_130 클립) 점프 mimic 처음부터 학습 준비

작성 2026-11-28. 모든 항목에 **[확인]**(소스 또는 실행) / **[미확인]** 을 붙인다. 추론은 [추정].
경로 약칭: `CYC`=`~/rl_project/cyclo_lab`, `MIM`=`CYC/source/cyclo_lab/cyclo_lab/manager_based/mimic`,
`CFG`=`MIM/config/k1_rev1`, `PORT`=`~/rl_project/official_port`, `OFF`=`~/rl_project/official/kw_rl_termprj_2026`,
`DATA`=`~/rl_project/reports/jump130_setup`, `REF`=run `CYC/logs/rsl_rl/cyclo_mimic_k1_rev1_jump/2026-11-23_22-57-21`.
파일명은 지시를 따랐다(`CLAUDE.md` 의 날짜 접두 규칙과 다름).

## 진행 상태

| 단계 | 상태 |
|---|---|
| 1. 클립 검사 | 완료 [확인]. 한계 초과는 이전 클립 수준이라 계속 진행 |
| 2. 태스크 생성 | 완료 [확인]. NPZ 변환 확인, env.yaml 차이는 env 수·로그 폴더·모션 경로뿐 (3절) |
| 3. 스모크 테스트 | 2 iteration 완료 [확인]. run 폴더는 삭제 |
| 4. 평가 스크립트 | 작성, 정적 점검 [확인]. 평가는 실행하지 않음 |
| 5. 본학습 명령 | 5절 (실행하지 않음) |

## 0. 참고 규칙 — 한 가지 정정

- 보너스 성공 = 랩 완주 후 40 s 안에 골반 y ≤ −3.5 [확인: `reports/referee_bonus_rules.md` 1절]. 허들 y=−2.0.
- `respawn` 모드에서는 넘어짐·골반 높이를 보지 않는다 [확인: 같은 보고서].
- **정정: `dnf` 모드에서는 기울기 70° 초과뿐 아니라 골반 높이 < 0.45 m 도 보너스를 실패시킨다** [확인: `OFF/mission/src/k1_course/referee.py:160-169` — `down` 은 높이 **또는** 기울기, `dnf` 이면 `tm.fail`; 같은 보고서의 가짜 env 재현 "D dnf mode: height fall after lap line → bonus 0"].
- 새 클립 참조는 착지 후 골반이 0.45 m 아래로 내려간다: 1.66~1.82 s(50 Hz 프레임 83~91), 최저 0.409 m [확인]. 그때 참조 발바닥이 지면 아래 약 0.03 m 이라, 발바닥을 지면에 맞춰도 골반은 최저 약 0.439 m, 0.45 m 아래인 시간 약 0.08 s [확인: `DATA/jump_60_130_clamp_kinematics_50hz.csv`].
- 따라서 참조를 그대로 따라 하면 `dnf` 채점에서는 실패할 수 있다 [추정]. 공식 평가가 어느 모드인지는 [미확인]. 평가 스크립트는 세 기준을 따로 센다(4절).

## 1. 클립 검사

스크립트 `~/rl_project/tools/jump130/analyze_clips.py`, 전체 표 `DATA/clip_tables.md`, 원자료 `DATA/clip_metrics.json`, `*_kinematics_50hz.csv`, `*_torque_w7.csv`.
실행 환경: pinocchio 4.1.0 을 세션 임시 폴더의 venv 에 설치(`pip install pin numpy scipy`). 다시 돌리려면 같은 설치가 필요하다.

### 1.1 파일과 fps [확인]
- 파일: `~/rl_project/motion_clip/csv/jump_60_130.csv` (지시의 경로에 `csv/` 가 빠져 있었다), md5 `d3cba034…`, 90 프레임.
- **fps = 30**: 원본 `motion_clip/bvh/jump_60_130.bvh` 의 `Frames: 90`, `Frame Time: 0.03333333333333333`. 리타게터는 fps 를 `round(1/frame_time, 2)` 로 읽고(`~/ext/soma-retargeter/soma_retargeter/assets/bvh.py:417-419`) CSV 에 입력 sample rate 그대로 쓴다(`…/pipelines/newton_pipeline.py:3878`). 리타게터 설정 json(`configs/ai_sapiens/soma_to_ai_sapiens_retargeter_config.json`)에는 fps 항목이 없다.
- 변환기 기본 `--input_fps 30`, `--output_fps 50` (`CYC/scripts/tools/motion/soma_retargeter_csv_converter.py`). 길이 89/30 = 2.97 s → 50 Hz 149 프레임(2.96 s).
- 이 CSV 를 만들 때의 리타게터 실행 로그는 없다 [미확인].

### 1.2 이전 절차에 있던 클램프 [확인]
이전 점프는 `jump_50_50.csv` 의 무릎을 128°, 오른 팔꿈치를 116°(soft 상한)로 자른 `jump_50_50_clamp.csv` 를 변환했다(셸 기록의 인라인 코드; `CYC/source/cyclo_lab/data/motions/K1_rev1/jump/jump_soma.csv` md5 가 clamp 파일과 같음).
같은 규칙을 새 클립에 적용했다(`tools/jump130/make_soma_csv.py`): **right_knee 3프레임만** 변경(31: 130.0, 32: 135.0, 33: 131.9 → 128.0). 아래 "60_130" 은 이 클램프본(학습용)이다.

### 1.3 한계에 고정된 프레임 (클램프 전 원본, 30 Hz 프레임) [확인]
| 관절 | 값 | 프레임 |
|---|---|---|
| left_hip_pitch | −140° (하한) | 34–35 |
| left_knee | 0° (하한) | 11 |
| right_knee | 135° (상한) | 32 (클램프로 128°) |
| right_ankle_roll | 30° (상한) | 33–36 |
- 예상한 세 항목이 모두 있고, right_knee 135° 가 하나 더 있다. URDF 한계를 **넘는** 프레임은 없다.
- soft 한계(0.9) 밖: hip pitch 최대 14°, knee 0° 부근 6.8°, ankle roll 3°, ankle pitch 0.9°. 참조가 soft 한계 밖이면 `joint_limit` 보상(−10)과 추종 보상이 맞선다 [추정]. 이전 클립도 hip pitch 11°, knee 6.7° 로 같은 상태였다.

### 1.4 관절 위치·속도·토크 (URDF = 학습 에셋) [확인]
URDF `CYC/third_party/ai_sapiens/ai_sapiens_description/urdf/k1_rev1/k1.urdf`(`K1_rev1.py:29`), md5 `0e9f7468`. 시뮬 액추에이터 한계(96.864 / 47.277 Nm, 11.519 / 20.944 rad/s)와 일치.
속도 = 학습 참조(50 Hz 중앙 차분)의 최대 ÷ 한계, **굵게**는 초과. 토크비 = 역동역학 최대 ÷ effort.

| 관절 | URDF [°] / vlim / effort | 60_130 min~max [°] | 속도비 (rad/s) | 토크비 | 50_50 min~max [°] | 속도비 (rad/s) | 토크비 |
|---|---|---|---|---|---|---|---|
| left_hip_pitch | -140~140 / 11.5 / 96.9 | -140.0~5.7 | **1.09** (12.5) | 0.61 | -137.1~-0.9 | **1.18** (13.6) | 0.61 |
| left_hip_roll | -35~145 / 11.5 / 96.9 | -5.4~16.0 | 0.19 (2.2) | 0.32 | 0.3~15.9 | 0.23 (2.7) | 0.35 |
| left_hip_yaw | -180~180 / 11.5 / 96.9 | -3.6~16.6 | 0.35 (4.0) | 0.09 | -3.5~17.7 | 0.42 (4.9) | 0.11 |
| left_knee | 0~135 / 11.5 / 96.9 | 0.0~122.0 | **1.62** (18.7) | 0.38 | 0.1~128.0 | **1.62** (18.6) | 0.39 |
| left_ankle_pitch | -45~45 / 11.5 / 96.9 | -41.4~25.8 | **1.03** (11.8) | 0.57 | -41.8~31.5 | **1.18** (13.6) | 0.52 |
| left_ankle_roll | -30~30 / 20.9 / 47.3 | -13.1~6.9 | 0.19 (4.0) | 0.15 | -21.6~-1.2 | 0.15 (3.1) | 0.23 |
| right_hip_pitch | -140~140 / 11.5 / 96.9 | -134.9~4.6 | **1.09** (12.5) | 0.62 | -132.7~-2.3 | **1.41** (16.2) | 0.69 |
| right_hip_roll | -145~35 / 11.5 / 96.9 | -18.1~8.4 | 0.22 (2.6) | 0.28 | -21.1~-3.3 | 0.44 (5.1) | 0.39 |
| right_hip_yaw | -180~180 / 11.5 / 96.9 | -11.1~22.9 | 0.32 (3.7) | 0.10 | -8.6~10.4 | 0.22 (2.6) | 0.13 |
| right_knee | 0~135 / 11.5 / 96.9 | 0.2~128.0 | **1.72** (19.8) | 0.30 | 0.0~128.0 | **1.70** (19.6) | 0.40 |
| right_ankle_pitch | -45~45 / 11.5 / 96.9 | -40.8~27.1 | **1.06** (12.2) | 0.55 | -38.5~31.7 | **1.16** (13.4) | 0.60 |
| right_ankle_roll | -30~30 / 20.9 / 47.3 | 5.8~30.0 | 0.27 (5.7) | 0.09 | -11.3~28.9 | 0.50 (10.4) | 0.18 |
| waist_yaw | -360~360 / 11.5 / 96.9 | -9.3~1.0 | 0.08 (1.0) | 0.07 | -6.7~0.8 | 0.07 (0.8) | 0.12 |
| left_shoulder_pitch | -180~180 / 20.9 / 47.3 | -82.0~64.4 | 0.55 (11.5) | 0.18 | -133.0~79.8 | **1.24** (25.9) | 0.32 |
| left_shoulder_roll | 0~180 / 20.9 / 47.3 | 9.2~30.3 | 0.05 (1.0) | 0.09 | 9.0~31.9 | 0.08 (1.8) | 0.14 |
| left_shoulder_yaw | -180~180 / 20.9 / 47.3 | -72.8~9.7 | 0.33 (6.9) | 0.02 | -81.0~-1.8 | 0.32 (6.7) | 0.08 |
| left_elbow | -45~125 / 20.9 / 47.3 | 7.7~100.0 | 0.37 (7.8) | 0.07 | 44.0~112.3 | 0.50 (10.5) | 0.10 |
| left_wrist_roll | -180~180 / 20.9 / 47.3 | -35.9~55.1 | 0.51 (10.8) | 0.02 | -51.8~24.0 | 0.55 (11.5) | 0.02 |
| right_shoulder_pitch | -180~180 / 20.9 / 47.3 | -75.1~38.1 | 0.54 (11.2) | 0.14 | -122.3~63.6 | 0.55 (11.5) | 0.29 |
| right_shoulder_roll | -180~0 / 20.9 / 47.3 | -24.8~-13.1 | 0.04 (0.8) | 0.11 | -32.3~-13.0 | 0.06 (1.3) | 0.13 |
| right_shoulder_yaw | -180~180 / 20.9 / 47.3 | -4.1~56.8 | 0.23 (4.9) | 0.03 | -1.5~53.9 | 0.31 (6.5) | 0.07 |
| right_elbow | -45~125 / 20.9 / 47.3 | 20.8~89.2 | 0.33 (6.8) | 0.07 | -2.9~116.0 | 0.43 (9.1) | 0.10 |
| right_wrist_roll | -180~180 / 20.9 / 47.3 | -10.4~14.2 | 0.15 (3.1) | 0.00 | -51.5~38.3 | 0.35 (7.3) | 0.01 |

### 1.5 동작 지표 (50 Hz 학습 참조, FK) [확인]
| 항목 | **jump_60_130** | jump_50_50 (학습에 쓴 클램프본) |
|---|---|---|
| 길이 | 149 프레임, 2.96 s | 122 프레임, 2.42 s |
| 발바닥 최고 (좌 / 우 / 양발 동시) | 0.638 / 0.561 / **0.561** m | 0.769 / 0.736 / 0.736 m |
| 골반 높이 시작 → 최고 → 끝 | 0.771 → 1.057 → 0.773 m | 0.772 → 1.155 → 0.774 m |
| 골반 최저 (이륙 전 / 착지 후) | 0.620 / **0.409** (1.74 s) | 0.600 / 0.563 |
| 루트 최대 기울기 | **60.9°** (1.86 s, 착지 후) | 54.6° (0.54 s, 이륙 전). 착지 후 32.2° |
| 끝 자세 기울기 | 2.3° | 6.7° |
| 이륙 / 착지 (프레임, 시각) | 43 (0.86 s) / 75 (1.50 s) | 41 (0.82 s) / 73 (1.46 s) |
| 30 Hz 원본 프레임 | 이륙 26 / 착지 45 | 25 / 44 |
| 체공 | 0.64 s | 0.64 s |
| 전진: 공중 / 착지까지 / 끝 | **0.768** / 1.058 / **1.368** m | 0.465 / 0.612 / 0.730 m |
| 발바닥 최저(지면 관통) | −0.039 m (정지 −0.021) | −0.032 m (정지 −0.017) |
| 공중 구간 CoM 수직가속도 적합 | **−7.2 m/s²** | −8.8 m/s² |

- 접촉 판정: 발 충돌 구 최저점이 (프레임 0 높이 + 0.02 m) 아래면 접지.
- 착지 후 기울기 60.9° 는 70° 한계까지 여유가 9° 다 [확인]. 추종 오차가 있으면 넘을 수 있다 [추정].
- 허들 0.35 m 에 대한 발 높이 여유는 이전보다 작다(0.56 vs 0.74 m) [확인].
- 공중 CoM 가속도가 −9.81 과 다르다 = 참조가 탄도 운동이 아니다. 공중에서 약 94 N 의 위쪽 힘이 더 있어야 하는 궤적이라, 정책은 그대로 따라갈 수 없다 [확인: 수치 / 영향은 추정]. 이전 클립도 같은 방향이지만 작았다.
- **검증** [확인]: 같은 스크립트의 30→50 Hz 변환·FK 를 이전 클립의 실제 변환 결과와 비교 — 관절 최대 차 2.4e-6 rad, 루트 3e-7 m, 발목 위치(Isaac NPZ 대비) 5e-7 m.

### 1.6 역동역학 토크 [확인: 계산 / 실제 정책 토크는 미확인]
방법: 30 Hz 클립을 Savitzky-Golay(창 5·7·9)로 평활 → pinocchio RNEA(전동기 armature 포함) → 지면에 가까운 발 구에 마찰 원뿔(μ=0.8) 접촉력을 두어 루트 6축 힘을 맞추되 토크/effort 가 가장 작게 분배(유리한 분배).

| 항목 (창 7) | jump_60_130 | jump_50_50 |
|---|---|---|
| 관절 최대 토크비 | **0.62** (right_hip_pitch, 착지) | 0.69 (right_hip_pitch, 공중) |
| effort 초과 프레임 | 0 | 0 |
| 최대 지면반력 / 체중 | 2.34 | 2.55 |
| 접지 구간 루트 힘 잔차 최대 | 23 N | 62 N |
| 비접지 구간 루트 힘 잔차 중앙값 | 137 N | 179 N |

- 창 5~9 에서 토크비 최대값 변화는 작다(`DATA/clip_tables.md`).
- 이 값은 참조를 완벽히 따를 때의 하한에 가깝다. PD 추종 오차, 자기 충돌, 실제 착지 충격은 반영되지 않는다.

### 1.7 판정 [확인: 비교]
위치 한계 초과 없음, 속도 초과 관절 6개·최대 1.72배(이전 7개·1.70배, 학습은 다리 속도 한계를 11.519~40 으로 랜덤화), 토크 초과 없음. **이전 클립보다 심하지 않아 다음 단계로 진행했다.**
단, 점프 속도 초과를 허용하는 랜덤화 때문에 학습된 정책이 실제 한계(11.519)에서도 되는지는 [미확인].

## 2. 태스크

### 2.1 새 파일 [확인]
| 파일 | 내용 |
|---|---|
| `CFG/jump130/jump130_env_cfg.py` | `CFG/jump_env_cfg.py` 복사 + 클래스 이름·모션 경로·설명만 변경 |
| `CFG/jump130/__init__.py` | `Cyclo-Mimic-K1-Rev1-Jump130-v0`, `…-Jump130-Play-v0` 등록 |
| `CYC/source/cyclo_lab/data/motions/K1_rev1/jump_60_130/jump_60_130_soma.csv` | 1.2절 클램프본 |
- 기존 파일 수정 없음. 새 하위 패키지는 `import_packages` 가 자동 import 한다(`manager_based/__init__.py`).
- agent 설정은 기존 `K1Rev1MimicPPORunnerCfg` 를 그대로 쓴다. `experiment_name` 이 비어 있어 로그는 **`logs/rsl_rl/cyclo_mimic_k1_rev1_jump130/`** 에 따로 생긴다(`cli_args.py:124-150`). 체크포인트는 가져오지 않는다.
- 사건·지연 액션 코드(`CFG/jump_events.py`)는 import 해서 같이 쓴다. 이 파일을 바꾸면 Jump130 도 바뀐다.

### 2.2 설정 (REF 의 `params/env.yaml` 기준)
복사한 `jump_env_cfg.py`(수정 시각 11-23 22:44, REF 시작 22:57)에 있는 것 [확인: 소스, 3.3절의 env.yaml diff]:

| 설정 | 값 | 위치(`jump130_env_cfg.py`) |
|---|---|---|
| episode_length_s | 8.0 | :66 |
| 조기 종료 end_body_pos / anchor_height / anchor_ori | 0.5 / 0.4 / 0.8(기본) | :69-70 |
| 다리 속도 한계 랜덤화 | U(11.519, 40), 발목 roll U(20.944, 40) | :44-45, :83 |
| **행동·관측 지연 랜덤화** | 행동 0/5/10 ms (0.4/0.5/0.1), 관측 5 ms 확률 0.4 | :55-56 |
| 모션 파일 | `…/jump_60_130/jump_60_130.npz` | :39 |

- **지시의 괄호("완화된 조기 종료 + 관절 속도 한계 랜덤화")에는 없지만, REF 의 설정에는 지연 랜덤화가 들어 있다** [확인: REF `params/env.yaml:505-531, 655-683`]. "REF 기준, 모션만 변경" 지시에 따라 그대로 두었다. 빼려면 알려 달라.
- 그 밖에 REF 와 다른 점(CLI 인자): `max_iterations` 5000→10000, `resume` true→false, 이어 학습 지정 없음.

### 2.3 클립 길이 2.96 s 와의 정합 [확인: 소스]
| 항목 | 동작 | 조치 |
|---|---|---|
| 에피소드 8 s | 클립 약 2.7회 | 변경 안 함 (이전 2.42 s 는 약 3.3회) |
| 모션 끝 | 프레임이 끝에 닿으면 env 를 끝내지 않고 새 시작 프레임을 뽑아 그 참조 자세로 다시 놓는다(`MIM/mdp/commands.py:283-286`) | 변경 없음 |
| 리셋 시작 프레임 | 실패 빈도 가중 구간 샘플, 구간 수 `149 // 50 + 1 = 3`(이전도 3), 전체 프레임 범위(`commands.py:76, 201-233`) | 변경 없음 |
| Play | 항상 프레임 0 (`jump130_env_cfg.py:96`) | 그대로 |

### 2.4 조기 종료와 골반 최저 0.41 m [확인: 소스]
- 종료 항목은 모두 **참조 대비 편차**다: `anchor_height` = |참조 torso z − 로봇 torso z| > 0.4 (`terminations.py:43-45`), `end_body_pos` = 발·손 z 편차 > 0.5 (`:58-66`), `anchor_ori` = 투영 중력 z 차 > 0.8 (`:48-55`). 골반의 절대 높이 기준은 없다.
- **충돌 없음. 수정안 없음.** 기울기 기준(0.8)은 유지.
- 참고: 참조 기울기 60° 부근에서 `anchor_ori` 는 로봇이 100° 넘게 기울어야 걸린다. 학습의 종료 조건은 대회 70° 한계를 지켜 주지 않는다 [확인: 식에서 계산].

## 3. 스모크 테스트와 env.yaml diff

NPZ 변환과 스모크는 에이전트가 실행하지 않았다. `cyclo_lab` 에서 이미 만들어진 결과(NPZ 23:06:26, run 23:06:54)를 확인했다 [추정: 사용자 실행].

### 3.1 변환 결과 `data/motions/K1_rev1/jump_60_130/jump_60_130.{npz,csv}` [확인]
- fps 50, 149 프레임, `joint_pos` (149,23), `body_pos_w` (149,25,3).
- 변환 CSV 와 클램프본 30→50 Hz 계산의 관절 최대 차 2.0e-6 rad. 루트 위치는 1절 분석과 차 5e-5 m(분석 CSV 가 소수 4자리). NPZ 골반 z 0.409~1.057 m 로 1절과 같다.

### 3.2 스모크 run `logs/rsl_rl/cyclo_mimic_k1_rev1_jump130/2026-11-28_23-06-54`
- 처음부터(`resume: false`), 64 env, `max_iterations: 2` [확인: `agent.yaml`, `env.yaml`].
- 2 iteration 완료: `model_0.pt`, `model_1.pt` 저장, 이벤트 파일에 step 0·1 [확인]. 콘솔 로그가 없어 종료 코드와 경고는 [미확인].
- 성능 값은 2 iteration 이라 의미 없다.

### 3.3 `env.yaml` diff (REF → Jump130, 두 파일 모두 1242줄) [확인]
```diff
82c82
<   num_envs: 2048
---
>   num_envs: 64
311c311
<     num_envs: 2048
---
>     num_envs: 64
849c849
< log_dir: /workspace/cyclo_lab/logs/rsl_rl/cyclo_mimic_k1_rev1_jump/2026-11-23_22-57-21
---
> log_dir: /workspace/cyclo_lab/logs/rsl_rl/cyclo_mimic_k1_rev1_jump130/2026-11-28_23-06-54
1073c1073
<     trajectory_file: /workspace/cyclo_lab/source/cyclo_lab/data/motions/K1_rev1/jump/jump.npz
---
>     trajectory_file: /workspace/cyclo_lab/source/cyclo_lab/data/motions/K1_rev1/jump_60_130/jump_60_130.npz
```
**모션 경로 외에 다른 것은 env 수(스모크용 64)와 로그 폴더뿐이다.** 보상, 종료 기준, 이벤트(다리 속도 한계 랜덤화 포함), 행동·관측 지연, 관측, 액션, 시뮬 설정은 REF 와 같다.

### 3.4 `agent.yaml`, `sim2real.yaml` diff [확인]
| 항목 | REF | 스모크 | 본학습에서 |
|---|---|---|---|
| max_iterations | 5000 | 2 | 10000 |
| experiment_name | cyclo_mimic_k1_rev1_jump | cyclo_mimic_k1_rev1_jump130 | 같음(분리) |
| resume / load_run / load_checkpoint | true / 14-37-39 / model_19997.pt | false / 기본 `.*` / 기본 `model_.*.pt` | false |
- 그 밖의 `agent.yaml` 항목과 `sim2real.yaml` 전체는 같다.

### 3.5 삭제
- run 폴더 `…jump130/2026-11-28_23-06-54` 는 지시대로 삭제했다(root 소유라 `docker exec cyclo_lab rm -r`). 빈 상위 폴더 `cyclo_mimic_k1_rev1_jump130/` 는 남겼다. 기존 점프 run 은 건드리지 않았다.
- 삭제 전 복사본: `DATA/smoke_2026-11-28_23-06-54/` (`env.yaml`, `agent.yaml`, `sim2real.yaml`, 이벤트 파일, 두 diff). 체크포인트와 `git/` 은 보관하지 않았다.

## 4. 평가 스크립트 (작성, 실행하지 않음)

`PORT/checks/jump130_bonus_test.py` — `jump_hurdle_test.py` 의 복사본을 확장(원본 미수정).

| 항목 | 내용 |
|---|---|
| `--run` | 학습 run 폴더(`exported/policy.onnx`, `params/sim2real.yaml`). 모션은 `…/jump_60_130/jump_60_130.csv`(2·3단계에서 생성). 생략하면 기존 연습용 점프(d62a95e5)를 기준선으로 시험 |
| `--part hurdle` | 공식 `CourseCfg` 보너스 허들. 접근면까지 거리 d 0.10~1.40 m, 5 cm 간격. 2 s 정지 → 점프 → 평지 스킬 → 0.5 s 정지 → −y 로 보행(방향·중앙 보정) |
| 기록 | 허들 접촉, 허들 넘음, 착지 구간 최대 기울기, 70° 초과 회차·횟수, 골반<0.45 m, 도달 시간 |
| 도달 판정 3가지 | `reach_any`(40 s 안 y ≤ −3.5), `reach_tilt`(그 전에 70° 초과 없음), `reach_dnf`(70° 초과·골반<0.45 m 모두 없음) |
| 40 s 시계 | 랩 라인(y=−1.0)을 넘은 때부터. 그 너머에서 점프하면 버튼부터 |
| `--part flat` | 평면에서 점프 → 평지 스킬로 1.5 m 보행 성공률(15 s, 같은 세 기준) |
| 기본 | `compensate`, seed 1·2·3, 16 env |

- [확인] 문법, pyflakes, `--help`, 정책 덮어쓰기 로더(시뮬 없이 REF run 으로: 연습용 asset 과 파라미터·관측 항 동일, ONNX 124/23).
- [미확인] 시뮬 실행 전체. 첫 실행에서 오류가 날 수 있다. `--run` 없이 `--d-min 0.45 --d-max 0.45 --seeds 1` 로 먼저 짧게 돌려 보면 된다.
- 허들 d 의 정의: 점프 버튼 시점의 골반 중심 → 허들 접근면(y=−1.95).

## 5. 본학습 명령 (실행하지 않음)

### 5.1 학습 (호스트 → 컨테이너)
호스트, 새 터미널:
```bash
docker ps                      # ai_sapiens 가 없어야 한다
docker start cyclo_lab         # 이미 켜져 있으면 그대로
docker exec -it cyclo_lab bash
```
컨테이너:
```bash
cd /workspace/cyclo_lab
${ISAACLAB_PATH}/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Cyclo-Mimic-K1-Rev1-Jump130-v0 --num_envs 2048 --headless --max_iterations 10000 --run_name jump130_scratch
```
- `--resume` 없음. 로그: `logs/rsl_rl/cyclo_mimic_k1_rev1_jump130/<시각>_jump130_scratch/`. 500 마다 저장, 마지막은 `model_9999.pt` [추정: 시작 + N − 1 규칙].
- 소요 약 3.2시간 [추정: REF 가 2048 env 로 4996 iteration 에 95분(`model_20000` 22:57 → `model_24996` 00:32)].

### 5.2 TensorBoard (두 번째 터미널: `docker exec -it cyclo_lab bash`)
```bash
tensorboard --logdir /workspace/cyclo_lab/logs/rsl_rl/cyclo_mimic_k1_rev1_jump130 --port 6006 --bind_all
```
태그 이름은 스모크 이벤트 파일에서 확인. "REF 끝값"은 이전 점프(다른 클립, 25,000 iteration 누적)의 마지막 100 iteration 평균이라 **목표가 아니라 크기 참고**다.

| 태그 | 볼 것 | REF 끝값 |
|---|---|---|
| `Train/mean_episode_length` | 최대 400(8 s)으로 오르는지 | 394 |
| `Episode_Termination/time_out` | 늘어야 한다 | 0.969 |
| `Episode_Termination/end_body_pos` | 발·손 높이 편차 종료. 줄어야 한다(스모크 초기 0.8~0.9) | 0.018 |
| `Episode_Termination/anchor_height` | 몸통 높이 편차. 이륙·착지에서 막히면 늘어난다 | 0.013 |
| `Episode_Termination/anchor_ori` | 기울기 편차 | 0.0002 |
| `Episode_Termination/joint_vel_explosion`, `physx_nan` | 0 이어야 한다 | 0 |
| `Episode_Reward/reference_body_position` / `…orientation` | 상승 후 평탄 | 0.93 / 0.83 |
| `Episode_Reward/reference_anchor_position` / `…orientation` | 전진 1.37 m 를 따라가는지 | 0.35 / 0.45 |
| `Episode_Reward/reference_body_linear_velocity` / `…angular_velocity` | 상승 | 0.71 / 0.59 |
| `Episode_Reward/joint_limit` | 0 에 가까워야 한다. 새 클립은 soft 밖 프레임이 있어 완전히 0 이 아닐 수 있다 [추정] | −0.0095 |
| `Episode_Reward/joint_torque`, `joint_acc`, `action_rate_l2` | 크기가 계속 커지지 않는지 | −0.038, −0.097, −0.49 |
| `Episode_Reward/undesired_contacts` | 0 쪽 | −0.0018 |
| `Metrics/reference_trajectory/error_anchor_pos`, `error_body_pos`, `error_joint_pos` | 감소 | 0.20, 0.065, 0.63 |
| `Metrics/reference_trajectory/start_sampling_top1_bin`, `…entropy` | 어느 구간(3개)에서 실패가 몰리는지 | – |

### 5.3 중간 점검 (3000, 6000 iteration: `model_3000.pt`, `model_6000.pt`)
화면을 보려면 호스트에서 먼저 `xhost +local:docker`. 컨테이너:
```bash
cd /workspace/cyclo_lab
RUN=$(ls -d logs/rsl_rl/cyclo_mimic_k1_rev1_jump130/*_jump130_scratch | tail -1); echo $RUN
${ISAACLAB_PATH}/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Cyclo-Mimic-K1-Rev1-Jump130-Play-v0 --num_envs 1 --checkpoint $PWD/$RUN/model_3000.pt
# 다리 속도 한계를 40 으로(MuJoCo 조건) 보려면 명령 앞에 K1_JUMP_PLAY_VLIM=40
```
| 시점 | 확인 |
|---|---|
| 3000 | 이륙하는지(참조 0.86 s), 착지 직후 종료·리셋 없이 일어서는지. 안 되면 `Episode_Termination` 중 무엇이 큰지 |
| 6000 | 연속 반복에서 착지 안정, 착지 뒤 몸통이 얼마나 숙여지는지(참조 60.9°, 한계 70°), 전진 거리(참조 1.37 m), 발 높이. 속도 한계 40 과 기본값 둘 다 |
- Play 는 프레임 0 에서 시작하고 지연 0, 속도 한계는 기본(11.519 / 20.944)이다(`jump130_env_cfg.py`).
- 학습 중에 play 를 함께 돌리면 GPU 메모리(8 GB)가 모자랄 수 있다 [미확인].
- `play.py` 는 실행할 때마다 `$RUN/exported/` 를 덮어쓴다.

### 5.4 학습 후 평가
컨테이너(내보내기, 1~2분 뒤 Ctrl+C):
```bash
${ISAACLAB_PATH}/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Cyclo-Mimic-K1-Rev1-Jump130-Play-v0 --num_envs 1 --headless --checkpoint $PWD/$RUN/model_9999.pt
```
호스트(`cyclo_lab` 정지 후):
```bash
docker stop cyclo_lab
source ~/rl_project/official/kw_rl_termprj_2026/activate.sh
cd ~/rl_project/official_port
RUN=$(ls -d ~/rl_project/cyclo_lab/logs/rsl_rl/cyclo_mimic_k1_rev1_jump130/*_jump130_scratch | tail -1)
python checks/jump130_bonus_test.py --part flat   --run $RUN --out ~/rl_project/reports/jump130_eval
python checks/jump130_bonus_test.py --part hurdle --run $RUN --out ~/rl_project/reports/jump130_eval
```

## 미확인
- 스모크의 콘솔 로그·종료 코드.
- 본학습 소요 시간(2048 env 추정치), 8 GB 에서 play 동시 실행.
- 공식 평가의 fall 모드.
- 학습 가능성, 학습 시간, 학습 후 성능.
