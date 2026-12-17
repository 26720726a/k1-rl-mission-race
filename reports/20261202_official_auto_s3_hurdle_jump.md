# 공식 맵 자율 주행 확장: S3 슛 → 작은 허들 스킬 → 완주 → 보너스 점프 (2026-12-02)

표기: 소스·실행으로 확인한 것은 근거(파일:줄)를 붙였다. **추정**, **미확인**은 따로 적었다.
경로 약어: `RL`=`~/rl_project`, `PORT`=`RL/official_port`, `CRS`=`RL/official/kw_rl_termprj_2026/mission/src/k1_course`, `CYC`=`RL/cyclo_lab`, `S2R`=`RL/ai_sapiens/ai_sapiens_sim2real`, `OUT`=`RL/reports/20261202_official_auto_s3_hurdle_jump`.
작업 환경: 호스트, official_port 만 사용. 시작 시 `docker ps` 에 `ai_sapiens` 가 켜져 있었고(작업 내내 건드리지 않음), `cyclo_lab` 은 없었다. 컨테이너는 시작·정지하지 않았다.

## 0. 백업 (작업 시작 전)
- 위치: `RL/backup/official_auto_20261202/` (71 MB, 179개 파일), md5 목록 `MD5_all.txt`, 복원 방법 `RESTORE.md`.
- 담은 것: `official_port` 전체, `kick_cmu_right` 슬롯, ai_sapiens `assets/k1/locomotion` 과 `mimic/{kick_left,kick_right,jump}`, 설정 3개(`k1_mission_config.yaml`, `keyboard_mission.yaml`, `skill_gui.yaml`), 작은 허들 run(`…hurdle_relh_top_35k-40k`, ckpt 는 마지막 `model_38300.pt` 만), Jump130 run(`…jump130_scratch`, 마지막 ckpt 만), `jump_60_130` 모션, `tools/kick_cmu_s3/export/model_12000`.
- 공식 레포(6.5 GB)는 복사하지 않고 HEAD `6ebcef6b` 와 `git status --porcelain` 빈 출력(변경 없음)만 기록했다.

## 1. 현황 (수정 전 조사)

### 1.0 먼저 알아야 할 두 가지 (지시문과 소스가 다른 곳)
1. **공식 코스에는 "계단 경로 / 작은 허들 경로" 분기가 없다.** 코스는 "P" 자 한 줄이다: 거친 길(y=0, +x) → 계단(x=L, +y) → 축구(y=L, −x) → 낮은 허들(x=0, −y) → 줄기의 보너스 허들 (`CRS/course_cfg.py:6-16`). 계단은 축구 **앞** 구간이다. 축구 뒤에는 낮은 허들 쪽 길 하나뿐이다. 지시문의 "계단 경로 대신 작은 허들 경로"는 **허들 구간에서 걷는 스킬**(현재 계단 스킬 `SkillStairs`, `PORT/driver.py:179-181`)을 작은 허들 스킬(`SkillHurdle`)로 바꾸는 것으로 해석해 구현했다. 경로(웨이포인트)는 바꾸지 않았다.
2. **지시문 [2]의 "kick_cmu_right 슬롯 교체"는 하지 않았다.** 이유: ① 이미 `PORT/kick_s3_deploy.py` 가 메모리에서 같은 ONNX(`model_12000`, md5 `92f50c5b…`)와 `time_end` 를 덮어쓰고, 슬롯의 `sim2real.yaml` 은 이미 배포 키(`fallback_b`, `goal_distance` 1.48, `goal_height` 0.11, `S2R/assets/k1/mimic/kick_cmu_right/params/sim2real.yaml:195-211`)를 갖고 있다. ② 슬롯은 연습 맵 asset 이라 파일을 바꾸면 "연습 맵에는 적용하지 않는다"는 제약과 충돌한다. 슬롯 ONNX 는 S2 `model_15000` 그대로(md5 `3a6416af…`, `reports/20261201_kickcmu_s3_ckpt_compare.md:201`). 슬롯 교체가 꼭 필요하면 알려 달라(백업에서 되돌릴 수 있다).

### 1.1 기존 자율 주행: 파일과 구조
| 층 | 파일 | 역할 |
|---|---|---|
| 진입 | `PORT/run_mission_s3.py` | `run_port.py` 에 S3 덮어쓰기(`kick_s3_deploy.apply`)·골반 yaw 정렬(`kick_align.install`)·`--kick-auto`·`--seed`·`--record` 를 얹음 (`:130-161`) |
| 루프 | `PORT/run_port.py` | 공식 `run_course.py` 와 같은 흐름. 헤드리스: env 수 = `--runs`, 기본 넘어짐 DNF, 시작 잡음 0.05, 40 s 동안 0.5 m 못 가면 DNF (`:106-129`) |
| 드라이버 | `PORT/driver_kick_s3.py` (킥) ← `PORT/driver.py` (`PortDriver`) ← 공식 `CRS/follower.py` (`CourseFollower`) | 아래 1.1b |
| 스킬 전환 | `PORT/skill_switch.py` (`SkillSwitchPolicy`) | 요청 큐(`PORT.request_skill`) → 진입 → 블렌드 |
| 정책·관측 | `PORT/policies.py`, `PORT/practice.py` | ONNX, 관측 재구성, 모션 참조 |

### 1.1b 알고리즘 조사 (1-b)
**① 경로** — 고정 웨이포인트 + 순수 추종. 경로 계획(A*, 스플라인 계획)은 **없음**. 웨이포인트는 하드코딩이 아니라 `CourseCfg` 에서 계산한다: 거친 길·계단 모서리 `Leg(L,0)`, `Leg(L,L)`, 지그재그 핀마다 `Leg(f.x±0.3, f.gap_y)`, 공 아래 `Leg(bx+0.8, under_y)`, `Leg(bx, under_y)` (`CRS/follower.py:603-612`, `fins()` `course_cfg.py:235-249`). 되돌아오는 길: `Leg(0,L)`, `Leg(0,0)`, `Leg(0,−stem_length+0.4)` (`follower.py:615-617`). 직선 구간을 모서리 반경(기본 0.3 m)으로 둥글게 한 폴리라인(`_rounded_polyline`, `follower.py:431-467`)을 0.05 m 간격으로 샘플한다(`follower.py:471-479`). 속도 상한은 구간별: 기본 `Leg.speed` 0.6, 거친 길 0.4, 계단 0.3, 허들 ±0.8 m 안 0.3 (`follower.py:481-493`).

**② 추종 제어** — pure pursuit. 경로에서 가장 가까운 점을 찾고(`idx` 전후 탐색 창, `follower.py:504-507`), `lookahead`(기본 0.55 m, 지그재그 0.4, 공 근처 0.3) 앞의 점을 목표로: `α = atan2(by,bx)`, `wz = v·2·sin α / ld`, `|α|>1.0` 이면 제자리 회전(v=0.05, wz=±1.0), `|wz|` 상한 1.0 (`follower.py:508-523`). vx 는 앞쪽 0.6 m 구간 속도의 최솟값, 0~1.5 로 clip. **vy 는 항상 0.** 도착 판정은 경로 끝에서 2 샘플(0.1 m) 이내이며 방향 허용 오차는 없음(`follower.py:508-509`). 자세 작업 `PoseTask`: 위치 허용 0.06, 방향 허용 0.08 rad, `wz = clip(2·eyaw, ±1)`, `vx = clip(1.5·ex, 0, v_max)`, 제한 시간 8 s (`follower.py:529-565`). 보행 스킬 범위로 clip(`PORT/driver.py:184-190`).

**③ 상태 추정** — 센서 추정 없음. MuJoCo 정답 좌표를 그대로 읽는다: 루트(골반) 위치 `root_link_pos_w − env_origins`, 방향 `heading_w`, 공 `ball.root_link_pos_w − env_origins` (`CRS/controller.py:83-100`). 좌표계 변환은 env 원점 빼기뿐이고 코스 좌표(x 동, y 북)가 그대로 쓰인다. 필터 없음.

**④ 스킬 전환** — 위치 기반(시간 기반 아님, 상태 머신 아님). `section_skill(x,y)`: 거친 길 → `SkillRough`, 계단 → `SkillStairs`, 허들 구간(`|x|≤w`, 허들 y −0.5 ~ +0.6) → `SkillStairs`, 그 밖 → `SkillFlat` (`PORT/driver.py:172-182`). 바뀌면 `PORT.request_skill` (`driver.py:198-200`). 전환: mimic 중 다른 스킬 요청은 평지를 5 스텝(0.1 s) 거쳐 간다(`skill_switch.py:48, 295`). 진입 때 관측 history·직전 action 초기화, 위치·kp·kd 를 0.1 s smoothstep 블렌드(`S2R/config/k1_mission_config.yaml:26-28`, `skill_switch.py:325`). mimic 은 `time_end` 에서 끝나 `on_complete`(SkillFlat)로 간다(`skill_switch.py:313`, `policies.py:241-247`). 실패·넘어짐 처리는 드라이버에 **없다**: 헤드리스 기본은 DNF(`run_port.py:107`), 뷰어는 R 키로 리스폰하면 마지막 보행 스킬로 복귀(`skill_switch.py:274`).

**⑤ 정렬** — 킥 전에만 있다. `kick_align.py`: 로봇 **골반** yaw 에 참조 모션의 골반 yaw 를 맞춘다(`kick_align.py:25-37`; 기본은 골반 ↔ 몸통 정렬이라 허리 각도만큼 어긋남). `KickTask`(`driver_kick_s3.py:60-201`): 킥 자세 = 학습 기준 프레임 0 의 골반 위치를 **현재 공**과 공→골 방향에 대해 놓은 점(`:89-94`), 0.25 m 뒤 지점으로 이동·회전(`:160-177`) → 정지 판정 → 허용 안(±0.07 m, ±7°)이면 203 호출, 아니면 짧은 보정 명령(`:116-135`), 25 s 넘으면 그 자리에서 호출(`:155-158`). 점프 전 정렬 **없음**.

**⑥ 그 밖** — 충돌 회피 없음(공식 경로는 통로 중앙선을 따르고 `DribbleTask` 는 벽에서 0.3 m 안쪽으로 clamp, `driver.py:68-71`). 재시도 로직 **없음**(드리블은 90 s 시간 제한 `driver.py:41`, 킥은 1회). 필터 **없음**. 공식 심판의 정지 40 s DNF(`run_port.py:128`). 걷기 정책이 0.25 m/s 에 안 움직이는 문제를 피하려고 전진 하한 0.30 (`driver_kick_s3.py:53, 175, 237-244`).

**흐름도 (기존)**
```mermaid
flowchart TD
  S[시작 x=0,y=0] --> RA[route_a: PathTask 순수 추종<br/>거친길→계단→지그재그→공 아래]
  RA -->|스킬: 위치로 선택<br/>Rough / Stairs / Flat| KT[KickTask: 킥 자세로 이동·정지·보정]
  KT -->|±0.07 m, ±7° 안 또는 25 s| K203[203 S3 킥 186 스텝]
  K203 -->|on_complete| W1[평지 1 s 정지]
  W1 --> RB[ReturnTask: PathTask<br/>(0,L)→(0,0)→(0,-4.6)]
  RB -->|허들 구간: SkillStairs| H[낮은 허들 3개]
  H --> LAP[랩선 y=-1.0 → 보너스 허들 y=-2.0 앞에서 걷기 계속<br/>점프 없음]
  Fall[넘어짐] -.헤드리스 DNF / 뷰어 R.-> X[종료]
```
기존 경로는 보너스 허들을 **점프 없이 걸어서** 부딪히는 구성이다(`ReturnTask` 의 마지막 레그가 y=−4.6, `driver_kick_s3.py:221-223`).

### 1.2 공식 코스 수치 (`CourseCfg()` 기본값; L = 28/3 = 9.3333, 통로 반폭 w = 0.596, 배율 L/12 = 0.7778)
| 항목 | 값 | 근거 |
|---|---|---|
| 축구 통로 | y 8.737 ~ 11.479 (`top_y0`, `top_y1`) | `course_cfg.py:226-233` |
| 공 | (1.20, 10.108), 반지름 0.11 | `:112-114, 265-266` |
| 골 중심 x / 골선 | 1.20 / y 11.479, 폭 0.60, 높이 0.40 | `:115-118, 268-270` |
| 득점 판정 | 공 y > 골선 + 0.11 이고 \|x − 1.2\| < 0.30 (한 번이라도 되면 래치) | `:272-275`, `lap_timer.py:68-72` |
| 낮은 허들 | 3개, 높이 **0.143 m**, 두께 0.10, 통로 전폭, y = **7.000 / 5.056 / 3.111** (진행 방향 −y) | `:122-126, 252-261`, `terrain.py:203-206` |
| CP4 (낮은 허들 완료) | 골반 y < 2.111 이고 x < L/2 | `:286-288`, `lap_timer.py:91-93` |
| 랩선(완주 지점) | 골반 y 가 위→아래로 −1.0 통과, \|x\| < 0.796, CP1 통과 필요. CP 가 빠지면 DNF | `:129`, `lap_timer.py:94-103` |
| 보너스 허들 | **높이 0.35 m**, 두께 0.10, 중심 y = −2.0 (접근면 y = −1.95), 통로 전폭 | `:130-132`, `terrain.py:207-209` |
| 보너스 통과 판정 | 랩 완주 후 골반 y 가 −3.5 를 위→아래로 통과(x 조건 없음). 제한 40 s(랩 완주 시각부터). **허들 통과·넘어짐 여부는 검사하지 않음** | `lap_timer.py:104-108`, `referee.py:63-64, 183-186`, `reports/referee_bonus_rules.md` |
| 벽 접촉 | 로봇 어떤 형상이든 벽 body 와 새 접촉, 0.3 s 이내는 1회, **랩선까지만** 집계(허들·바닥·공은 제외) | `referee.py:153-157, 11-13`, `lap_timer.py` 상태 조건 |
| 넘어짐 | 골반 높이 − 지면 < 0.45 m 또는 기울기 > 70° (지속 시간 조건 없음) | `referee.py:159-161`, `course_cfg.py:137` |
| 넘어짐 후 | `dnf`: 랩 중이면 DNF, 랩 완주 후면 랩 유지·보너스만 실패. `respawn`: 계속, R/자동 리스폰이면 `respawns += 1`(랩선 뒤 리스폰도 가산) | `referee.py:168-180`, `lap_timer.py:110-118`, `reports/referee_bonus_rules.md` |

- 축구 이후 경로: 골반이 축구 통로 서쪽 끝(x=−0.6)을 지나 x=0 통로에서 −y 로 내려가는 한 줄이다(`course_cfg.py:304` `hurdles` 회랑 x ∈ [−w, w], y ∈ [−5, top_y1]).
- **슛 실패(노골) 재시도**: 코드·README 어디에도 킥 횟수 제한이나 감점은 없다. 득점은 "언제든 한 번"이면 된다(`README.md:259`: "it may be scored any time before"). 공은 벽 안 통로에 남아 있으면 다시 찰 수 있다. 득점이 없으면 랩선에서 `missed 3_goal` DNF (`lap_timer.py:94-100`). 득점 점수의 가중치와 노골 감점은 **미확인**(README 가 점수식을 싣지 않음).
- **넘어짐 후 행동**: 규칙상 일으켜 세우는 수단은 R(리스폰)뿐이다. 기상 정책은 쓰지 않으므로, 이 자율 주행은 넘어지면 그대로 종료한다(헤드리스 `dnf`). 리스폰 점수 가중치는 **미확인**(`README.md:278` "별도 공지").

### 1.3 등록된 스킬과 실제 연결된 정책 (`practice.load_skill` 로 확인한 실행값)
| 스킬 | 코드 | ONNX | md5 | 비고 |
|---|---|---|---|---|
| 평지 `SkillFlat` | 100 | `S2R/assets/k1/locomotion/velocity/skill_flat/exported/policy.onnx` | 794c3f92 | vx −0.5~1.0, vy ±0.3, wz ±1.0 |
| 험지 `SkillRough` | 101 | `…/skill_rough/…` | 99209ea1 | vx 0~0.8 |
| 계단 `SkillStairs` | 102 | `…/skill_stairs/…` | 9af98f27 | vx 0~0.5, vy ±0.1, wz ±0.5 |
| **작은 허들 `SkillHurdle`** | 103 | `CYC/logs/rsl_rl/k1_mission_hurdle_relh/2026-11-27_23-23-34_hurdle_relh_top_35k-40k/exported/policy.onnx` | 2b99553d | **38300** 번이다. 40000 아님. run 폴더의 마지막 ckpt 가 `model_38300.pt` 이고(40000 은 없음), 내보낸 ONNX 는 2026-11-28 22:18 (`reports/20261128_hurdle_official_port.md` 9.4, 9.8 의 "38300 적용"). 범위는 계단과 같음(`practice.py:52-58`) |
| 기상 `SkillGetup` | 206 | `…/skill_getup/…` | bb286254 | 쓰지 않음 |
| 오른발 킥 `MimicKickCMURight` | 203 | 슬롯 `S2R/assets/k1/mimic/kick_cmu_right/exported/policy.onnx` | 3a6416af (S2 model_15000) | **실행 시** `kick_s3_deploy.yaml` 로 `model_12000`(92f50c5b), `time_end` 3.70 으로 덮어씀 |
| 점프 `MimicJump` | 205 | `CYC/logs/rsl_rl/cyclo_mimic_k1_rev1_jump130/2026-11-28_23-13-48_jump130_scratch/exported/policy.onnx` | 36e862af | Jump130, 모션 `jump_60_130.csv`(149 프레임, 2.98 s, 150 스텝), `practice.py:48-59` |
| 왼발 킥 | 204 | `S2R/assets/k1/mimic/kick_left/…` | e5aaae8c | 쓰지 않음 |

- 슛 관측 `ball_position_b`, `goal_position_b` 의 출처: **MuJoCo 정답 좌표**다. 공은 `ball.data.root_link_pos_w − env_origins`, 골 중심은 `CourseCfg` 의 (`goal_centre_x`, `top_y1 + 0.05`)(`skill_switch.py:132-134, 184`, `policies.py:301-331`). 진입 시점의 공 위치에서 골 방향으로 `goal_distance` 1.48 m, 높이 0.11 m 를 고정한다(`policies.py:320-331`). 따라서 [2]의 "정답 좌표가 아니면 덮어쓰기"는 **필요 없다**(이미 정답 좌표). 공이 없으면 학습값 `fallback_b` 로 간다(`policies.py:302-303`) — 공식 코스에는 항상 공이 있다.

## 2. S3 슛 배포 (지시 [2])
- 배포는 기존 메모리 덮어쓰기 그대로다: `PORT/kick_s3_deploy.yaml` 의 `onnx` = `tools/kick_cmu_s3/export/model_12000/policy.onnx`(md5 `92f50c5b…`), `time_end` 3.70. 실행 로그에 `APPLIED … time_end 3.7000 s -> 186 motion steps`, 3.20 은 161 스텝(`logs/te3.20_seed*.log`). 슬롯 파일은 바꾸지 않았다(1.0절). 배포 전용 키(`fallback_b`, `goal_distance` 1.48, `goal_height` 0.11)는 슬롯 yaml 그대로다.
- 관측 `ball_position_b`, `goal_position_b` 는 MuJoCo 정답 좌표(1.3절 끝). 새 파일에서 덮어쓸 것이 없다.
- 학습 시작 기준점·랜덤 범위 (`CYC/.../kick_cmu_s2/kick_command.py:281, 291`, `kick_cmu_s3_env_cfg.py:172-173`, `PORT/run_kick_view_pelvis.py:31-67`):
  - 기준점 = 학습 클립 프레임 0 의 **골반**이 공·공→골 방향에 대해 놓인 자리(공이 골반 앞 `ahead`, 오른쪽 `right`, 골반 방향 − 킥 방향 `turn`). 코스에서는 현재 공 좌표와 골 중심(`goal_centre_x`, `top_y1 + 0.05`)으로 계산한다(`driver_kick_s3.py:89-94`). 지시문의 "공 좌표 + 오프셋, 방향은 골 중심" 과 같은 구성이다.
  - 학습 랜덤: 공 위치 ±0.10 m(`ball_xy_range`), 로봇 yaw ±0.175 rad(10°).
- **진입 허용**: 지시대로 위치 ≤ 0.08 m, 방향 ≤ 8° 로 설정(`--kick-accept-xy 0.08`, `--kick-accept-yaw 8`; 기존 값은 0.07 / 7°). 벗어나면 기존 `KickTask` 가 보행으로 다시 정렬한다. 25 s 안에 못 맞추면 그 자리에서 호출(`ALIGN_TIMEOUT`).
- `time_end`: 3.70 기본, 3.20 도 같은 조건으로 시험했다(4절).

## 3. 슛 이후 경로: 새 파일과 진입 조건 (지시 [3])
새 파일: `PORT/run_auto_s3_hurdle.py`(실행 진입, `run_mission_s3.py` 복사본), `PORT/driver_s3_hurdle.py`(드라이버). 축구 구간까지는 기존 `KickDriver`/`KickTask` 를 그대로 쓴다.

```mermaid
flowchart TD
  A[route_a 거친길→계단→지그재그→공 아래] --> B[KickTask 정렬 ±0.08 m ±8°]
  B --> C[203 S3 킥 time_end 3.70/3.20]
  C -->|득점 래치| D[HurdleRoute: (0,L)→(0,0)→점프 지점]
  C -->|득점 없음·공 정지·킥 가능| R[1회 재시도: 공 위치로 다시 정렬] --> C
  C -->|득점 없음·재시도 불가| D
  D -->|y≤8.05, |x|≤0.5, 방향 -y ±15°| H[SkillHurdle 0.4 m/s]
  H -->|y<2.61| F[SkillFlat 0.4 m/s → 랩선 y=-1.0]
  F --> J[JumpTask: 허들 접근면 + 0.563 m 로 정렬 ±0.08 m, x ±0.10, ±8°]
  J --> K[205 Jump130 150 스텝] --> W[평지 0.5 s 정지 → -y 보행] --> E[y≤-3.5 보너스]
```

| 스킬 | 진입 조건 | 근거 |
|---|---|---|
| S3 킥 | 공 기준 학습 기준점 오차 ≤ 0.08 m, ≤ 8°, 정지(속도 < 0.08 m/s) | 2절 |
| 작은 허들 | 첫 허들 접근면(y=7.05)에서 **1.0 m 앞**(y ≤ 8.05), \|x\| ≤ 0.5, 방향 −y ± 15°. 못 맞추면 첫 허들 0.2 m 앞(y ≤ 6.8)에서 강제 진입. 속도 0.4 m/s. 종료 y < 2.61(`min(h) − 0.5`, 기존과 같음) | 학습: 첫 링 1.0~1.1 m 앞, 리셋 타일 중심 ±0.5 m, heading 0(`reports/20261127_hurdle_prep.md:133, 191`), 허용 속도 0.3·0.4 가 좋았음(`reports/20261128_hurdle_official_port.md` 9.2). 방향 15° 는 내가 정한 값(**추정**, 학습 조건에 방향 범위 기록 없음) |
| 점프 Jump130 | 골반 → 허들 접근면(y=−1.95) 거리 **0.563 m**(± 0.08), \|x\| ≤ 0.10, 방향 −y ± 8°, 정지 | 아래 |

**점프 이륙 거리 (학습 클립 `jump_60_130`, `PORT/driver_s3_hurdle.py` `clip_takeoff_distance`)**
- 클립 루트가 가장 높은 프레임(60, z 1.057 m)까지 진행 방향 이동 0.613 m − 허들 반두께 0.05 = **0.563 m**: 허들 중심이 정점 아래에 온다.
- 교차 검증(`jump_clear.py`): 클립 각 프레임에서 두 발의 충돌 형상 상자를 허들 슬랩(높이 0.35, 두께 0.10)과 겹침 검사 → 겹치지 않는 거리 범위 **0.25 ~ 0.88 m**, 가운데 0.565 m. 정점 계산과 일치한다.
- 이전 실험(`reports/jump130_eval/hurdle/hurdle_trials.csv`, 정지 후 점프 32~16회): d 0.50~0.75 에서 허들 통과 15~16/16, 0.45 이하·0.90 이상에서 급락. 0.563 은 이 범위 안이다.
- 점프 뒤 150 스텝(3.0 s) 지나면 평지로 돌아간다(`reports/20261129_jump130_port.md` 4절).

**슛 실패(노골) 시**: 규칙상 킥 횟수 제한·감점 규정이 없다(1.2절). 구현: 킥 뒤 공이 0.5 s 이상 멈추고(속도 < 0.05 m/s) 통로 안쪽·마지막 핀 서쪽이면 **1회** 다시 정렬해 킥, 아니면 다음 구간으로 진행(`KickRetry`). **시험 결과: 득점 못한 회차는 있었지만(seed 29) 재시도가 실제로 실행된 적은 없다**(4.4절). 재시도 성공 경로는 **미확인**.
**넘어짐 시**: 규칙상 일으켜 세우는 수단은 R(리스폰)뿐이고 기상 정책은 쓰지 않는다. 시험은 README 의 통계 명령과 같은 `--fall respawn`(1 s 뒤 자동 리스폰, 횟수 가산)으로 했다. 드라이버에 넘어짐 전용 동작은 없다(리스폰되면 마지막 보행 스킬로 돌아가고 `on_respawn` 으로 경로 재탐색).

## 4. 검증 (공식 맵, CPU, 헤드리스)
조건: `run_auto_s3_hurdle.py --no-viewer --runs 1 --seed N --device cpu --kick-time-end T`, 회차마다 별도 프로세스(8 병렬, 스레드 2), `--fall respawn`, 시작 잡음 0.05, 킥 허용 0.08 m / 8°. 로그 `OUT/runs/te<T>_seed<NN>/`(`mission_log.npz`, `mission.json`, `course_runs.csv`), 회차별 표 `OUT/all_runs.json`(분석: `PORT/analyze_auto_s3_hurdle.py`).
**"넘어짐" 정의**: 점프 착지 구간(버튼 ~ +3.2 s)의 낙상 판정은 제외했다(지시). 그 판정 자체는 4.3절에 따로 적었다.

### 4.1 구간별 통과 (한 회차가 앞 구간을 통과해야 다음으로 셈, 도달한 회차 기준)
| 구간 | 3.70, seed 0~19 (20) | 3.20, seed 0~19 (20) | 3.70, 추가 seed 20~34 (15) | 3.70 합계 (35) |
|---|---|---|---|---|
| 축구 득점 (CP3) | 18 | 18 | 14 | 32 (91 %) |
| 작은 허들 1 / 2 / 3 | 18 / 18 / 18 | 18 / 18 / 18 | 14 / 14 / 14 | 32 / 32 / 32 |
| CP4 (낮은 허들 완료) | 18 | 18 | 14 | 32 |
| 완주(랩선) | 18 | 18 | 14 | 32 |
| 보너스 허들 통과 (y<−2.15) | 18 | 18 | 14 | 32 |
| 보너스 (y ≤ −3.5) | 18 | 18 | 14 | 32 |
| 벽 접촉 1회 이상 | 13 | 10 | 8 | 21 |
| 넘어짐(착지 제외) | 1 (seed 14) | 1 (seed 14) | 2 (seed 24, 27) | 3 |
- **득점 이후는 도달한 32/32 가 전부 8개 구간을 통과**했다. 실패는 모두 득점 **이전**(DNF 5회: seed 14 ×2, 19 ×2, 29 ×1).
- 허들 구간: 진입 게이트는 50/50 정상 통과(강제 진입 0, 진입 y 8.04~8.05, x −0.04~0.05). 이 구간의 **넘어짐 0**, 허들 1→3 소요 8.9~11.6 s(평균 10.2). 이전 계단 스킬 실행(`reports/20261201_kickcmu_s3_official_deploy.md` 3.3절)에서는 허들 구간 넘어짐 6/20 이었다(조건: 이전은 `dnf` 모드, 이번은 `respawn`; 단순 비교 불가).
- 벽 접촉 첫 위치 37회: 허들 통로(y<8.5, x<1) 24, 거친 길 13, 축구 1.

### 4.2 time_end 비교 (같은 seed 18쌍)
| | 3.70 | 3.20 | 차이 |
|---|---|---|---|
| 득점 시각 | — | — | 0.00 s (킥 호출·득점 시각 같음) |
| 완주 시간 | 평균 131.1 s(전체 18) | 130.7 s | 쌍별 −0.39 s (−2.06 ~ +0.86) |
| 보너스 도달 시간 | 146.4 s | 144.4 s | 쌍별 −1.98 s (−20.8 ~ +3.58) |
| 벽 접촉 합계 | 14 | 13 | 같음 수준 |
| 킥 진입 자세 | 같음 (킥 전까지 두 설정은 비트 단위로 동일) | | |
- 득점·구간 통과는 두 설정이 같다. 시간 차이는 킥 뒤 시각 차이보다 이후 정렬(점프 앞 정렬 2.9~25 s)의 흩어짐이 커서 의미 있는 차이로 보기 어렵다(**추정**).

### 4.3 진입 오차 (50 회: 두 설정 합산 킥/점프까지 도달한 회차, 킥은 실제 `time_end` 무관)
| 항목 | 최소 | 중앙값 | 최대 |
|---|---|---|---|
| 킥 진입 x 오차 m | −0.068 | −0.017 | +0.056 |
| 킥 진입 y 오차 m | −0.039 | +0.038 | +0.080 |
| 킥 진입 방향 오차 ° | −6.5 | −0.9 | +6.2 |
| 킥 정렬 시간 s | 4.5 | 7.7 | 16.3 |
| 점프 이륙 거리 d m (목표 0.563) | 0.495 | 0.596 | 0.700 |
| 점프 d 오차 m | −0.068 | +0.033 | +0.137 |
| 점프 횡 오차 \|x\| m | −0.092 | −0.018 | +0.061 |
| 점프 방향 오차 ° | −7.6 | −1.1 | +8.0 |
| 점프 정렬 시간 s | 2.9 | 6.5 | 25.0 |
| 점프 정점 y (허들 중심 −2.0) | −1.95 | −1.86 | −1.72 |
- 킥 정렬 25 s 초과는 매트릭스 55회에서 0회(진단 실행 seed 29 에서만 1회, 4.4절). 점프 정렬 25 s 초과 2회(두 번 모두 그 자리에서 눌렀고 한 번은 d 오차 +0.137 m).
- 점프(50회 전부 도달): 허들 통과 50/50. 착지 구간 최대 기울기 중앙값 71.9°(61.6~86.0), 골반 최저 중앙값 0.449 m(0.408~0.487). 심판 판정식(기울기 > 70° 또는 골반 < 0.45 m)에 걸린 회차는 50회 중 46회다. 모두 리스폰 없이 일어섰다. **`--fall dnf` 모드였다면 이 46회는 보너스 실패가 된다**(`lap_timer.py:110-118`, 완주 후라 랩은 유지).
- 점프 버튼부터 보너스까지 평균 7.1 s.
- 킥 진입 y 오차 중앙값이 +0.038 m 로 한쪽(+)에 치우쳤다. 원인은 **미확인**.

### 4.4 실패 원인 (측정값)
| 실패 | 회차 | 측정 |
|---|---|---|
| 거친 길 넘어짐 → 정지 DNF | seed 14 (두 설정 동일) | 거친 길 18.1 s 에 (3.54, 0.26) 에서 넘어짐 후 3번 리스폰, 벽 접촉 36회, 완주 못하고 129.8 s 에 정지 DNF. 시뮬 로그에 "height field collision overflow" 경고(원인 관계 **미확인**). 거친 길은 기존 코드 구간이다 |
| 공 옆 정지 DNF | seed 19 (두 설정 동일), seed 29 | 두 회차 모두 (2.3, 10.0~10.3) 에서 방향 −115~−131° 로 서서 150 s 동안 0.0003 m/s. 같은 자세에 공식 `PathTask` 를 재생하면 vx 0.25 (seed 19) / 0.30 (seed 29) 를 계속 낸다(`OUT/` 분석 스크립트 출력). 기존 `KickDriver` 의 전진 하한(0.30)은 공에서 1.0 m 안(`driver_kick_s3.py:241`)에만 적용되는데 이 자리는 공에서 1.1 m 다 |
| 킥 정렬 시간 초과 → 노골 | seed 29, 진단 실행 | 정지 구간을 풀어 주니(아래) 킥 자세 정렬이 25 s 를 넘겨(rel_y 0.28 m 에서 호출, 보정 11회) 득점 실패. 재시도 판정은 "공 8 s 뒤에도 움직임"으로 건너뜀, 공 최종 (−0.26, 10.00) |

진단 실행(`OUT/diag/`, 환경변수 `K1_AUTO_STALL_VX=0.40` 로 전진 하한을 올림; 기본 꺼짐, 결과표에 넣지 않음):
- seed 19: **8개 구간 전부 통과**(득점 140.8 s, 보너스 199.3 s). 즉 정지 원인 후보 1순위는 소형 전진 명령에 평지 정책이 서 있는 것이다. 단 seed 29 는 명령이 0.30 이었는데도 서 있었으므로 0.25 미만 문제만은 아니다(**추정**: 회전 직후 시작 불능 등).
- seed 29: 정지는 풀렸으나 킥 정렬 실패로 노골 DNF(위 표).
- 지시의 "실패 구간만 단독 30회 반복"은 **하지 않았다**: 환경에 시작 위치 지정 기능이 없어(`CRS/env_cfg.py:90-98` 은 (0,0) 고정 + 잡음) 별도 하네스가 필요한데 정책 재학습이 금지이고 실패 구간이 기존 코드 구간이라 보류했다. 대신 전체 코스 추가 15회(seed 20~34)를 돌렸고 두 번째 정지 사례(seed 29)를 얻었다. 사용자가 지시한 중단(30회 중 15회까지) 뒤의 결과다.
- 재시도 시험: `--kick-miss-test 35`(첫 킥 조준을 35° 틀기) seed 0 → 정책이 실제 골을 보고 차서 **첫 킥에 득점**(재시도 없이 8개 구간 통과). 재시도 성공 경로는 한 번도 실행되지 못했다(**미확인**).

### 4.5 최고 기록 (4-b)
- 선정: 20 seed × 2 time_end(40회) 중 ① 8개 구간 통과 ② 벽 접촉 0 · 착지 외 넘어짐 0 ③ 총 시간(보너스 시각) 최소 → **time_end 3.20, seed 4**. (착지 낙상 판정은 지시에 따라 무시. 판정을 포함하면 조건 ②를 만족하는 회차가 없다.)
- 같은 seed·설정 재실행(`OUT/rerun/te3.20_seed04`)과 원본(`OUT/runs/te3.20_seed04`)을 비교: **6061 스텝 전부에서 위치·방향·qpos 의 차이 0**(최대 절대차 0.0), 구간 통과·시각 같음.

seed 4, time_end 3.20. 에피소드 시각 = 시뮬 시작부터, 출발선 시각 = 출발선(x=1.0) 통과 2.52 s 를 0 으로 한 값(심판 CSV 기준).
| 구간 | 에피소드 s | 출발선 기준 s |
|---|---|---|
| 킥 호출(203) | 78.46 | 75.94 |
| 득점 (CP3) | 80.48 | 77.96 |
| 작은 허들 1 / 2 / 3 통과(골반이 허들 뒤 0.15 m) | 93.10 / 97.64 / 102.30 | 90.58 / 95.12 / 99.78 |
| CP4 | 104.60 | 102.08 |
| 완주(랩선) | 110.76 | **108.24** |
| 점프 버튼(205) | 114.96 | 112.44 |
| 보너스 허들 통과(y < −2.15) | 116.24 | 113.72 |
| 보너스 (y ≤ −3.5) | 121.20 | **118.68** |
- 총 시간 118.68 s(보너스 포함). 벽 접촉 0, 리스폰 0, 착지 구간 낙상 판정 1회(무시).
- 구간별 시각 전체는 `OUT/all_runs.json` 의 해당 항목(`goal_t_s`, `h1_t_s`…, `cp_s`, `jump_t_s`, `bonus_t_s`).
- 영상: `OUT/videos/best_run.mp4`(50 fps, 1280×720: 왼쪽 전체 맵 위에서 본 시점, 오른쪽 로봇 추적 시점; 121.2 s). 같은 형식으로 `success_te3.70_seed18.mp4`(완주 대표, 128.1 s), `failure_te3.70_seed19.mp4`(공 옆 정지 실패 대표, sim 60~150 s, 90 s). 첫 렌더에 버그가 있어 같은 파일명으로 덮어썼다. 완주 대표는 최고 기록과 별개 회차(3.70)다.

## 5. 바꾼 것, 새 파일, 추천, 실행 명령

### 5.1 바꾼 것 / 새 파일
- **기존 파일은 하나도 바꾸지 않았다.** `diff -rq backup/official_auto_20261202/official_port official_port`(`__pycache__` 제외): 차이는 새 파일 4개뿐. `kick_cmu_right` 슬롯과 `k1_mission_config.yaml` 은 백업과 동일, 공식 레포 `git status --porcelain` 빈 출력(HEAD `6ebcef6`). 연습 맵 빌드·config 변경 없음. 컨테이너는 켜거나 끄지 않았다(`ai_sapiens` 는 작업 내내 켜져 있었고 `cyclo_lab` 은 없었다).
- 새 파일 (`PORT/`): `run_auto_s3_hurdle.py`(실행 진입), `driver_s3_hurdle.py`(킥 재시도, 허들 경로·스킬 선택, 점프 정렬·호출), `analyze_auto_s3_hurdle.py`(회차별 표), `render_auto_s3_hurdle.py`(영상). 기록 CSV 기본값 `PORT/auto_s3_hurdle_runs.csv`(헤드리스 `--record` 시 `DIR/course_runs.csv`).
- 보고서 폴더 `OUT/`: `runs/`(55회 기록), `rerun/`(최고 기록 재실행), `diag/`(진단 3회), `logs/`, `videos/`, `all_runs.json`, `run_matrix.sh`, `jobs*.txt`, `jump_clear.py`(점프 거리 겹침 검사).
- `--kick-onnx`, `--kick-time-end` 로 덮어쓴 값은 메모리에만 있고 파일에 쓰이지 않는다. 진단 환경변수 `K1_AUTO_STALL_VX` 는 기본 꺼져 있다.

### 5.2 추천 설정
| 항목 | 추천 | 근거 |
|---|---|---|
| `time_end` | **3.70** (기본 유지) | 이번 시험에서 득점·구간 통과·벽 접촉이 3.20 과 같고 시간 차이는 쌍별 −0.4 ~ −2 s 로 흩어짐이 더 큼(4.2절). 이전 비교에서 전환 뒤 자세 흔들림이 3.70 에서 가장 작았다(`reports/20261201_kickcmu_s3_official_deploy.md` 2.2절). 시간이 급하면 3.20 도 같은 결과 |
| 킥 진입 허용 | **0.08 m / 8°** 유지 | 매트릭스 55회에서 정렬 시간 초과 0회, 허용 밖 호출 0회. 단 y 오차가 허용 끝(+0.080)까지 쓰였으므로 더 넓히지 말 것 |
| 점프 허용 | d ±0.08 m, x ±0.10 m, 방향 ±8° | 50/50 허들 통과(d 오차 −0.068 ~ +0.137) |
| 공 옆 정지 대책(선택) | `K1_AUTO_STALL_VX=0.40` | seed 19 는 풀렸으나 seed 29 는 킥 정렬 실패로 DNF, 다른 회차에 대한 영향은 **미확인**(35회로 재검증 필요). 그래서 기본값으로 켜지 않았다 |
| fall 모드 | `respawn` | `dnf` 면 점프 착지 판정 46/50 이 보너스 실패가 된다(4.3절) |

### 5.3 GUI 실행 명령 (직접 볼 때)
```bash
source ~/rl_project/official/kw_rl_termprj_2026/activate.sh
cd ~/rl_project
docker ps --format '{{.Names}}'     # cyclo_lab 이 있으면 먼저 사용자가 정지(자동 정지하지 않음)
python official_port/run_auto_s3_hurdle.py --no-gui                          # 뷰어, 무인 전 구간 (time_end 3.70)
python official_port/run_auto_s3_hurdle.py --no-gui --kick-time-end 3.2      # 킥 3.20
python official_port/run_auto_s3_hurdle.py --seed 4 --kick-time-end 3.2   # 최고 기록 설정(뷰어는 시작 잡음 0 이라 같은 궤적은 아님)
```
- 뷰어 HUD 좌하단에 Skill / Drive / Cmd 가 표시된다. 뷰어 키: R 리스폰, Enter 새 run, Space 정지.
- 뷰어 실행은 이번 작업에서 **띄워 보지 않았다**(헤드리스만 검증). `--no-gui` 는 연습용 Tk 창 없이 뷰어만 띄운다. DISPLAY(:0, wayland-0)는 설정돼 있었다.
- 헤드리스 재현: `OUT/run_matrix.sh <time_end> <seed>` (예: `./run_matrix.sh 3.20 4`, 결과 `runs/te3.20_seed04`가 이미 있으면 종료).
- 영상 다시 만들기: `MUJOCO_GL=egl python official_port/render_auto_s3_hurdle.py <기록 폴더> 0 <출력 mp4> [--start S --end S]`(출력 파일이 있으면 중단하므로 새 이름으로).

## 6. 미확인 / 한계
- **뷰어(GUI) 실행**: 시험하지 않음.
- **재시도 성공 경로**: 노골 회차(진단 seed 29)에서 "공이 8 s 뒤에도 움직여 재시도 불가"로 건너뛰었고, 강제 노골 시험은 득점해서 실행되지 못했다. 재시도 킥이 득점하는지 **미확인**.
- **계단 스킬 대비 허들 스킬의 효과**: 이전 실행(`dnf` 모드)과 이번(`respawn`)이 조건이 달라 직접 비교 불가. 같은 조건의 대조 실행 없음.
- **공식 평가 방식**(`respawn`/`dnf`)과 리스폰·벽 접촉 가중치: 미확인(`README.md:278` "별도 공지").
- **낙상 판정 46/50**: 점프 착지에서 골반 0.408~0.487 m·기울기 최대 61.6~86.0° 가 판정식에 걸렸다. 리스폰은 없었다. 평가가 착지 직후 낙상을 감점하는지 **미확인**.
- **실패 구간 단독 30회 반복**: 하지 않음(4.4절 사유). 거친 길 seed 14 의 원인(높이장 충돌 경고와의 관계), 공 옆 정지(seed 19, 29)의 정확한 원인은 **추정**.
- 허들 진입 방향 허용 15° 는 학습 기록에 근거가 없는 내 선택(**추정**). 허들 구간은 모든 회차가 게이트를 정상 통과해서 다른 값의 영향은 보지 못했다.
- CUDA, 시작 잡음 0.05 이외 값, 추가 seed 35 이후, `time_end` 3.70 / 3.20 이외 값은 시험하지 않았다. 추가 30회는 사용자 지시로 15회(seed 20~34)에서 중단했다.
