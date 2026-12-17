# K1 Mission Race — 수식·알고리즘 문서 (소스 직접 확인판)

- 작성: 2026-11-18. 읽기 전용 분석(프로젝트 코드는 수정하지 않음). `ANALYSIS.md`의 후속 문서.
- 표기: **미확인** = 소스에서 직접 확인하지 못함. `⚠️` = 주의/불일치 가능성. "유도" = 소스 공식에 설정값을 대입해 내가 계산한 값(소스에 값이 적혀 있는 것이 아님).
- 대상 태스크: `Cyclo-Velocity-Flat-K1-Rev1-v0`, `Cyclo-Mission-{Rough,Stairs,Ball,Hurdle}-K1-Rev1-v0`
- 경로 약어 (모두 `~/rl_project/` 기준)

| 약어 | 실제 경로 |
|---|---|
| `VEL` | `cyclo_lab/source/cyclo_lab/cyclo_lab/manager_based/locomotion/velocity` |
| `MIS` | `VEL/config/k1_mission` |
| `FLAT` | `VEL/config/k1_rev1/flat_env_cfg.py` |
| `ISL` | `cyclo_lab/third_party/IsaacLab/source` |
| `ISLm` | `ISL/isaaclab/isaaclab` (코어), `ISLt` = `ISL/isaaclab_tasks/isaaclab_tasks`, `ISLr` = `ISL/isaaclab_rl/isaaclab_rl` |
| `RSL` | 컨테이너 `cyclo_lab` 내 `/isaac-sim/kit/python/lib/python3.11/site-packages/rsl_rl/` (호스트에는 설치돼 있지 않음) |
| `LOG` | `cyclo_lab/logs/rsl_rl/` |
| `S2R` | `ai_sapiens/ai_sapiens_sim2real` |

- **로그 주의**: `LOG`의 모든 런은 스모크 테스트다(stairs 50 iter·16 env, ball 10 iter·16 env, rough/hurdle `exported`가 있는 런은 2048 env, flat 2 iter·64 env — 각 `params/agent.yaml`·`env.yaml`). 학습 성능 수치는 이 문서에 없다.

---

## A. 보상

### A.1 K1Rev1Rewards 26개 term (`FLAT:105-255`)

공통 정의 (아래 수식에서 사용):
- $\Delta t$ = `env.step_dt` = `sim.dt × decimation` = 0.005×4 = **0.02 s** (`VEL/velocity_env_cfg.py:310,313`)
- $q_j,\dot q_j,\ddot q_j$: 관절 위치·속도·가속도. $\ddot q$ 는 **유한차분** $(\dot q_t-\dot q_{t-1})/\Delta t_{sim}$ (`ISLm/assets/articulation/articulation_data.py:744-753`)
- $q^{def}_j$: `default_joint_pos` (`ROB`=`cyclo_lab/source/cyclo_lab/cyclo_lab/assets/robots/K1_rev1.py:71-85`), $[l_j,u_j]$: soft limit (`soft_joint_pos_limit_factor=0.9`, `K1_rev1.py:86`)
- $\tau_j$: `applied_torque` = 액추에이터 `applied_effort`(effort limit 클리핑 후) (`articulation.py:1869`, `ISLm/actuators/actuator_base.py:355-364`)
- $\mathbf v^b,\boldsymbol\omega^b$: 루트(`pelvis`) 몸통 프레임 속도, $\mathbf v^w,\boldsymbol\omega^w$: 월드 프레임. 루트 링크가 `pelvis`임은 URDF에서 부모 없는 링크를 계산해 확인(`ai_sapiens/ai_sapiens_description/urdf/k1_rev1/k1.urdf`, `cyclo_lab/third_party/…/k1.urdf`와 바이트 동일).
- $\mathbf g^b$ = `projected_gravity_b` = $R(q_{root})^{-1}\,\hat{\mathbf g}_w$, $\hat{\mathbf g}_w=(0,0,-1)$ (`articulation_data.py:56-60, 760-762`)
- 접촉: $c_b = \big[\max_{h\in\{1,2,3\}}\|\mathbf F_{b,h}\| > \theta\big]$, `net_forces_w_history`(history_length=3, 센서 갱신 주기 = `sim.dt`; `VEL/velocity_env_cfg.py:76,322`)
- 발 집합 $\mathcal F=\{$left/right `_ankle_roll_link`$\}$ (regex `.*_ankle_roll_link`)
- $\mathrm{fc}_i$ = `compute_first_contact(step_dt)` = $[t^{contact}_i>0]\cdot[t^{contact}_i < \Delta t + \epsilon]$ (`ISLm/sensors/contact_sensor/contact_sensor.py:212-214`), 접촉 판정 `force_threshold=1.0 N` (`contact_sensor_cfg.py:42`, `contact_sensor.py:415`)

| # | term | weight | 수식 (소스 그대로) | 좌표계 / 적용 대상 | 파라미터 | 근거 (함수 / cfg) |
|--:|---|---:|---|---|---|---|
| 1 | termination_penalty | −200 | $\mathbb 1[\text{terminated}]$ (time-out 제외) | – | – | `ISLm/envs/mdp/rewards.py:36-38` / `FLAT:109` |
| 2 | track_lin_vel_xy_exp | +1.0 | $\exp\!\big(-\lVert \mathbf v^{cmd}_{xy}-\mathbf v^{yaw}_{xy}\rVert^2/\sigma^2\big)$, $\mathbf v^{yaw}=R(q_{yaw})^{-1}\mathbf v^w$ | **yaw 프레임**(월드 속도를 root yaw만의 쿼터니언 역회전). 명령은 base 프레임 `vel_command_b` | σ=0.5 (분모 0.25) | `ISLt/.../velocity/mdp/rewards.py:87-97` / `FLAT:110-114` |
| 3 | track_ang_vel_z_exp | +1.0 | $\exp\!\big(-(\omega^{cmd}_z-\omega^{w}_z)^2/\sigma^2\big)$ | **월드** z축 각속도 | σ=0.5 | `ISLt/.../rewards.py:100-107` / `FLAT:115-117` |
| 4 | alive | +0.15 | $\mathbb 1[\lnot\text{terminated}]$ (time-out 스텝도 1) | – | – | `ISLm/envs/mdp/rewards.py:31-33` / `FLAT:118` |
| 5 | base_height | −10 | $(z^{w}_{root}-0.80)^2$ | **월드 z 절대값**(`sensor_cfg=None`) | target 0.80 | `ISLm/envs/mdp/rewards.py:100-122` / `FLAT:119-123` |
| 6 | lin_vel_z_l2 | −2.0 | $(v^{b}_z)^2$ | **몸통 프레임** z 선속도 | – | `rewards.py:76-80` / `FLAT:124` |
| 7 | ang_vel_xy_l2 | −0.1 | $(\omega^{b}_x)^2+(\omega^{b}_y)^2$ | 몸통 프레임 | – | `rewards.py:83-87` / `FLAT:125` |
| 8 | undesired_contacts | −1.0 | $\sum_{b\in\mathcal U}\mathbb 1[c_b]$ | $\mathcal U$ = regex `(?!.*ankle.*).*` 에 매칭되는 body (URDF 링크 25개 중 이름에 `ankle`이 없는 21개; Isaac에서 fixed joint 병합 여부는 **미확인**). `pelvis`·`torso_link` 포함 | θ=1.0 N | `rewards.py:260-268` / `FLAT:126-133` |
| 9 | flat_orientation_l2 | −5.0 | $(g^b_x)^2+(g^b_y)^2$ | 몸통 프레임 투영 중력 | – | `rewards.py:90-97` / `FLAT:134` |
| 10 | action_rate_l2 | −0.10 | $\sum_j (a_{t,j}-a_{t-1,j})^2$ (raw action, 23차원) | – | – | `rewards.py:245-247` / `FLAT:135` |
| 11 | dof_acc_l2 | −5e−7 | $\sum_{j\in\mathcal J_L}\ddot q_j^{\,2}$ | $\mathcal J_L$ = `.*_hip_.*`, `.*_knee_joint`, `.*_ankle_.*` = 12관절 (waist·팔 제외) | – | `rewards.py:163-170` / `FLAT:136-140` |
| 12 | dof_torques_l2 | −3e−6 | $\sum_{j\in\mathcal J_L}\tau_j^2$ | 위와 동일 12관절 | – | `rewards.py:136-143` / `FLAT:141-145` |
| 13 | feet_air_time | +1.0 | 걷기: $\sum_{i\in\mathcal F}(t^{air,last}_i-0.4)\,\mathrm{fc}_i$ ; **서 있으면(‖cmd_xy‖<0.1) 상수 1** | 발 접촉센서 `contact_forces` | target 0.4 s, stand_thr 0.1 | `VEL/mdp/rewards.py:36-55` / `FLAT:146-155` |
| 14 | feet_single_contact | +0.1 | $\mathbb 1[(n_c=1)\lor(n_c=2\land\min t^{c}<0.2)\lor(n_c=0\land\min t^{air}<0.2)]$, $n_c=\#\{t^{c}_i>0\}$ ; **서 있으면(‖cmd_xy‖<0.1 ∧ \|cmd_yaw\|<0.1) 상수 1** | 두 발 | window 0.2 s | `VEL/mdp/rewards.py:58-83` / `FLAT:156-165` |
| 15 | feet_slide | −0.2 | $\sum_{i\in\mathcal F}\lVert \mathbf v^w_{i,xy}\rVert\cdot\mathbb 1[c_i]$ | **월드** 발 xy 속도 × 접촉 | θ=1.0 N | `ISLt/.../rewards.py:70-84` / `FLAT:166-173` |
| 16 | feet_touchdown_acc | −0.002 | $\sum_i \mathrm{fc}_i\cdot\max(\lVert \mathbf a^w_i\rVert-50,\,0)$ | 월드 발 선가속도 | thr 50 | `VEL/mdp/rewards.py:86-101` / `FLAT:174-182` |
| 17 | feet_clearance | +0.3 | $\exp\!\Big(-\sum_i (z^w_i-0.1)^2\tanh(2\lVert\mathbf v^w_{i,xy}\rVert)\,/\,0.05\Big)$ | **월드 z 절대값**, 링크 원점 기준(`body_pos_w`) | std 0.05, tanh_mult 2, target 0.1 m | `VEL/mdp/rewards.py:25-33` / `FLAT:183-192` |
| 18 | feet_orientation_l2 | −0.2 | $\sum_i \big[(g^{foot_i}_x)^2+(g^{foot_i}_y)^2\big]$, $\mathbf g^{foot_i}=R(q_i)^{-1}\hat{\mathbf g}_w$ | 각 발 링크 프레임 | – | `VEL/mdp/rewards.py:120-127` / `FLAT:193-197` |
| 19 | feet_touchdown_xy_vel_l2 | −0.05 | $\sum_i \mathrm{fc}_i\,\lVert\mathbf v^w_{i,xy}\rVert^2$ | 월드 | – | `VEL/mdp/rewards.py:104-117` / `FLAT:198-205` |
| 20 | dof_pos_limits | −5.0 | $\sum_j\big[\max(0,l_j-q_j)+\max(0,q_j-u_j)\big]$ (soft limit) | 23관절 전체 | factor 0.9 | `rewards.py:182-196` / `FLAT:207` |
| 21 | joint_deviation_hip | −0.5 | $\sum_{j\in S}\lvert q_j-q^{def}_j\rvert$ | S=`.*_hip_yaw_joint`,`.*_hip_roll_joint` (4) | – | `rewards.py:173-179` / `FLAT:208-212` |
| 22 | joint_deviation_arms | −0.1 | 〃 | S=`.*_shoulder_roll`,`.*_shoulder_yaw`,`.*_wrist_roll` (6) | – | `FLAT:213-226` |
| 23 | joint_deviation_shoulder_pitch | −0.1 | 〃 | S=`.*_shoulder_pitch_joint` (2) | – | `FLAT:227-231` |
| 24 | joint_deviation_elbow | −0.1 | 〃 | S=`.*_elbow_joint` (2) | – | `FLAT:232-236` |
| 25 | joint_deviation_arm_lateral | −0.5 | 〃 | **#22와 동일 6관절** → 실효 −0.6 | – | `FLAT:237-250` |
| 26 | joint_deviation_torso | −1.0 | 〃 | S=`waist_yaw_joint` (1) | – | `FLAT:251-255` |

- 부모 `RewardsCfg`의 11개 term(`VEL/velocity_env_cfg.py:233-265`)은 모두 위 표로 덮어써진다(같은 이름 재정의). `FLAT:314`의 `joint_deviation_ankle_pitch = None` 은 존재하지 않는 이름이라 효과 없음.
- 4개 mission 태스크 모두 위 26개가 그대로 들어간다(`LOG/k1_mission_*/*/params/env.yaml` 의 `rewards` 키와 가중치를 각각 확인; §A.5).
- **서 있는 환경(명령 0, 비율 `rel_standing_envs`=0.2)** 에서는 #13이 매 스텝 +1.0, #14가 +1.0으로 고정된다 → 해당 환경 기여는 $1.0\cdot\Delta t+0.1\cdot\Delta t=0.022$/스텝.

### A.2 RewardManager 합산 (`ISLm/managers/reward_manager.py:128-158`)

$$
r_t=\sum_{k:\,w_k\neq 0} w_k\, f_k(s_t)\,\Delta t,\qquad \Delta t=\texttt{step\_dt}=0.02
$$

| 단계 | 코드 | 줄 |
|---|---|---|
| 가중치 0이면 건너뜀 | `if term_cfg.weight == 0.0: … continue` | `:145-147` |
| term 값 | `value = func(env, **params) * weight * dt` | `:149` |
| 총 보상 | `_reward_buf += value` (단순 합) | `:151` |
| 에피소드 합 누적 | `_episode_sums[name] += value` | `:153` |
| 스텝 보상 기록 | `_step_reward[:, i] = value / dt` | `:156` |
| 호출 | `reward_manager.compute(dt=self.step_dt)` | `ISLm/envs/manager_based_rl_env.py:209` |

- 즉 **모든 term에 weight × dt(=0.02)가 곱해지고**, 정규화/클리핑은 없다. 예: termination penalty는 종료 스텝에 $-200\times0.02=-4.0$, alive는 스텝당 $0.15\times0.02=0.003$.
- 같은 스텝 안의 순서: 종료 판정 `:205` → 보상 계산 `:209` → 리셋 `:217-222` → 명령 갱신 `:232` → interval 이벤트 `:234-235` → 관측 계산 `:238`.

### A.3 로그의 `Episode_Reward/<term>`

- 생성: `RewardManager.reset(env_ids)` (`reward_manager.py:100-126`)

$$
\texttt{Episode\_Reward/}k=\frac{1}{|E|}\sum_{e\in E}\Big(\sum_{t\in \text{ep}(e)} w_k f_k(s_t)\,\Delta t\Big)\Big/\;T_{max},\quad T_{max}=\texttt{max\_episode\_length\_s}=20\ \text{s}
$$

  (`:118-119`; $E$ = 그 스텝에 리셋된 env들). 분모는 **실제 에피소드 길이가 아니라 항상 20 s**(`episode_length_s=20.0`, `env.yaml:906`) → 일찍 종료된 에피소드는 값이 작게 나온다. 합은 $w f\Delta t$ 의 시간합이므로 "초당 평균 보상(20 s 기준)" 단위.
- 키는 `extras["log"]["Episode_Reward/<term>"]` (`manager_based_rl_env.py:367-376`).
- rsl_rl 집계(`RSL/runners/on_policy_runner.py:113-117, 185-206`): 매 env step마다 `extras["log"]` 딕셔너리를 `ep_infos`에 append → iteration(24 step)이 끝나면 `value = torch.mean(infotensor)`(`:199`)를 TensorBoard에 key 그대로 기록(`:201-203`, `/` 포함 키는 접두사 없이).
- ⚠️ **미묘한 점(소스 근거)**: `env.extras`는 한 번만 `{}`로 만들어지고(`ISLm/envs/manager_based_env.py:130`) `extras["log"]`는 리셋이 일어난 스텝에서만 새로 채워진다(`manager_based_rl_env.py:367`). 리셋이 없는 스텝에서도 `"log" in extras`는 참이므로(`on_policy_runner.py:116`) **직전 리셋 때의 딕셔너리가 그대로 다시 append된다**. 결과적으로 로그 값은 "iteration 내 24개 항목의 단순 평균(같은 값이 반복될 수 있음, env 수로 가중하지 않음)". 정확한 통계적 의미는 "최근 리셋 배치들의 평균"에 가깝다.

### A.4 `Mean reward` (rsl_rl runner)

$$
\texttt{Mean reward}=\frac{1}{|B|}\sum_{n\in B}\Big(\sum_{t\in\text{ep}_n} r_t\Big),\quad B=\text{최근 완료된 에피소드 최대 100개}
$$

- `cur_reward_sum += rewards`(스텝 보상, 위 $r_t$ 그대로) (`on_policy_runner.py:124`), `dones>0`(종료+time-out 모두)가 되는 env의 누적값을 `rewbuffer`(`deque(maxlen=100)`, `:77`)에 넣고 0으로 리셋(`:129-133`). 로그: `statistics.mean(rewbuffer)` → `Train/mean_reward`(`:232`), 콘솔 `Mean reward:`(`:259`).
- 할인 없음, 에피소드 길이가 가변이며 종료 에피소드에는 −4.0(termination_penalty×dt)이 포함된다. `Mean episode length`(`:233, 261`)는 env step 수(×0.02 s = 초).
- 참고: `Train/mean_reward/time`(`:235`)은 x축이 누적 시간인 동일 값.

### A.5 k1_mission에서 추가/변경된 보상

| 태스크 | 보상 변경 | 근거 |
|---|---|---|
| Rough / Stairs / Hurdle | **없음** (26개 term·가중치가 flat과 동일) | `MIS/rough_env_cfg.py:9-13`, `stairs_env_cfg.py:9-18`, `hurdle_env_cfg.py:9-13`; `LOG/k1_mission_{rough,stairs,hurdle}/…/params/env.yaml` rewards 키 확인 |
| Ball | **2개 추가** (총 28개) | `MIS/ball_env_cfg.py:63-64`, `LOG/k1_mission_ball/2026-11-18_09-26-44/params/env.yaml` |

Ball 추가 보상 (`MIS/mdp.py`):

$$
r_{approach}=0.5\cdot\exp\!\big(-\lVert \mathbf p^w_{ball,xy}-\mathbf p^w_{robot,xy}\rVert/0.5\big)\Delta t\quad(\texttt{mdp.py:32-42,\ std=0.5,\ weight\ 0.5})
$$
$$
r_{fwd}=1.0\cdot\operatorname{clip}\!\big(v^w_{ball,x},\,0,\,1.0\big)\Delta t\quad(\texttt{mdp.py:45-52,\ max\_vel=1.0,\ weight\ 1.0})
$$

- 둘 다 **월드 프레임**. $r_{approach}$ 는 거리에 대한 $\exp(-d/\text{std})$ (**제곱 아님**, 지수 커널과 다름). $r_{fwd}$ 는 공의 월드 +x 속도만 사용(골 방향 하드코딩, 소스 주석 `TODO`). 로봇의 초기 yaw는 ±π 랜덤이므로(§D.2) 월드 +x가 로봇 정면이 아니다.
- Ball 태스크 관측에 `ball_pos`가 **추가**된다(§C.1).

---

## B. 알고리즘 (PPO, rsl_rl)

### B.1 버전·경로
- `rsl-rl-lib==3.0.1` (`RSL/../rsl_rl_lib-3.0.1.dist-info/METADATA`, 요구 버전 `ISL/isaaclab_rl/setup.py:49` `rsl-rl-lib==3.0.1`). 설치 위치: 컨테이너 `cyclo_lab`의 `/isaac-sim/kit/python/lib/python3.11/site-packages/rsl_rl/`. 호스트 `python3`에는 `torch`/`rsl_rl` 없음.
- 러너: `OnPolicyRunner`, 알고리즘 `PPO`, 모델 `ActorCritic` (`LOG/*/params/agent.yaml`: `class_name`). 학습 스크립트 `cyclo_lab/scripts/reinforcement_learning/rsl_rl/train.py` (`:209-233`; `runner.learn(..., init_at_random_ep_len=True)` `:233` → 시작 시 `episode_length_buf`를 `randint(0, max_episode_length)`로 초기화, `RSL/runners/on_policy_runner.py:66-69`).

### B.2 PPO 손실 (`RSL/algorithms/ppo.py:296-315`)

$$
\rho_t=\exp\!\big(\log\pi_\theta(a_t|s_t)-\log\pi_{old}(a_t|s_t)\big),\qquad \log\pi=\textstyle\sum_{j=1}^{23}\log\mathcal N(a_j;\mu_j,\sigma_j)
$$
$$
L^{\text{surr}}=\operatorname{mean}\Big[\max\big(-\hat A_t\rho_t,\;-\hat A_t\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\big)\Big],\quad \epsilon=0.2\quad(\texttt{:297-302})
$$
$$
L^{V}=\operatorname{mean}\Big[\max\big((V_\theta-R_t)^2,\;(V^{old}_t+\operatorname{clip}(V_\theta-V^{old}_t,-\epsilon,\epsilon)-R_t)^2\big)\Big]\quad(\texttt{use\_clipped\_value\_loss=True,\ :305-311})
$$
(클리핑 폭은 정책과 같은 `clip_param`=0.2를 사용, `:306-308`)
$$
L=L^{\text{surr}}+c_V\,L^{V}-c_H\,\operatorname{mean}\big[\mathcal H(\pi_\theta)\big],\quad c_V=1.0,\; c_H=0.008\quad(\texttt{:315})
$$
$$
\mathcal H=\sum_{j}\Big(\tfrac12+\tfrac12\ln(2\pi)+\ln\sigma_j\Big)\ (\texttt{Normal.entropy().sum(-1),\ actor\_critic.py:98-100})
$$

| 항목 | 값 | 근거 |
|---|---|---|
| 최적화 | Adam(lr), `nn.utils.clip_grad_norm_(…, 1.0)` | `ppo.py:98, 380-381` |
| clip_param | 0.2 | `rsl_rl_ppo_cfg.py:39`(→`agent.yaml`) |
| value_loss_coef | 1.0 | 〃 |
| entropy_coef | 0.008 | 〃 |
| max_grad_norm | 1.0 | 〃 |
| advantage 정규화 | 전체 배치 단위: $\hat A=(A-\bar A)/(\mathrm{std}(A)+10^{-8})$ (`normalize_advantage_per_mini_batch=False`) | `rollout_storage.py:148-149`, `ppo.py:175`, `agent.yaml` |
| 하이퍼파라미터 출처 | `VEL/config/k1_rev1/agents/rsl_rl_ppo_cfg.py:22-49` (mission 4종은 `MIS/agents/rsl_rl_ppo_cfg.py:10-31` 가 상속, `experiment_name`/`max_iterations`만 변경) | |

### B.3 GAE (`RSL/storage/rollout_storage.py:127-149`)

$$
\delta_t=r_t+(1-d_t)\,\gamma\,V(s_{t+1})-V(s_t),\qquad \hat A_t=\delta_t+(1-d_t)\,\gamma\lambda\,\hat A_{t+1},\qquad R_t=\hat A_t+V(s_t)
$$
- $\gamma=0.99,\ \lambda=0.95$ (`agent.yaml`, `rsl_rl_ppo_cfg.py:46-47`). 마지막 스텝은 `last_values = V(obs_{T})`로 부트스트랩(`:131-132`, `ppo.py:171-176`), 이후 `advantages = returns − values`(`:145`)를 정규화(`:148-149`).
- $d_t$ = `dones` = **terminated ∨ truncated** (`ISLr/rsl_rl/vecenv_wrapper.py:159`).
- **time-out 처리** (`ppo.py:160-164`): `extras["time_outs"]`가 있으면 $r_t \leftarrow r_t+\gamma\,V(s_t)\cdot\mathbb 1[\text{time-out}]$. 여기서 $V(s_t)$ 는 `act()`에서 **env.step 이전 관측으로 계산해 저장한 값**(`ppo.py:134`)이다(리셋 후 관측이나 종료 직전 관측의 가치가 아님). `time_outs`는 `is_finite_horizon=False`(기본, `ISLm/envs/manager_based_rl_env_cfg.py:22`; `env.yaml:905`)이므로 `extras["time_outs"]=truncated` 로 항상 전달됨(`vecenv_wrapper.py:162-163`).
- 실제 종료(`terminated`)는 $d_t=1$ 로 부트스트랩이 끊기고 추가 가치 보정 없음.

### B.4 Adaptive learning rate (`ppo.py:259-294`)

$$
\mathrm{KL}=\operatorname{mean}_{batch}\sum_{j}\Big[\ln\frac{\sigma_j}{\sigma^{old}_j}+\frac{(\sigma^{old}_j)^2+(\mu^{old}_j-\mu_j)^2}{2\sigma_j^2}-\tfrac12\Big]
$$
(코드는 $\ln(\sigma/\sigma^{old}+10^{-5})$, `:262-268`)

| 조건 | 갱신 | 줄 |
|---|---|---|
| $\mathrm{KL}>2\cdot d_{KL}$ (=0.02) | $\text{lr}\leftarrow\max(10^{-5},\ \text{lr}/1.5)$ | `:281-282` |
| $0<\mathrm{KL}<d_{KL}/2$ (=0.005) | $\text{lr}\leftarrow\min(10^{-2},\ \text{lr}\times1.5)$ | `:283-284` |
| 그 외 | 변경 없음 | |

- `desired_kl=0.01`, `schedule="adaptive"`, 초기 lr 1e-3 (`rsl_rl_ppo_cfg.py:42-45`). **미니배치마다**(매 gradient step 직전) 계산·적용됨(`:259-294`가 minibatch 루프 안, `:200-211`).

### B.5 미니배치·에폭 (`RSL/storage/rollout_storage.py:160-203`)

$$
\text{batch}=N_{env}\cdot T,\quad T=24;\qquad \text{mini\_batch\_size}=\lfloor \text{batch}/4\rfloor
$$
- 맞음: `mini_batch_size = batch_size // num_mini_batches` (`:163-164`), `num_mini_batches=4`, `num_learning_epochs=5` → iteration당 gradient step = 5×4 = **20** (`ppo.py:398`). 인덱스는 `randperm`을 `mini_batch_generator` 호출(= PPO update)당 1회 생성하고 5개 epoch에서 같은 분할을 재사용(`:165, 179-184`).
- 기본 `num_envs`=4096(`VEL/velocity_env_cfg.py:296`) → batch 98 304, minibatch 24 576. 기록된 런은 CLI로 덮어씀: rough/hurdle 2048 (batch 49 152, minibatch 12 288; `env.yaml`), stairs/ball 16, flat 64.
- 샘플 단위: (env, step) 독립 샘플; 순환 구조 없음(`is_recurrent=False`).

### B.6 정책 분포 (`RSL/modules/actor_critic.py:70-113`)
- **대각 가우시안** $\mathcal N(\mu_\theta(s),\operatorname{diag}(\sigma^2))$, $\mu_\theta$=actor MLP 출력(`:104, 113`).
- $\sigma$는 **상태 독립 학습 파라미터**: `noise_std_type="scalar"` → `self.std = nn.Parameter(init_noise_std·ones(num_actions))` (`:72-73`), 23차원 벡터를 배치로 expand(`:106-107`). `init_noise_std=1.0`(`agent.yaml`). `std`에는 클램프/소프트플러스가 없다(`:102-113`, 직접 사용).
- 체크포인트의 `std` 텐서 shape (23,)와 값 평균 ≈1.0 확인(`model_1.pt`, `model_49.pt`; 컨테이너 python으로 `state_dict` 열람).
- 추론/배포: `act_inference`는 평균만 사용(`:121-124`), ONNX도 actor 평균만 내보냄(§F.1).

### B.7 네트워크 구조·입력 차원
- 구조 (`actor_critic.py:51,61`, `RSL/networks/mlp.py:31-83`): actor `Linear(N_actor,256)-ELU-Linear(256,128)-ELU-Linear(128,128)-ELU-Linear(128,23)`, critic `Linear(N_critic,256)-ELU-Linear(256,128)-ELU-Linear(128,128)-ELU-Linear(128,1)` (`activation="elu"`, hidden `[256,128,128]`, `rsl_rl_ppo_cfg.py:28-35`). 별도 네트워크(가중치 공유 없음). 가중치 초기화: `MLP.init_weights`가 정의돼 있으나 `ActorCritic.__init__`이 호출하지 않으므로(`actor_critic.py:18-82`) PyTorch `nn.Linear` 기본 초기화.
- **입력 차원 (실측: 체크포인트 shape)**

| 태스크 | actor 입력 | critic 입력 | 확인 근거 |
|---|---:|---:|---|
| Flat K1 | 390 | 405 | `LOG/k1_rev1_velocity/2026-11-16_13-49-43/model_1.pt`: `actor.0.weight (256,390)`, `critic.0.weight (256,405)` |
| Rough/Stairs/Hurdle | 390 | 405 | `LOG/k1_mission_stairs/2026-11-18_09-19-57/model_49.pt` 동일 shape (rough/hurdle ONNX 입력 `[1,390]`) |
| **Ball** | **405** | 405 | `LOG/k1_mission_ball/2026-11-18_09-26-44/model_0.pt`: `actor.0.weight (256,405)`, `critic.0.weight (256,405)` |

  ⚠️ Ball은 actor 입력이 405(= 390 + `ball_pos` 3×history 5)이고, critic은 `ball_pos`가 **없는** 405(= 81×5)이다. 두 405는 구성이 서로 다르다(우연히 같은 숫자).
- 관측 그룹 → 네트워크 매핑: `agent.yaml`의 `obs_groups: {}` → `resolve_obs_groups`가 `policy`/`critic` 그룹을 이름으로 자동 지정(`RSL/utils/utils.py:202-254`, `OnPolicyRunner.__init__` `:41-44`). actor=`policy` 그룹, critic=`critic` 그룹(`actor_critic.py:131-141`).
- **Critic 전용(privileged) 항목**: `base_lin_vel`(3, 몸통 프레임 선속도, 노이즈 없음) 1개뿐(`FLAT:82-94`: critic = base_lin_vel, base_ang_vel, projected_gravity, velocity_commands, joint_pos, joint_vel, actions → 3+3+3+3+23+23+23 = 81, history 5 → 405). 나머지는 actor와 같은 term이지만 **노이즈가 없고 scale이 없다**(actor term도 scale 없음). `LOG/k1_mission_*/params/env.yaml`의 `observations.critic` 키로 4개 태스크 모두 동일함을 확인.

### B.8 관측 정규화
- **없음**: `actor_obs_normalization=False`, `critic_obs_normalization=False` (`rsl_rl_ppo_cfg.py:30-31`, `agent.yaml`). `EmpiricalNormalization` 대신 `Identity` 사용(`actor_critic.py:53-57, 63-67`). `empirical_normalization: null`(`agent.yaml`). → ONNX에 normalizer가 없고 스케일은 전부 env 관측 cfg의 `scale`에 있음(현재 모두 1).

---

## C. MDP 정의

### C.1 관측 6개 term (actor `policy` 그룹, `FLAT:68-79`)

처리 순서(각 term, `ISLm/managers/observation_manager.py:388-402`): $o=f(s)\rightarrow$ noise(`add`) $\rightarrow$ clip(없음) $\rightarrow\times$scale(없음, =1) $\rightarrow$ history buffer(5) $\rightarrow$ term별로 펼쳐 `cat`(`:404-428`). 노이즈는 `enable_corruption=True`(`FLAT:78`) 일 때만(학습), PLAY는 끔(`FLAT:326`).
노이즈: `UniformNoiseCfg`, $o\leftarrow o+\mathcal U(n_{min},n_{max})$ 요소별 독립 (`ISLm/utils/noise/noise_model.py:45-`; `env.yaml`의 `operation: add`).

| # | term | 수식 (소스 함수) | 좌표계 | 차원 | 노이즈 $\mathcal U(-a,a)$ | 근거 |
|--:|---|---|---|--:|---|---|
| 1 | base_ang_vel | $\boldsymbol\omega^{b}_{root}$ (`root_ang_vel_b`) | 루트(pelvis) 몸통 프레임 | 3 | $a=0.2$ | `ISLm/envs/mdp/observations.py:63-67` / `FLAT:69` |
| 2 | projected_gravity | $\mathbf g^b=R(q_{root})^{-1}(0,0,-1)^\top$ | 몸통 프레임 | 3 | $a=0.05$ | `observations.py:73-77`, `articulation_data.py:760-762` / `FLAT:70` |
| 3 | velocity_commands | $(v^{cmd}_x,v^{cmd}_y,\omega^{cmd}_z)$ = `command_manager.get_command("base_velocity")` | base(yaw) 프레임 명령 | 3 | 없음 | `observations.py:672-674` / `FLAT:71` |
| 4 | joint_pos | $q_j-q^{def}_j$ (23) | 관절 공간(Isaac 순서) | 23 | $a=0.01$ | `observations.py:209-216` / `FLAT:72` |
| 5 | joint_vel | $\dot q_j-\dot q^{def}_j$, $\dot q^{def}=0$ | 〃 | 23 | $a=1.5$ | `observations.py:254-261` / `FLAT:73` |
| 6 | actions | $a_{t-1}$ = `action_manager.action` (raw, 스케일 전) | – | 23 | 없음 | `observations.py:654-661` / `FLAT:74` |
| (Ball만) 7 | ball_pos | $R(q_{root})^{-1}(\mathbf p^w_{ball}-\mathbf p^w_{robot})$ | 몸통 프레임(roll/pitch 포함, yaw만이 아님) | 3 | 없음 | `MIS/mdp.py:16-29` / `MIS/ball_env_cfg.py:59` |

- history 5는 그룹 레벨(`FLAT:77` → `observation_manager.py:541-543`)이라 Ball의 `ball_pos`에도 적용 → 3×5=15. 레이아웃은 term-major, 각 term 내부는 oldest→newest(`observation_manager.py:404-428`, `circular_buffer.py:79-86`). Flat/Rough/Stairs/Hurdle 총 $(3+3+3+23+23+23)\times5=390$, Ball은 `ball_pos` 15개가 **맨 끝**에 붙어 405.
- `sim2real.yaml`의 `observations` 순서도 이 순서 그대로(`export_sim2real_cfg.py:299-303`, Ball `LOG/k1_mission_ball/…/params/sim2real.yaml` 말미에 `ball_pos` 확인).

### C.2 행동 → 관절 목표 → 토크

1) 행동 처리 (`ISLm/envs/mdp/actions/joint_actions.py:166-175`, `FLAT:61-62`):
$$
q^{des}_j=q^{def}_j+0.25\,a_j,\qquad (\texttt{clip=None})
$$
  `JointPositionAction(joint_names=[".*"], scale=0.25, use_default_offset=True)`; 23관절 전체, 순서는 Isaac 아티큘레이션 순서(`preserve_order=False`, `env.yaml`). 적용은 `set_joint_position_target(q_des)` (`joint_actions.py:194-196`). 속도 목표는 설정하지 않아 초기 0 유지(`articulation.py:1609, 1849, 1863`).

2) 액추에이터: 모두 `ImplicitActuatorCfg` (`K1_rev1.py:88-193`). 연산(`ISLm/actuators/actuator_pd.py:115-140`):
$$
\tau^{raw}_j=K_{p,j}\,(q^{des}_j-q_j)+K_{d,j}\,(\dot q^{des}_j-\dot q_j)+\tau^{ff}_j,\quad \dot q^{des}=0,\ \tau^{ff}=0,\qquad \tau_j=\operatorname{clip}(\tau^{raw}_j,-\tau^{max}_j,\tau^{max}_j)
$$
  - 이 식은 보상용 `applied_torque` 기록에 쓰이며(`:134-139`), 실제 구동 PD는 PhysX 관절 드라이브(stiffness/damping/max force를 시뮬레이터에 설정)가 수행한다. `compute()`는 제어 입력을 그대로 반환한다(`:120, 140`). PhysX 내부 적분 방식은 Isaac Sim 바이너리라 **미확인**.
  - 게인/한계 (`K1_rev1.py`):

| 관절 | $K_p$ | $K_d$ | armature | $\tau^{max}$ [N·m] | $\dot q^{max}$ [rad/s] | 줄 |
|---|--:|--:|--:|--:|--:|---|
| hip_yaw/roll/pitch | 120 | 3 | 0.01 | 96.864 | 11.52 | `:88-125` |
| knee | 200 | 5 | 0.01 | 96.864 | 11.52 | 〃 |
| ankle_pitch | 20 | 2 | 0.01 | 96.864 | 11.52 | `:126-133` |
| ankle_roll | 20 | 2 | 0.01 | 47.277 | 20.94 | `:134-141` |
| waist_yaw | 120 | 3 | 0.01 | 96.864 | 11.52 | `:142-149` |
| shoulder p/r/y, elbow, wrist_roll | 40 | 2 | 0.01 | 47.277 | 20.94 | `:150-193` |

  ($\tau^{max}$·$\dot q^{max}$ 상수: `:34-39`; 속도 한계는 `velocity_limit_sim`)

3) 한 정책 스텝 = 물리 4스텝: 행동 1회 처리(`manager_based_rl_env.py:174`) 후 `decimation=4`번 `apply_action → sim.step`(`:183-198`), 같은 $q^{des}$ 유지.

### C.3 종료 조건 (`FLAT:258-266`, `VEL/velocity_env_cfg.py:269-276`)

| term | 판정식 | 비고 | 근거 |
|---|---|---|---|
| time_out | $\text{episode\_length\_buf}\ge \lceil T_{max}/\Delta t\rceil=1000$ | `time_out=True` → **truncation** | `ISLm/envs/mdp/terminations.py:30-32`, `manager_based_rl_env.py:97-104` |
| base_contact (`illegal_contact`) | $\exists b\in\{\text{pelvis},\text{torso\_link}\}:\ \max_{h\in\{1,2,3\}}\lVert\mathbf F^w_{b,h}\rVert>1.0\,N$ | **history 사용(3개 물리 스텝 중 최대)**, 센서 `contact_forces` | `terminations.py:153-161`, `FLAT:259-266`, `VEL/velocity_env_cfg.py:76,322` |

- 합성: `done = truncated ∨ terminated`; time-out 항은 `_truncated_buf`, 나머지는 `_terminated_buf`로 분리되고(`ISLm/managers/termination_manager.py:164-177`) 래퍼는 `dones=(terminated|truncated)`, `extras["time_outs"]=truncated`로 전달(`vecenv_wrapper.py:157-165`) → PPO에서 time-out만 부트스트랩(§B.3). `is_alive`/`termination_penalty`는 `terminated`만 사용(time-out은 감점 없음).
- 이 외 종료(자세·높이 기반)는 **없음**.

### C.4 명령 샘플링 (`UniformVelocityCommand`)

- 클래스 `UniformVelocityCommandCfg` (`ISLm/envs/mdp/commands/velocity_command.py`).
- 재샘플 시점: 리셋 시(`command_manager.py:120-147`) 및 `time_left ≤ 0`일 때(`:151-166`); 다음 간격 $T\sim\mathcal U(10,10)=10$ s (`resampling_time_range=(10,10)`, `FLAT:45`, `:172-187`). 갱신은 매 env step(`manager_based_rl_env.py:232`).
- 샘플(`velocity_command.py:123-138`): $v_x\sim\mathcal U(\text{lin\_vel\_x})$, $v_y\sim\mathcal U(\text{lin\_vel\_y})$, $\omega_z\sim\mathcal U(\text{ang\_vel\_z})$, heading 목표 $\psi^*\sim\mathcal U(-\pi,\pi)$; 각 env가 heading env일 확률 `rel_heading_envs`=1.0(항상), standing env일 확률 `rel_standing_envs`=**0.2** (`FLAT:46-47`; `is_standing = U(0,1) ≤ 0.2`).
- 후처리(`:140-160`): heading env는
$$
\omega^{cmd}_z=\operatorname{clip}\!\Big(k_\psi\cdot \operatorname{wrap}_{\pm\pi}(\psi^*-\psi_{robot}),\ \omega_{min},\ \omega_{max}\Big),\quad k_\psi=\texttt{heading\_control\_stiffness}=0.5
$$
  (`ψ_robot` = `heading_w`), standing env는 명령 3개를 모두 0으로 덮어씀(`:157-160`). → 샘플된 $\omega_z$는 heading env에서 항상 위 식으로 대체된다(heading_command=True, rel_heading_envs=1.0).
- 명령 범위 (실제 값은 §D.3 표).

### C.5 에피소드 길이·할인율
- 에피소드 20 s = 1000 env step (`env.yaml:906`; $20/0.02$). 정책 주기 50 Hz.
- $\gamma=0.99$, $\lambda=0.95$ (`agent.yaml`), 보상에 $\Delta t=0.02$ 가 곱해져 있음(§A.2).

---

## D. 시뮬레이션·도메인 랜덤화

### D.1 시뮬레이션 설정 (`LOG/k1_mission_rough/2026-11-18_09-24-13/params/env.yaml:18-62`)

| 항목 | 값 | 근거 |
|---|---|---|
| sim.dt | 0.005 s | `VEL/velocity_env_cfg.py:313` / `env.yaml:21` |
| decimation | 4 (정책 dt 0.02 s) | `:310` / `env.yaml:80` |
| render_interval | 4 | `:314` / `env.yaml:22` |
| gravity | (0, 0, −9.81) | `env.yaml:23-26` |
| PhysX solver | `solver_type: 1` = TGS | `env.yaml:30`, `ISLm/sim/simulation_cfg.py:37-43` |
| 전역 반복 횟수 | position min 1 / max 255, velocity min 0 / max 255 | `env.yaml:31-34` |
| 로봇 아티큘레이션 반복 | position 8, velocity 4, 자기충돌 on | `K1_rev1.py:67-69` |
| 기타 | CCD off, stabilization off, `bounce_threshold_velocity` 0.5, `friction_offset_threshold` 0.04, `friction_correlation_distance` 0.025, `gpu_max_rigid_patch_count` 327 680 (=10·2¹⁵) | `env.yaml:35-42`, `VEL/velocity_env_cfg.py:316` |
| 재질 결합 | 지형 정/동 마찰 1.0/1.0, 반발 0, `multiply` 결합 | `VEL/velocity_env_cfg.py:46-57`, `env.yaml:53-59` |
| 로봇 rigid | `max_depenetration_velocity=1.0`, damping 0, max vel 1000 | `K1_rev1.py:57-65` |
| 시드 | 42 | `env.yaml:79`, `agent.yaml` |

### D.2 이벤트 전체 (`VEL/velocity_env_cfg.py:152-229` + `FLAT:294-312` 오버라이드; mission 태스크 4종 모두 상속, 로그 `events` 키 확인)

| 이벤트 | 모드 | 대상 | 정확한 분포·범위 | 구현 |
|---|---|---|---|---|
| physics_material | startup | 로봇 전 body | 정지마찰 $\mathcal U(0.8,0.8)$, 동마찰 $\mathcal U(0.6,0.6)$, 반발 $\mathcal U(0,0)$ — 구간 폭이 0이라 **상수**(num_buckets 64) (`:156-166`, `FLAT:306-307`) | `events.py:150-278` (버킷에서 샘플 후 shape별 무작위 할당) |
| add_base_mass | startup | `torso_link` | 질량 $m\leftarrow m+\mathcal U(-5,5)$ kg, 관성은 질량비로 스케일(`recompute_inertia=True`) (`:168-176`, body 변경 `FLAT:295`) | `events.py:281-383` (`:360-383`) |
| base_com | startup | `torso_link` | COM $\leftarrow$ COM $+(\mathcal U(\pm0.05),\mathcal U(\pm0.05),\mathcal U(\pm0.01))$ m (`:178-185`, `FLAT:296`) | `events.py:386-424` |
| base_external_force_torque | reset | `torso_link` | force·torque 범위 $(0,0)$ → 실질 0 (`:188-196`, `FLAT:297,309-312`) | `events.py:993-` |
| reset_base | reset | 로봇 루트 | 위치 $=$ default root $(0,0,0.8)$ $+$ env_origin $+(\mathcal U(\pm0.5),\mathcal U(\pm0.5),0)$; 자세 $=q_{def}\otimes q_{yaw}$, $\psi\sim\mathcal U(-3.14,3.14)$; 속도 $v_{x,y,z},\omega_{r,p,y}\sim\mathcal U(\pm0.5)$ (`:198-212`) | `events.py:1052-` |
| reset_robot_joints | reset | 23 관절 | $q\leftarrow q^{def}\cdot\mathcal U(0.5,1.5)$ 를 soft limit로 클램프, $\dot q\leftarrow0$ (`:214-221`). ⚠️ **곱셈**이므로 기본값이 0인 관절(hip roll/yaw, waist, ankle roll 등)은 항상 0에서 시작 | `events.py:1216-` |
| push_robot | interval | 로봇 루트 | 10~15 s 간격(`interval_range_s=(10,15)`), 월드 루트 속도에 $\mathcal U(\pm0.5)$ m/s를 x,y에 가산 (`:224-229`, `FLAT:308`) | `events.py:1024-1049` (간격의 env별 타이밍 규칙은 `event_manager` 미열람 → **미확인**) |
| reset_ball (Ball만) | reset | `ball` | 위치 $=$ default $(0.8,0,0.11)$ + env_origin $+(\mathcal U(-0.2,0.4),\mathcal U(\pm0.4),0)$ m, 속도 `{}`→default(0) (`MIS/ball_env_cfg.py:48-56`) | `events.py:1052-` |

- 리셋 시 순서(`manager_based_rl_env.py:349-394`): curriculum → scene.reset → reset 이벤트 → obs/action/reward/curriculum/command/event/termination 매니저 reset. (명령 리셋 `:381`이 reward 리셋 `:375`보다 뒤.)
- PLAY 변형(`FLAT:317-332`)은 노이즈·마찰/질량/COM/푸시 이벤트 제거 — 학습에는 영향 없음.
- 공 재질(Ball): 정지 0.8 / 동 0.6 / 반발 **0.5**, 반지름 0.11, 질량 0.43 (`MIS/ball_env_cfg.py:20-36`). `TODO` 주석: "미션 공 크기/질량" 값은 추정치.

### D.3 k1_mission 각 태스크의 실제 적용 값 (상속 결과; `LOG/k1_mission_*/…/params/env.yaml`로 교차 확인)

상속: `K1MissionBaseEnvCfg(K1Rev1FlatEnvCfg)` (`MIS/base_env_cfg.py:23-47`) → 평지 설정 그대로 + 명령 범위 변경 + `use_terrain_generator`.

| 항목 | Flat (`FLAT`) | Rough | Stairs | Ball | Hurdle |
|---|---|---|---|---|---|
| 확인한 런 | `k1_rev1_velocity/2026-11-16_13-49-43` | `k1_mission_rough/2026-11-18_09-24-13` | `k1_mission_stairs/2026-11-18_09-19-57` | `k1_mission_ball/2026-11-18_09-26-44` | `k1_mission_hurdle/2026-11-18_09-27-58` |
| 해당 런 num_envs / max_iter | 64 / 2 | 2048 / 3000 | 16 / 50(CLI) | 16 / 10(CLI) | 2048 / 4000 |
| PPO cfg 기본 max_iterations | 10000 | 3000 | 4000 | 3000 | 4000 |
| terrain_type | plane | generator | generator | plane | generator |
| max_init_terrain_level | – | 2 | 1 | (plane, 미사용) | 1 |
| 커리큘럼 `terrain_levels` | None | `terrain_levels_vel` | 〃 | None | 〃 |
| lin_vel_x | (−0.5, 1.0) | (0.0, 0.8) | (0.0, **0.5**) | (0.0, **0.6**) | (0.0, 0.8) |
| lin_vel_y | (−0.3, 0.3) | (−0.2, 0.2) | (−**0.1**, **0.1**) | (−0.2, 0.2) | (−0.2, 0.2) |
| ang_vel_z | (−1.0, 1.0) | (−0.5, 0.5) | (−0.5, 0.5) | (−0.5, 0.5) | (−0.5, 0.5) |
| rel_standing_envs | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| 보상 term 수 | 26 | 26 | 26 | **28** (+approach_ball, ball_forward) | 26 |
| 정책 관측 차원 | 390 | 390 | 390 | **405** (+ball_pos) | 390 |
| 추가 이벤트 | – | – | – | `reset_ball` | – |
| 근거 | `FLAT:42-57` | `MIS/base_env_cfg.py:31-34`, `rough_env_cfg.py:13` | `stairs_env_cfg.py:13,16-18` | `ball_env_cfg.py:45,48-67` | `hurdle_env_cfg.py:13` |

- 평지 대비 mission의 **명령 범위는 후진(−x)이 사라지고 최대 속도·횡속도·yaw 속도가 줄었다**(`base_env_cfg.py:31-34`). MuJoCo 쪽에서 조종 입력을 정규화할 때 쓰는 범위는 `sim2real.yaml`의 `commands.base_velocity.ranges`(`policy_runtime.cpp:364-366,198-220`) → 각 태스크가 자기 범위를 내보낸다(`LOG/k1_mission_{rough,stairs,hurdle}/…/params/sim2real.yaml:145-147`, flat 대비 diff로 확인).
- 그 외 모든 설정(관측 scale·노이즈, 액션 스케일 0.25, PD 게인, 이벤트, 종료)은 flat과 동일(`sim2real.yaml` 전체를 flat 런과 diff → 명령 범위 3줄만 다름).
- `export_sim2real_cfg`는 4개 태스크 모두 상속 속성으로 True(`FLAT:276`) → 각 런에 `params/sim2real.yaml` 생성됨.

---

## E. 커리큘럼

### E.1 `terrain_levels_vel` (`ISLt/manager_based/locomotion/velocity/mdp/curriculums.py:26-51`)

호출 시점: 리셋되는 env마다 `_reset_idx` 맨 처음(`manager_based_rl_env.py:356`, 즉 새 명령·새 위치 샘플 **이전**).

$$
d=\big\lVert \mathbf p^w_{root,xy}-\mathbf o^w_{env,xy}\big\rVert,\qquad \text{move\_up}=\big[\,d>\tfrac12 L_{tile}\,\big],\ L_{tile}=\texttt{terrain\_generator.size[0]}=8\Rightarrow d>4\,\text{m}
$$
$$
\text{move\_down}=\big[\,d<\lVert\mathbf v^{cmd}_{xy}\rVert\cdot T_{max}\cdot0.5\,\big]\ \land\ \lnot\text{move\_up},\quad T_{max}=20\ \text{s}\Rightarrow d<10\,\lVert\mathbf v^{cmd}_{xy}\rVert\ \text{m}
$$
$$
\text{level}\leftarrow \text{level}+\text{move\_up}-\text{move\_down}\quad(\text{terrain\_importer.py:308-323})
$$
- 최상 레벨(`level ≥ num_rows=10`)을 넘으면 `randint(0, 10)` 의 **무작위 레벨**로 보냄, 하한은 0(`:317-321`). `env_origins`를 `terrain_origins[level, type]`으로 갱신(`:323`).
- 사용되는 명령은 리셋 직전에 활성이던 명령 `command[env_ids,:2]`(`curriculums.py` 본문: `get_command("base_velocity")`). standing env($\mathbf v^{cmd}=0$)에서는 move_down이 거짓.
- 초기 레벨: $\text{level}_0\sim\text{randint}(0,\ \min(\text{max\_init},\,\text{rows}-1)+1)$, 지형 열(type)은 env 인덱스를 열 수로 등분해 균등 배정 (`terrain_importer.py:329-348`, 특히 `:341-344`).
- 반환값(로그)은 `mean(terrain_levels)`.
- ⚠️ 승급 문턱(4 m)은 타일 한 변의 절반이며 move_down 문턱은 명령 크기에 비례(최대 명령 0.8 m/s일 때 8 m). 계단·허들 타일에서 로봇이 평균 4 m를 벗어나지 못하면 레벨이 오르지 않는다. (유도: 명령 평균 크기 ≈ 0.4 m/s → move_down 문턱 ≈ 4 m.)

### E.2 지형 생성

공통 `TerrainGeneratorCfg` (`MIS/terrains.py:14-24`, 런 설정 `env.yaml`): `size=(8,8)` m, `border_width=20`, `num_rows=10`(난이도 단계), `num_cols=10`, `horizontal_scale=0.1`, `vertical_scale=0.005`, `slope_threshold=0.75`, `curriculum=True`, `difficulty_range=(0,1)`, `use_cache=False`.

- 난이도(커리큘럼 모드): 행 $r$, 변동 $\eta\sim\mathcal U(0,1)$ 에 대해
$$
d_{r}=\text{lower}+(\text{upper}-\text{lower})\cdot\frac{r+\eta}{N_{rows}},\quad N_{rows}=10\quad(\texttt{terrain\_generator.py:255-257})
$$
  즉 행 $r$의 난이도는 $[r/10,(r+1)/10)$ 구간의 무작위 값.
- 열 → sub-terrain 배정: `index/num_cols + 0.001 < cumsum(proportion)` 을 만족하는 최소 인덱스 (`terrain_generator.py:233-242`) → 열 수는 비율×10(유도).

| 태스크 | sub-terrain (proportion) → 10열 배정(유도) | 근거 |
|---|---|---|
| Rough | flat 0.1 → 1열; random_rough 0.5 → 5열; slope_up 0.2 → 2열; slope_down 0.2 → 2열 | `MIS/terrains.py:27-41`, `env.yaml` |
| Stairs | stairs_up 0.5 → 5열; stairs_down 0.5 → 5열 | `terrains.py:44-64` |
| Hurdle | flat 0.1 → 1열; hurdles 0.9 → 9열 | `terrains.py:67-78` |
| Ball | 지형 생성기 미사용(`plane`) | `ball_env_cfg.py` 에 `use_terrain_generator` 호출 없음 |

난이도 → 지형 파라미터 매핑 (소스 공식 + 설정값 대입):

| sub-terrain | 공식 | 설정값 | 행별 결과(유도) | 근거 |
|---|---|---|---|---|
| `HfRandomUniformTerrainCfg` (random_rough) | **난이도 무시**(독스트링 "difficulty ignored"). 격자 높이를 `arange(h_min, h_max+step, step)`에서 무작위 추출 후 스플라인 보간·반올림 | noise_range (0, 0.05) m, noise_step 0.01 m | 모든 행 동일: 셀(10 cm)마다 0~5 cm, 1 cm 간격 | `ISLm/terrains/height_field/hf_terrains.py:24-79` (난이도 무시 `:29`) |
| `HfPyramidSlopedTerrainCfg` (slope_up) | $s=s_{lo}+d\,(s_{hi}-s_{lo})$; 높이 $=s\cdot L/2/\Delta z$(픽셀), 피라미드를 중앙 평탄면(`platform_width`)에서 클립 | slope_range (0, 0.2), platform 2.0 m, border 0.25 | $s=0.2\,d$ → 행 $r$: $0.02r\!\sim\!0.02(r+1)$ (경사 비 = 기울기, 각도 아님) | `hf_terrains.py:108-148` (`:110-112, 120, 140-145`) |
| `HfInvertedPyramidSlopedTerrainCfg` (slope_down) | $s=-s_{lo}-d\,(s_{hi}-s_{lo})$ (부호 반전, 오목) | 동일 | $-0.2\,d$ | `hf_terrains.py:110` |
| `MeshPyramidStairsTerrainCfg` (stairs_up) | 계단 높이 $h=h_{lo}+d\,(h_{hi}-h_{lo})$; $n=\lfloor (L-2b-W_p)/(2w)\rfloor+1$; 중앙(원점) 높이 $(n+1)h$ | step_height (0.02, 0.12), step_width 0.30, platform 3.0, border 1.0, holes False | $h=0.02+0.10\,d$ → 행 $r$: $0.02+0.01r\sim0.03+0.01r$ m. $n=\lfloor(8-2-3)/0.6\rfloor+1=6$ (파이썬으로 같은 식 평가: `3.0//0.6=5.0`), 중앙 평탄면 폭 $6-2\cdot6\cdot0.3=2.4$ m, 원점 z=$7h$ | `ISLm/terrains/trimesh/mesh_terrains.py:50-147` (`:75, 78-81, 136-145`) |
| `MeshInvertedPyramidStairsTerrainCfg` (stairs_down) | 같은 $h$, $n$; 원점 z $=-(n+1)h$ | 동일 | 동일 $h$ | `mesh_terrains.py:150-247` (`:175, 245`) |
| `MeshRailsTerrainCfg` (hurdles) | **높이 $h=h_{hi}-d\,(h_{hi}-h_{lo})$ — 난이도가 클수록 낮아짐** | rail_height (0.02, 0.15), 두께 (0.05, 0.10) → rail1 두께 0.05, rail2 두께 0.10(난이도와 무관), platform 2.0 | $h=0.15-0.13\,d$ → 행 $r$: $0.15-0.013(r+1)\sim0.15-0.013r$ m (행0 ≈ 0.137~0.15 m, 행9 ≈ 0.02~0.033 m) | `mesh_terrains.py:379-430` (`:400`) |

- ⚠️ **허들 커리큘럼 방향**: `rails_terrain`의 높이는 난이도에 대해 **감소**(`mesh_terrains.py:400`). 따라서 레벨 0~1에서 시작한 로봇이 승급하면 **허들이 더 낮은 타일**로 이동한다(레벨이 높을수록 쉬움). `terrain_levels_vel`은 난이도의 의미를 모르고 "멀리 걸으면 level+1"만 수행(§E.1). 의도(점점 높아지는 허들)와 반대일 수 있음 — **의도 여부는 미확인**(`MIS/terrains.py`에는 "TODO: 미션 허들 높이" 주석만 있음).
- 허들(rails) 기하(`mesh_terrains.py:408-428`): 타일 중앙에 정사각 링 2개. 링1 안쪽 변 `platform_width`=2.0 m, 바깥 $2+2\cdot0.05=2.1$ m; 링2 안쪽 변 $2+(8-2)\cdot0.6=5.6$ m(상수 `rail_2_ratio=0.6`), 바깥 $5.6+2\cdot0.10=5.8$ m(유도). 지면은 두께 1 m 박스, 원점은 타일 중앙 z=0. 원점의 로봇이 어느 방향으로 걷든 링 2개를 넘어야 함(링 높이는 위 $h$).
- 계단은 중앙이 정점(stairs_up)이거나 최저점(stairs_down)인 **피라미드(전방위)** 이다. stairs_up에서는 원점이 정점이라 바깥으로 걸으면 내려가는 계단이다(`mesh_terrains.py:145`: 원점 z=$(n+1)h$ 가 정점 높이; stairs_down은 `:245` 원점이 가장 낮음). MuJoCo 코스의 계단(10 cm rise, 30 cm tread, 일방향 오름·내림)과 형상이 다르다(`ai_sapiens/mission_map/gen_mission.py:169-182`).
- MuJoCo 코스 치수(계단 rise 0.10 m, 허들 0.13 m)에 대응하는 학습 난이도(유도): 계단 $0.02+0.10d=0.10\Rightarrow d=0.8$(행 8), 허들 $0.15-0.13d=0.13\Rightarrow d\approx0.15$(행 1~2). 스텝 폭은 학습(0.30 m) = 코스(0.30 m) 동일.

---

## F. 배포(sim-to-sim) 경로

### F.1 산출물 생성 위치와 코드

| 산출물 | 생성 시점 / 코드 | 위치 |
|---|---|---|
| `params/env.yaml`, `params/agent.yaml` | 학습 시작 시 `train.py:227-228` | `<log_dir>/params/` |
| `params/sim2real.yaml` | 학습 시작 시 `train.py:230` → `cyclo_lab/source/cyclo_lab/cyclo_lab/utils/export_sim2real_cfg.py:325-331` (`env.cfg.export_sim2real_cfg=True`일 때만, `:99, 327-328`) | `<log_dir>/params/sim2real.yaml` (`:318`) |
| `model_<it>.pt` | `OnPolicyRunner.learn`: `save_interval=100`마다 + 마지막 (`on_policy_runner.py:159-160, 174-175`); 내용 = actor-critic·optimizer state (`:289-301`) | `<log_dir>/` |
| `exported/policy.onnx`, `policy.pt` | **학습 중에는 생성되지 않음.** `play.py`가 체크포인트를 로드한 뒤 내보냄(`cyclo_lab/scripts/reinforcement_learning/rsl_rl/play.py:182-213`; rsl-rl 3.0.1이므로 `export_policy_as_onnx` 분기 `:208-210`) | `<체크포인트 디렉터리>/exported/` (`:183`) |

- `sim2real.yaml` 내용(`export_sim2real_cfg.py:306-314`): `policy_joints`(Isaac 순서 23), `step_dt = sim.dt×decimation`, `joint_properties`(default_position, stiffness, damping), `commands.base_velocity.ranges`, `actions.joint_pos`(scale, offset, clip), `observations`(term별 params/clip/scale/history_length; noise·func 제외 `:56`).
- ONNX(`ISLr/rsl_rl/exporter.py:119-210`): **actor MLP만**(평균), 입력 이름 `obs` shape `[1, N]`(`:204`), 출력 `actions`, opset 18(`:171`). 실제 검사 결과(컨테이너 python으로 `onnx.load`):
  - flat 스모크 / rough / hurdle 런: 입력 `obs [1,390]`, 출력 `actions [1,23]`, 노드 Gemm-Elu×3-Gemm, 가중치 `[256,390],[128,256],[128,128],[23,128]`.
  - **`ai_sapiens`의 `walk_default`**: 입력 `obs [1,390]`, 출력 `actions [1,23]`, 가중치 `[512,390],[256,512],[128,256],[23,128]` → **MLP [512,256,128]** (현재 학습 설정 `[256,128,128]`과 다름 → 다른 설정으로 학습된 모델이 확실). ANALYSIS.md의 "ONNX 입력 차원 미확인"이 이로써 해소됨.
- 정책 정규화(`normalizer`)는 없음(`actor_obs_normalization=False`)이라 ONNX는 관측을 그대로 입력받는다. `clip_onnx_actions`(`play.py:213`)의 동작은 본문 미열람 → `agent_cfg.clip_actions=None`일 때의 동작은 **미확인**.

### F.2 ai_sapiens에 새 정책을 올리는 절차 (코드 근거)

1. 학습(`train.py --task Cyclo-Mission-<X>-K1-Rev1-v0`) → `<log_dir>/params/sim2real.yaml` 생성(F.1).
2. `play.py`로 같은 체크포인트를 로드해 `<log_dir>/exported/policy.onnx` 생성(F.1).
3. 같은 런의 두 파일을 **한 쌍으로** 아래 구조에 복사:
   `ai_sapiens/ai_sapiens_sim2real/assets/k1/locomotion/velocity/<skill>/{exported/policy.onnx, params/sim2real.yaml}`
   - 경로 규칙: `policy_asset_roots`(`config/k1_config.yaml:30-31` → `../assets/k1`)에서 `asset` 디렉터리를 찾고(`S2R/src/config/root_config.cpp:381-400`) 그 아래 `exported/policy.onnx`(`:409`), `params/sim2real.yaml`(`:424`)를 읽음. 파일이 없으면 즉시 예외(`:412, 427`).
4. `ai_sapiens/ai_sapiens_sim2real/config/k1_config.yaml` 수정 항목 (기존 패턴 참조):
   - `state_behaviors.<name>: {kind: policy, asset: locomotion/velocity/<skill>}` — 기존 `velocity_policy`(`k1_config.yaml:194-196`) 형태. `kind`는 `policy` 또는 `mimic`만 허용(`root_config_validator.cpp:116-118, 246-248`).
   - `state_machine.states.<StateName>: {run: <name>, transitions: [...]}` — 기존 `Velocity`(`:107-116`)·`MimicSquat`(`:126-128`) 형태. 진입 조건은 `teleop_conditions`(`:55-63`, 입력 코드 1~4) 또는 `selectors`(`:65-77`의 `table: 코드→상태`)를 transition의 `select:`로 사용(`:114-116`). selector 대상은 **비추상 상태**여야 함(`root_config_validator.cpp:68, 139-150`, `require_selector_targets_are_non_abstract`). selector가 비-mimic policy 상태를 가리키는 경우의 런타임 동작은 **미확인**(검증기가 막지는 않음).
   - `authority.default_velocity_state`는 mimic이 아닌 policy 상태여야 함(`:47`, `root_config_validator.cpp:244-254`).
   - 키보드 조종은 `config/teleop/keyboard.yaml:11-12` 의 `selector_navigation.selector`가 탐색할 selector 이름을 지정(내용 외 동작은 미확인).
5. **설치/빌드**: 컨테이너 `ai_sapiens`의 설치 트리(`/root/ros2_ws/install/ai_sapiens_sim2real/share/ai_sapiens_sim2real/`)는 `colcon --symlink-install`로 만들어져 있고, `config/k1_config.yaml`과 `assets/**/policy.onnx` 등 **빌드 시점에 있던 파일**이 소스로 향한 심볼릭 링크다(`ls -la` 확인). 설정 경로는 설치 경로(`config_dir_ = absolute(path).parent_path()`, `root_config.cpp:147-148`) 기준 상대 경로이므로, **새 에셋 디렉터리를 추가한 뒤에는 `ai_sapiens_sim2real`을 재빌드해야 설치 트리에 나타날 것으로 추정**된다(`CMakeLists.txt:240-241` `install(DIRECTORY assets/ …)`). 이 재빌드 필요성은 코드+설치 트리 관찰로부터의 **추론이며 실행 검증은 하지 않았다**. `k1_config.yaml` 수정은 심볼릭 링크라 재빌드 없이 반영될 가능성이 높다(추론).
6. 로드 시 검증(`policy_runtime.cpp:417-463`): ONNX 입력 개수 1개, 출력 크기 = 행동 수(23), **관측 크기(yaml에서 계산) = ONNX 입력 크기**, 관절 이름이 로봇 관절에 모두 존재. 불일치 시 예외로 노드가 시작하지 않음.
7. ⚠️ **Ball 정책은 현재 로드 불가**: Ball의 `sim2real.yaml`에 `ball_pos` 항이 있으나 C++ 관측 레지스트리에는 없다(`S2R/src/observation/observations.cpp:246-259` 14개 이름, `ball_pos` 없음) → `ObservationManager::observation_function_for`가 예외(`observation_manager.cpp:142-155`). MuJoCo 쪽에 공 상대 위치를 몸통 프레임으로 계산해 넣는 새 관측 term과 공 포즈 소스가 필요하다.
8. 실행: `ai_sapiens/run_k1_tmux.sh --sim --keyboard` (`:35-44, 66-96`). 기본 `mujoco_gantry=true`로 로봇이 gantry에 weld된 채 시작하므로 평가 전 release 필요(`k1_mujoco.launch.py:34-37`, `mujoco_simulation.cpp:141, 356-371`; ANALYSIS.md §3.6).
9. 명령 범위: 각 정책이 내보낸 `commands.base_velocity.ranges`가 조종 입력의 스케일 범위가 된다(`policy_runtime.cpp:364-366, 198-220`, `install_velocity_command_ranges` `:127-130`). mission 정책은 후진 명령이 없다(x 최소 0.0).

### F.3 ANALYSIS.md의 미확인 중 이번에 확인한 것

| 항목 | 결과 | 근거 |
|---|---|---|
| MuJoCo 물리 timestep | **0.002 s** (`scene_mission.xml`, `scene_gantry.xml` 모두) | `ai_sapiens` 컨테이너에서 `mj_loadXML`로 `scene_*.xml`을 읽어 `m->opt.timestep` 출력(스크래치 프로그램, 같은 `libmujoco.so.3.12.0` 링크; `/opt/ros/jazzy/opt/mujoco_vendor/lib`) |
| MuJoCo 적분기/솔버 | `integrator=3`(implicitfast), `solver=2`(Newton), `iterations=100`, `cone=0`(pyramidal), `impratio=1` | 동일 출력 |
| 바닥 접촉 | floor friction (1, 0.005, 0.0001), condim 3, solref (0.02, 1) | 동일 출력 |
| 발 충돌 | 각 발 `ankle_roll_link`에 반지름 0.005 m 구(type 2) **9개**, friction 기본 (1, 0.005, 0.0001) | 동일 출력(양발 18개); `k1.xml:110-114` |
| armature | left_knee 0.0193654 (QC080 클래스), dof damping 0, frictionloss 0 | 동일 출력; `k1.xml:5, 15, 20` |
| Isaac 루트 링크 | URDF 루트 = `pelvis` | URDF에서 child로 등장하지 않는 링크 계산 |
| ONNX 차원 | §F.1 | `onnx.load` |
| 로봇 접촉 마찰 결합 | Isaac: `multiply` 결합(로봇 0.8 × 지형 1.0 = 0.8 정지마찰 효과). MuJoCo: 접촉쌍 마찰 혼합 규칙은 MuJoCo 문서상 요소별 max로 알려져 있으나 이번에 소스로 검증하지 않음 → 위 표의 마찰 비교는 **미확인** | `VEL/velocity_env_cfg.py:46-57` |

- 환경 부작용 고지: 위 MuJoCo 확인을 위해 중지돼 있던 컨테이너 `ai_sapiens`를 잠시 `docker start` 했다가 `docker stop`으로 되돌렸다(상태 `Exited`). 그 컨테이너 안 `/tmp/ts.cc`, `/tmp/ts`(스크래치 C++ 프로그램)가 남아 있다. 프로젝트 소스는 변경하지 않았다. `rsl_rl` 소스는 읽기 위해 스크래치 디렉터리로 복사했다.

---

## 요약 (보고서에 그대로 사용 가능)

**환경·MDP.** 학습은 Isaac Lab(PhysX TGS, 물리 dt 0.005 s, decimation 4 → 정책 50 Hz)에서 K1 휴머노이드(23관절)를 대상으로 한다. 정책은 몸통 프레임 각속도·투영 중력·속도 명령(vx, vy, ωz)·관절 위치/속도 오차·직전 행동의 6개 term을 각 5프레임 history로 쌓은 390차원 관측(Ball은 몸통 프레임 공 상대 위치 3×5 추가로 405차원)을 받아, 관절 목표 $q^{des}=q^{def}+0.25a$ 를 출력하고 관절 PD($K_p$ 20–200, $K_d$ 2–5, 토크 한계 47.3/96.9 N·m)가 이를 추종한다. 명령은 10 s마다 균등 샘플(20%는 정지 명령), heading 오차의 비례제어로 yaw rate를 만든다. 에피소드는 20 s(1000 step)이며, `pelvis`/`torso_link`에 1 N 초과 접촉이 있으면(최근 3 물리 스텝 기준) 종료, 시간 초과는 truncation으로 처리해 가치 부트스트랩한다.

**보상.** 26개 term을 $r_t=\sum_k w_k f_k\,\Delta t$ ($\Delta t=0.02$)로 합산한다. 핵심은 yaw 프레임 선속도 추종 $\exp(-\lVert v^{cmd}_{xy}-v^{yaw}_{xy}\rVert^2/0.5^2)$(가중 1.0)과 월드 yaw 각속도 추종(1.0), 생존 +0.15, 종료 −200, 자세·높이·관절편차·토크/가속도·발 접촉(체공시간, 단일지지, 미끄러짐, 착지 충격, 클리어런스, 발 자세) 정규화 항이다. Mission 4종은 Flat과 보상이 동일하고 Ball만 접근 보상(0.5·$e^{-d/0.5}$)과 공의 월드 +x 속도 보상(1.0)이 추가된다. 로그의 `Episode_Reward/<term>`은 "에피소드 누적 $w f\Delta t$ 의 평균을 항상 20 s로 나눈 값", `Mean reward`는 "최근 100개 완료 에피소드의 보상 합(할인 없음)"이다.

**알고리즘.** rsl-rl-lib 3.0.1의 PPO: 대각 가우시안 정책(상태 독립 학습 std, 초기 1.0), actor/critic 각각 MLP [256,128,128](ELU), 관측 정규화 없음, critic은 비대칭(특권 `base_lin_vel` 추가, 입력 405). 손실 = clip(0.2) 서로게이트 + 계수 1.0의 클리핑 가치손실 − 0.008·엔트로피, GAE(γ=0.99, λ=0.95, 배치 단위 advantage 정규화), 24 step×N env 배치를 4 미니배치·5 에폭(iteration당 20 gradient step)으로 갱신, Adam lr 1e-3을 KL 목표 0.01에 맞춰 ×/÷1.5로 적응(범위 1e-5~1e-2), grad norm 1.0 클립.

**랜덤화.** 시작 시 몸통 질량 ±5 kg·COM ±5 cm(z ±1 cm), 리셋 시 루트 xy ±0.5 m·yaw ±π·속도 ±0.5, 관절 기본값×U(0.5,1.5), 10–15 s마다 xy 속도 ±0.5 m/s 푸시. 마찰은 상수(0.8/0.6), 관절 게인·armature·시뮬 dt는 랜덤화하지 않는다.

**커리큘럼·지형.** `terrain_levels_vel`: 리셋 시 이동거리 > 4 m면 레벨↑, < 10·‖명령_xy‖ m이면 레벨↓, 최상 레벨 초과 시 무작위 레벨. 8×8 m 타일 10행×10열. Rough(평지 10%·무작위 노이즈 50%·경사 40%), Stairs(오름/내림 피라미드 각 50%, 계단 높이 0.02→0.12 m, 폭 0.3 m), Hurdle(평지 10%·이중 링 허들 90%). ⚠️ Hurdle은 난이도가 높을수록 허들이 **낮아지는** 소스 공식(`h=0.15−0.13d`)이라 커리큘럼 방향이 의도와 반대일 수 있다. 무작위 노이즈 지형은 난이도를 무시한다.

**배포.** `train.py`가 `params/sim2real.yaml`을 만들고, `play.py`가 actor 평균만 담은 `exported/policy.onnx`(입력 `obs`, 출력 `actions`, opset 18)를 만든다. 두 파일을 한 쌍으로 `ai_sapiens_sim2real/assets/k1/locomotion/velocity/<skill>/`에 두고 `k1_config.yaml`에 `state_behaviors`/`state_machine`을 추가하면 C++ 노드가 yaml의 관측 순서·scale·PD·기본자세·명령 범위로 MuJoCo(timestep 0.002 s, implicitfast)에서 실행한다. 현재 탑재된 `walk_default`는 다른 설정으로 학습된 [512,256,128] 모델이며, Ball 정책은 `ball_pos` 관측이 C++에 없어 그대로는 실행할 수 없다.

---

## 미확인 목록

1. PhysX 관절 드라이브의 내부 적분/구동 방식(Isaac Sim 바이너리). 소스의 `ImplicitActuator.compute`는 기록용 토크만 계산한다(`actuator_pd.py:115-140`).
2. `push_robot`(interval) 이벤트의 env별 타이밍 규칙 — `event_manager` 미열람.
3. Isaac에서 URDF import 시 fixed joint 병합 여부 → `undesired_contacts` 대상 body가 정확히 몇 개인지(URDF 링크 기준 21개로 계산).
4. `clip_onnx_actions`(`play.py:213`)의 동작(`clip_actions=None`일 때) 본문 미열람.
5. selector가 비-mimic 정책 상태를 가리킬 때의 런타임 동작, 키보드 `selector_navigation`의 정확한 동작.
6. `ai_sapiens_sim2real` 에셋 추가 후 재빌드가 필요한지(추론만 함, 실행 검증 안 함).
7. MuJoCo와 Isaac의 접촉 마찰 혼합 규칙 비교(MuJoCo 측은 소스로 검증하지 않음), MuJoCo 쪽 관절 속도 제한 설정 여부, Isaac 발 충돌 형상.
8. 허들 커리큘럼 방향이 의도인지 여부(소스 공식은 확인, 의도는 확인 불가).
9. 실제 학습 성능·수렴 곡선 — 모든 로그가 스모크 테스트이며, TensorBoard 이벤트 파일 값은 열어보지 않음.
10. `walk_default`를 학습한 원본 설정·저장소(저장소 내 근거 없음).
11. 토르소 질량이 5 kg 질량 랜덤화(−5 kg)보다 큰지(음수 질량 가능성) — URDF 질량값 미확인.
12. 학습 시 `joint_acc`의 시간 간격이 물리 스텝(0.005 s)인지 env 스텝(0.02 s)인지 — `articulation_data.py:744-753`은 호출 간 경과 시뮬 시간으로 나누는 것까지 확인했고 호출 빈도는 보상 계산 시점(env 스텝당 1회로 추정)에 의존해 확정하지 않음.
