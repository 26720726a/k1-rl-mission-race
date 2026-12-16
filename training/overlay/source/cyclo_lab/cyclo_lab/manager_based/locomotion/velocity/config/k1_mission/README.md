# K1 Mission Race 단계별 태스크

| 단계 | Task ID | 맵 | 로그 폴더 |
|---|---|---|---|
| 1 험지 | `Cyclo-Mission-Rough-K1-Rev1-v0` | 랜덤 요철 + 경사 | `logs/rsl_rl/k1_mission_rough` |
| 2 계단 | `Cyclo-Mission-Stairs-K1-Rev1-v0` | 피라미드 / 역피라미드 계단 | `logs/rsl_rl/k1_mission_stairs` |
| 3 축구공 | `Cyclo-Mission-Ball-K1-Rev1-v0` | 평지 + 공 | `logs/rsl_rl/k1_mission_ball` |
| 4 허들 | `Cyclo-Mission-Hurdle-K1-Rev1-v0` | 정사각 링 2개 허들 (`hurdle_terrain.py`, 높이 0.03→0.28 m) | `logs/rsl_rl/k1_mission_hurdle` |

## 설치 위치
기존 K1 velocity 설정 옆에 폴더째 복사:
```
cyclo_lab/.../manager_based/locomotion/velocity/config/k1_mission/
```
config 패키지가 자동 import 되지 않으면 상위 `__init__.py`에 `from . import k1_mission` 추가.

## 실행 (컨테이너 안, /workspace/cyclo_lab)
```bash
# 맵만 눈으로 확인 (학습 전, 적은 env)
${ISAACLAB_PATH}/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Cyclo-Mission-Stairs-K1-Rev1-v0 --num_envs 16 --max_iterations 1

# 학습
${ISAACLAB_PATH}/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Cyclo-Mission-Stairs-K1-Rev1-v0 --num_envs 2048 --headless

# 재생
${ISAACLAB_PATH}/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Cyclo-Mission-Stairs-K1-Rev1-v0 --num_envs 16
```

## 설계 원칙
- 관측·행동·dt·PD 게인은 `K1Rev1FlatEnvCfg` 그대로 → MuJoCo 이식 시 불일치 최소화
- 정책 관측에 height scan 없음(blind). 지형 태스크(Rough/Stairs/Hurdle)는 높이 스캐너를 **보상 계산에만** 사용 (base_height, feet_clearance 를 지면 기준 상대 높이로)
- 축구공은 관측 추가 없음(390차원). 로봇은 월드 +x 를 보고 시작, 공은 정면 +0.35~+0.6 m. 보상: ball_forward(로봇 yaw 프레임 전방 속도) + ball_far(공이 1.5 m 이상 멀어지면 페널티)
- 지형 난이도는 terrain curriculum으로 자동 상승

## 분석 보고서(ANALYSIS.md)로 확인·수정할 것
- [ ] import 경로: `K1Rev1FlatEnvCfg`, `K1Rev1FlatPPORunnerCfg`
- [ ] 명령 term 이름 `base_velocity`, 커리큘럼 term 이름 `terrain_levels`
- [ ] `isaaclab_tasks` velocity mdp 사용 가능 여부 (cyclo_lab 자체 mdp면 교체)
- [ ] 계단·허들 높이, 공 크기·질량 → Mission Race 실측값
- [ ] `quat_apply_inverse` 존재 여부 (없으면 `quat_rotate_inverse`)
