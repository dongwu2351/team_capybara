# PGM 기반 2대 헌터 동물 몰이 관제 모듈

## 적용한 맵 해석

첨부된 `clean_map.pgm`은 세로형이므로 시뮬레이션 시작 시 시계 방향으로 90도 회전하고, 이전 실험과 동일하게 `5.6m × 2.1m`, `0.05m/pixel`로 변환합니다.

출구 위치는 요청에 따라 **아래쪽 긴 벽의 가로 중앙**으로 가정했습니다.

- 출구 중심: `(2.8, 0.0)m`
- 출구 폭: `0.8m`
- 성공 판정 반경: `0.4m`

출구를 위쪽 중앙으로 바꾸려면 `run_500.py`의 `exit_side="bottom"`을 `"top"`으로 바꾸고 출구 Y 좌표를 `2.1`로 변경합니다.

## 관제 API

2대 간격과 목표점 할당을 보장하려면 관제기는 두 헌터의 현재 위치를 함께 받아야 합니다.

```python
pair_order = supervisor.plan_pair_orders(
    hunter_poses=(hunter1_pose, hunter2_pose),
    animal_position=animal_position,
    phase="formation",  # 또는 "active"
)

hunter1_order = pair_order.for_hunter(0)
```

각 `HunterOrder`의 주요 출력:

- `next_waypoint`: 로컬 자율주행기에 즉시 전달할 다음 좌표
- `target_pose`: 최종 포메이션 좌표와 Z축 yaw
- `path`: PGM 장애물을 반영한 A* 경로
- `partner_target`: 상대 헌터의 목표 좌표
- `expected_spacing_m`: 1.2m

요청한 단일 헌터 함수 형태도 제공합니다.

```python
order = supervisor.plan_single_hunter_order(
    hunter_id=0,
    hunter_pose=hunter1_pose,
    partner_pose=hunter2_pose,
    animal_position=animal_position,
    phase="active",
)
```

`partner_pose`가 필요한 이유는 두 헌터가 목표점을 서로 바꾸어 가는 현상을 막고, 1.2m 간격을 유지하기 위해서입니다.

## ROS 2 Nav2 연결

```python
from herding_control.ros2_adapter import order_to_nav2_pose_stamped
message = order_to_nav2_pose_stamped(order, frame_id="map")
```

생성된 `PoseStamped`를 각 로봇의 Nav2 goal topic/action으로 전달할 수 있습니다.

## 실행

```bash
cd farmguard_bot/src/map_simul
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-learning.txt
python run_500.py --trials-per-spawn 250 --seed 20260710
```

총 500회가 실행됩니다.

## 시뮬레이션 조건

- 헌터 속도: 0.3m/s
- 헌터 반경: 0.2m
- 헌터 중심 간격: 1.2m
- 동물 직진 속도: 0.6m/s
- 동물 회전 속도: 0.4m/s
- 행동 확률: 직진 50%, 좌회전 25%, 우회전 25%
- 명령 유지: 0.1초(30Hz에서 3프레임)
- 최소 회전반경: 2.0m
- 최초 방향: 헌터 중점에서 멀어지는 방향 기준 ±45° truncated Gaussian, σ=15°
- 현재 위치 오차: 2차원 벡터 최대 0.1m
- 동물 출현: `(1,1)` 근처 250회, `(3,1)` 근처 250회


### 조용한 포메이션 경로

동물의 실제 인식 경계는 헌터 중심 기준 `0.2 + 0.3 = 0.50m`입니다. 동물이 정지한 상태에서 약 0.7초 동안 위치를 평균낸 뒤, `0.52m`의 keep-out 원을 A* 장애물로 추가합니다.

## CNN/Transformer 학습 구조

학습 진입점은 `run_500_parallel.py`입니다. CNN과 Transformer는 같은 `HerdingEnv`와 PPO 설정을 사용하고, 관측 특징 추출기만 다릅니다.

- 관측: 맵, 출구, 두 헌터, 동물, 코너 상태 등을 누적한 `28 × H × W` uint8 텐서
- 행동: `[hunter1_v, hunter1_w, hunter2_v, hunter2_w]`를 `[-1, 1]`로 정규화한 4차원 벡터
- 안전 제약: 실행 전에 벽/헌터 충돌 방지와 1.2m 간격 유지를 위한 projection 적용
- 일반 시나리오 제한 시간: 20초
- 코너로 판정된 에피소드 제한 시간: 60초
- 성공 보상: 출구까지의 진행도와 빠른 성공을 보상
- 안전/형상 보상: 충돌, 벽 막힘, 간격 오차를 감점하고 `1.2m ± 0.10m` 유지에 가점

CNN 특징 추출기는 `32 → 64 → 64` 채널의 3개 convolution layer와 256차원 출력층을 사용합니다. Transformer는 convolution 없이 `7 × 7` patch, embedding 256, encoder 6층, head 8개, MLP 1024 구성을 사용합니다.

공통 PPO 설정은 다음과 같습니다.

| 항목 | 값 |
| --- | ---: |
| `n_steps` | 2048 |
| `batch_size` | 256 |
| `learning_rate` | `3e-4` |
| `gamma` | `0.995` |
| `gae_lambda` | `0.95` |
| `clip_range` | `0.2` |
| `ent_coef` | `0.01` |

학습은 seed를 Python/NumPy/Torch/Subprocess 환경에 고정하고 deterministic Torch kernel을 사용합니다. GPU에서 deterministic 연산을 지원하지 않으면 즉시 오류가 날 수 있습니다.

## CNN 학습

먼저 10만 step smoke 학습으로 환경과 저장 경로를 확인합니다.

```bash
python run_500_parallel.py --mode train --architecture cnn --scenario normal --model-path models/herding_cnn_ppo_smoke.zip --log-dir training_logs/cnn_smoke --total-timesteps 100000 --eval-freq 50000 --validation-episodes 100 --workers 8 --seed 20260710
```

저장된 기존 실험과 같은 조건으로 normal과 corner를 각각 100만 step 학습하려면 다음 명령을 사용합니다.

```bash
python run_500_parallel.py --mode train --architecture cnn --scenario normal --model-path models/herding_cnn_ppo_normal_1m.zip --log-dir training_logs/cnn_normal --total-timesteps 1000000 --eval-freq 100000 --validation-episodes 100 --workers 8 --seed 20260712

python run_500_parallel.py --mode train --architecture cnn --scenario corner --model-path models/herding_cnn_ppo_corner_1m.zip --log-dir training_logs/cnn_corner --total-timesteps 1000000 --eval-freq 100000 --validation-episodes 100 --workers 8 --seed 20260713
```

기존 체크포인트에서 이어서 학습할 때는 `--resume-from`을 지정합니다. `--total-timesteps`는 추가로 학습할 step 수입니다.

```bash
python run_500_parallel.py --mode train --architecture cnn --scenario normal --model-path models/herding_cnn_ppo_normal_1m.zip --resume-from models/herding_cnn_ppo_normal_1m.zip --log-dir training_logs/cnn_normal_resume --total-timesteps 900000 --eval-freq 100000 --validation-episodes 100 --workers 8 --seed 20260712
```

학습된 CNN 모델 평가는 다음과 같이 실행합니다.

```bash
python run_500_parallel.py --mode eval --architecture cnn --scenario normal --model-path models/herding_cnn_ppo_normal_1m.zip --eval-episodes 500 --seed 21260712
```

## Transformer 학습

Transformer는 코너 탈출 행동을 안정적으로 학습시키기 위해 rule-based `HerdingSupervisor`의 성공 행동을 먼저 수집하고 Behavior Cloning(BC)으로 actor를 warm-start한 뒤 PPO를 수행합니다.

### 1. 코너/일반 preflight 데이터 수집

4개 코너에서 각각 25회, normal에서 100회를 실행합니다. 통과 조건은 코너 전체에서 최소 `95/100`, 각 코너에서 최소 `23/25` 성공하고, 충돌 시도·잘못된 opening target·NaN 에피소드가 모두 0인 것입니다. 학습 진입 시에는 corner 100회와 normal 100회가 수행됐는지도 다시 확인합니다. BC 데이터에는 이 중 성공했고 NaN이 없는 에피소드만 저장됩니다.

```bash
python run_500_parallel.py --mode preflight --preflight-output datasets/transformer_preflight --preflight-episodes-per-corner 25 --preflight-normal-episodes 100 --seed 20260720
```

결과는 `datasets/transformer_preflight/summary.json`과 `episodes/*.npz`에 생성됩니다. preflight가 실패하면 프로세스가 exit code 2로 종료되며, 실패한 데이터로 BC/PPO를 시작하면 안 됩니다.

### 2. BC warm-start + mixed PPO 200만 step

BC는 episode 단위로 15%를 validation에 사용하고, Smooth L1 loss와 batch 256으로 20 epoch 학습합니다. 이후 normal/corner를 함께 평가하는 mixed PPO를 200만 step 수행합니다.

```bash
python run_500_parallel.py --mode train --architecture transformer --scenario mixed --model-path models/herding_transformer_mixed_2m.zip --log-dir training_logs/transformer_mixed --total-timesteps 2000000 --eval-freq 50000 --validation-episodes 100 --workers 8 --seed 20260721 --transformer-bc-data datasets/transformer_preflight --transformer-bc-epochs 20 --transformer-bc-batch-size 256
```

### 포함된 warm-start에서 바로 PPO 시작

저장소에는 30MB 미만인 Transformer BC warm-start 모델이 포함되어 있습니다.

- 경로: `models/pretrained/herding_transformer_bc_warmstart.zip`
- 크기: 21,690,818 bytes (`20.686 MiB`)
- SHA-256: `E4407586FAF4846D640BE78F22383F94D59827D3F63E8500D83E69EF28FACA7D`
- 저장 환경: Stable-Baselines3 `2.9.0`, Python `3.12.7`, PyTorch `2.13.0+cu130`

preflight와 BC를 다시 실행하지 않고 이 모델에서 PPO를 이어가려면 다음 명령을 사용합니다. `--resume-from`과 `--transformer-bc-data`는 동시에 사용할 수 없습니다.

```bash
python run_500_parallel.py --mode train --architecture transformer --scenario mixed --model-path models/herding_transformer_mixed_2m.zip --resume-from models/pretrained/herding_transformer_bc_warmstart.zip --log-dir training_logs/transformer_mixed_resume --total-timesteps 2000000 --eval-freq 50000 --validation-episodes 100 --workers 8 --seed 20260721
```

포함된 warm-start 모델 자체를 평가할 수도 있습니다.

```bash
python run_500_parallel.py --mode eval --architecture transformer --scenario mixed --model-path models/pretrained/herding_transformer_bc_warmstart.zip --eval-episodes 100 --seed 21260721
```

## 체크포인트 선택과 Git 관리

`--model-path`에는 validation 기준 최적 모델이 저장되고, 학습 마지막 상태는 같은 위치의 `*_last.zip`으로 저장됩니다. mixed 시나리오의 최적 모델은 다음 우선순위로 선택합니다.

1. normal/corner 성공률 중 낮은 값
2. 두 성공률의 합
3. 두 시나리오 중 낮은 간격 허용범위 유지율
4. 두 시나리오 중 큰 평균 간격 오차의 역순

데이터셋, 로그, 평가 이미지, 일반 학습 체크포인트와 30MB 이상 모델은 `.gitignore`로 제외됩니다. 현재 보관 자료에서 CNN validation JSON은 확인됐지만 실제 CNN checkpoint 파일은 남아 있지 않아 저장소에는 포함하지 않았습니다. 최종 Transformer PPO checkpoint도 약 60MB이므로 제외하고, 실행 가능한 20.686MiB BC warm-start만 버전 관리합니다.
