# Herding Learning Guide

기존 PGM/A*/규칙 기반 `HerdingSupervisor`는 Expert 및 fallback으로 계속 사용합니다. 새 정책은 강체 포메이션 action `[vx, vy, omega]`만 예측하며 `ActionProjector`가 1.2m 간격과 맵 안전을 강제합니다.

## 로컬 설치 및 검증

```powershell
cd C:\map_simul
python -m pip install -r requirements.txt
python -m pip install -r requirements-learning.txt
python test_control_function.py
python example_control.py
python -m pytest -q
```

## Phase 1: Expert와 Behavior Cloning

```powershell
python -m learning.data.collect_expert --normal-episodes 2000 --corner-episodes 2000 --seed 20260710 --output datasets\expert
python -m learning.train_bc --dataset datasets\expert --epochs 100 --batch-size 256 --learning-rate 3e-4 --seed 20260710 --output models\behavior_cloning
python -m learning.evaluate_policy --model models\behavior_cloning\best_model.pt --scenario normal --episodes 500 --seed 21260710 --output logs\evaluations\bc_normal
python -m learning.evaluate_policy --model models\behavior_cloning\best_model.pt --scenario corner --episodes 500 --seed 22260710 --output logs\evaluations\bc_corner
```

## Phase 2: DAgger

```powershell
python -m learning.train_dagger --initial-model models\behavior_cloning\best_model.pt --iterations 5 --episodes-per-iteration 800 --seed 20260710 --output models\dagger
```

## Phase 3: PPO

```powershell
python -m learning.train_ppo --initial-model models\dagger\final_model.pt --total-timesteps 2000000 --n-envs 8 --seed 20260710 --output models\ppo
```

BC 또는 DAgger가 일반/코너의 독립 500회 평가에서 각각 90%를 달성하면 다음 phase를 실행하지 않습니다.

## Runyour AI 실행

GPU 대여는 과금 작업이므로 사용자의 명시적 승인 후 콘솔에서 수행합니다. 서버 반환도 자동으로 과금 종료라고 가정하지 않고 콘솔 상태를 확인합니다.

1. 별도 Runyour Storage를 서버에 마운트합니다.
2. 저장소를 clone 또는 압축 업로드하고 환경을 설치합니다.
3. `rclone config`에서 `gdrive` remote를 만들고 공유 폴더 쓰기 권한을 검증합니다.
4. 다음 환경 변수를 실제 콘솔 단가와 마운트 경로로 설정합니다.

```bash
export DURABLE_ROOT=/actual/runyour/storage/mount
export RUN_ID=herding_$(date +%Y%m%d_%H%M%S)
export GPU_RATE_C_PER_HOUR=990
bash remote_ops/preflight.sh
tmux new-session -d -s herding "bash remote_ops/run_pipeline.sh"
tmux attach -t herding
```

Google Drive 폴더 ID는 `18xe_N1fdbmhf5blADH7StPryEJcKOBDb`입니다. 서버는 `rclone copy`와 `rclone check`를 사용하며 삭제를 전파하는 `sync`는 사용하지 않습니다.

로컬 PC 백업:

```powershell
powershell -ExecutionPolicy Bypass -File remote_ops\local_pull.ps1 -RunId <RUN_ID>
```

서버 반환 전 `manifest.json`, `DRIVE_SYNC_VERIFIED`, best/last checkpoint, evaluation JSON이 Runyour Storage, Google Drive, 로컬 PC에 모두 존재하는지 확인합니다.
