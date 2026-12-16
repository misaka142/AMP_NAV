#!/usr/bin/env bash
# Pure stage-by-stage CHE training launcher for the group Linux GPU server (`yxm_fusion` env).
# Note: Do NOT hardcode `trainreg` or personal keys inside this script.
# Invoke externally inside `tmux` via:
#   trainreg run -- bash scripts/server/run_che_pipeline.sh g1 4096

set -euo pipefail

ROBOT="${1:-g1}"         # g1 or x2
NUM_ENVS="${2:-4096}"    # Parallel IsaacLab environments on RTX 4090 (48GB)
PHASE="${3:-all}"        # vel | posture | perceptive | tracker | generator | all

ROBOT_UPPER="$(echo "$ROBOT" | tr '[:lower:]' '[:upper:]')"
CHE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$CHE_DIR"

export PYTHONPATH="$CHE_DIR/source/beyondAMP:$CHE_DIR/source/rsl_rl_amp:$CHE_DIR/source/che_lab:${PYTHONPATH:-}"

echo "[CHE Pipeline] Robot=${ROBOT_UPPER} | Envs=${NUM_ENVS} | Phase=${PHASE}"

if [[ "$PHASE" == "vel" || "$PHASE" == "all" ]]; then
    echo "=== Phase 1 (Criterion 1): AMP Upright Velocity Control ==="
    python -u scripts/train_amp.py \
        --task "CHE-${ROBOT_UPPER}-AMP-Vel-v0" \
        --num_envs "$NUM_ENVS" \
        --headless
fi

if [[ "$PHASE" == "posture" || "$PHASE" == "all" ]]; then
    echo "=== Phase 2A (Criterion 2 Hierarchical): 5D Multi-Posture Conditioned AMP ==="
    python -u scripts/train_amp.py \
        --task "CHE-${ROBOT_UPPER}-AMP-Posture-v0" \
        --num_envs "$NUM_ENVS" \
        --headless
fi

if [[ "$PHASE" == "perceptive" || "$PHASE" == "all" ]]; then
    echo "=== Phase 2B (Criterion 2 End-to-End): 105-Ray 3D Perceptive Multi-Posture Navigation ==="
    python -u scripts/train_amp.py \
        --task "CHE-${ROBOT_UPPER}-Nav-Perceptive-v0" \
        --num_envs "$NUM_ENVS" \
        --headless
fi

if [[ "$PHASE" == "tracker" || "$PHASE" == "all" ]]; then
    echo "=== Phase 3A: 50Hz Universal Whole-Body Tracker ==="
    python -u scripts/train_amp.py \
        --task "CHE-${ROBOT_UPPER}-AMP-Tracker-v0" \
        --num_envs "$NUM_ENVS" \
        --headless
fi

if [[ "$PHASE" == "generator" || "$PHASE" == "all" ]]; then
    echo "=== Phase 3B: 10Hz Two-Stage Scene-Conditioned Diffusion Motion Generator ==="
    python -u scripts/train_generator.py \
        --robot "$ROBOT" \
        --epochs 100
fi
