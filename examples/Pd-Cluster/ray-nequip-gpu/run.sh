#!/bin/bash
# shellcheck disable=SC2206
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --tasks-per-node=1
#SBATCH --job-name=Ray-NequIP-GPU-Pd344
#SBATCH --partition=gpu
#SBATCH --exclusive

# Production GPU/MLIP Ray OTF-KMC template for Pd344 with NequIP.
#
# Why actor_pool + fractional GPUs shines for MLIPs (NequIP / MACE / Allegro):
#   - ray_worker_mode=actor_pool      : loads the compiled NequIP TorchScript
#     model ONCE per worker actor and keeps CUDA weights warm across all tasks
#   - parallel_ngpus_for_tasks=0.5    : runs 2 concurrent workers per GPU
#     (8 workers on 4 GPUs) to hide Python/ASE/LBFGS CPU gaps between CUDA
#     kernels; raise to 1.0 for large models or VRAM-bound clusters
#   - parallel_ncpus_for_tasks=4 + pin_worker_threads=true : prevents PyTorch
#     CPU thread-pool thrashing across co-located actors
#   - ray_reserve_driver_cpus=2       : dedicated headroom for Driver + Actor
#   - exploration.thetacutoff=15.0 + skip_ts_vib_on_known_sp=true +
#     seed_strategy=local_bank + event.vib_mode=dimer_mask : minimizes force
#     calls when each MLIP evaluation costs 5-50 ms
#
# Prerequisites:
#   1. uv sync --extra nequip
#   2. Point MODEL_PATH to your compiled .nequip.pth model
#
# Config-only dry check (no GPU required):
#   cd examples/Pd-Cluster/ray-nequip-gpu
#   RXNETGEN_CONFIG_ONLY=1 bash run.sh

set +u
set -euo pipefail
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    SCRIPT_DIR="$SLURM_SUBMIT_DIR"
else
    SOURCE="${BASH_SOURCE[0]}"
    while [ -h "$SOURCE" ]; do
        DIR="$(cd -P -- "$(dirname -- "$SOURCE")" && pwd)"
        SOURCE="$(readlink -- "$SOURCE")"
        [[ "$SOURCE" != /* ]] && SOURCE="$DIR/$SOURCE"
    done
    SCRIPT_DIR="$(cd -P -- "$(dirname -- "$SOURCE")" && pwd)"
fi
CURRENT_DIR="$(pwd -P)"

if [[ "$SCRIPT_DIR" != "$CURRENT_DIR" ]]; then
    echo "Please enter the script directory first:"
    echo "  cd $SCRIPT_DIR"
    exit 1
fi

MODEL_PATH="${MODEL_PATH:-~/.local/nequip-oam-0.1/PdAgCHO-S.nequip.pth}"
DEVICE="${DEVICE:-cuda}"
NGPUS_PER_TASK="${NGPUS_PER_TASK:-0.5}"
NCPUS_PER_TASK="${NCPUS_PER_TASK:-4}"

rm -rf "$SCRIPT_DIR/outputs" "$SCRIPT_DIR/config.yaml"
rxnetgen-config \
    parallel=ray \
    parallel_workers=0 \
    parallel_ncpus_for_tasks="$NCPUS_PER_TASK" \
    parallel_ngpus_for_tasks="$NGPUS_PER_TASK" \
    ray_worker_mode=actor_pool \
    ray_reserve_driver_cpus=2 \
    ray_match_chunk_size=64 \
    pin_worker_threads=true \
    run_type=otfkmc \
    restart=false \
    outputs=./outputs \
    max_steps=50 \
    atoms.filename=../structure.xyz \
    calculator=nequip \
    calculator.device="$DEVICE" \
    "calculator.compile_path.path='$MODEL_PATH'" \
    +event.gas_sticking="{CO:1.0,O2:1.0}" \
    +initial_gas_pressure="{CO:101325.0,O2:50662.5}" \
    event.temperature=500.0 \
    event.vib_mode=dimer_mask \
    exploration.stopping_rule=batch_plateau \
    exploration.batch_size=16 \
    exploration.plateau_batches=2 \
    exploration.maxtry=200 \
    exploration.rng_seed=42 \
    exploration.seed_strategy=local_bank \
    exploration.thetacutoff=15.0 \
    exploration.ip_sps_auto_halve=true \
    exploration.skip_product_vib_on_known=true \
    exploration.skip_ts_vib_on_known_sp=true \
    exploration.record_trajectories=false \
    exploration.persist_interval_seconds=30.0 \
    exploration.persist_every_n_new=10 \
    | tee config.yaml

rm -rf "$SCRIPT_DIR/outputs"
echo "Configuration generation finished: $SCRIPT_DIR/config.yaml"

if [[ "${RXNETGEN_CONFIG_ONLY:-0}" == "1" ]]; then
    echo "RXNETGEN_CONFIG_ONLY=1 set; skipping execution."
    exit 0
fi

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
    nodes_array=($nodes)
    head_node=${nodes_array[0]}
    ip_head="$head_node:6379"
    export ip_head
    NGPUS_NODE="${SLURM_GPUS_ON_NODE:-4}"
    srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" \
        graphatoms-ray symmetric-run \
        --address "$ip_head" \
        --min-nodes "$SLURM_JOB_NUM_NODES" \
        --num-cpus="${SLURM_CPUS_PER_TASK}" \
        --num-gpus="$NGPUS_NODE" \
        -- rxnetgen-run -cp "$SCRIPT_DIR" -cn config.yaml
else
    echo "== Local Environment (No Slurm) =="
    rxnetgen-run -cp "$SCRIPT_DIR" -cn config.yaml
fi
