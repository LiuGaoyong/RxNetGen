#!/bin/bash
# shellcheck disable=SC2206
#SBATCH --nodes=2
#SBATCH --cpus-per-task=128
#SBATCH --ntasks-per-node=1
#SBATCH --tasks-per-node=1
#SBATCH --job-name=Ray-RxnGen-Pd344-pipelined
#SBATCH --partition=hfacnormal01
#SBATCH --exclusive

# Cross-system pipelined Reaction Network Generation (run_type=rxngen) on Pd344.
#
# Key Ray multi-system optimizations exercised here:
#   - Parallel analysis_batch()       : optimizes newly discovered systems in
#     parallel across the compute pool with 1 batched cache lookup + 1 ITLEE
#     find_clusters_batch RPC
#   - Cross-system cluster dedup + LPT scheduling across all active systems
#   - Dynamic work-stealing & zero-latency wait_batch across heterogeneous sites
#   - Dynamic chunk sizing in _match_and_apply + TS-free ApplyPayload +
#     batched record_reconstruction_batch (1 RPC + 1 equivalence.json persist)
#   - ITLEE geometric equivalence (geometry.tolerance=0.15) merges near-equiv
#     Pd344 surface sites while keeping L3a reconstruction safety checks
#
# Local quick test:
#   cd examples/Pd-Cluster/ray-rxngen-pipelined
#   RXNETGEN_LOCAL_FAST=1 bash run.sh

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

if [[ "${RXNETGEN_LOCAL_FAST:-0}" == "1" ]]; then
    MAX_STEPS=2
    MAXTRY=8
    BATCH_SIZE=4
    SITE_ENV=10.0
    SITE_MOV=5.0
else
    MAX_STEPS=4
    MAXTRY=64
    BATCH_SIZE=16
    SITE_ENV=15.0
    SITE_MOV=8.0
fi

rm -rf "$SCRIPT_DIR/outputs" "$SCRIPT_DIR/config.yaml"
rxnetgen-config \
    parallel=ray \
    parallel_workers=0 \
    parallel_ncpus_for_tasks=1 \
    ray_worker_mode=actor_pool \
    ray_reserve_driver_cpus=-1 \
    ray_match_chunk_size=64 \
    pin_worker_threads=true \
    run_type=rxngen \
    restart=false \
    outputs=./outputs \
    max_steps="$MAX_STEPS" \
    atoms.filename=../structure.xyz \
    calculator=emt \
    site.env_threshold="$SITE_ENV" \
    site.max_moved_threshold="$SITE_MOV" \
    geometry.tolerance=0.15 \
    geometry.reconstruction_check=true \
    geometry.delta_halving=true \
    exploration.stopping_rule=batch_plateau \
    exploration.batch_size="$BATCH_SIZE" \
    exploration.plateau_batches=2 \
    exploration.maxtry="$MAXTRY" \
    exploration.rng_seed=42 \
    exploration.skip_product_vib_on_known=true \
    exploration.record_trajectories=false \
    exploration.persist_interval_seconds=30.0 \
    exploration.persist_every_n_new=10 \
    event.vib_mode=dimer_mask \
    | tee config.yaml

rm -rf "$SCRIPT_DIR/outputs"
echo "Configuration generation finished: $SCRIPT_DIR/config.yaml"

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
    nodes_array=($nodes)
    head_node=${nodes_array[0]}
    ip_head="$head_node:6379"
    export ip_head
    srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" \
        graphatoms-ray symmetric-run \
        --address "$ip_head" \
        --min-nodes "$SLURM_JOB_NUM_NODES" \
        --num-cpus="${SLURM_CPUS_PER_TASK}" \
        -- rxnetgen-run -cp "$SCRIPT_DIR" -cn config.yaml
else
    echo "== Local Environment (No Slurm) =="
    rxnetgen-run -cp "$SCRIPT_DIR" -cn config.yaml
fi
