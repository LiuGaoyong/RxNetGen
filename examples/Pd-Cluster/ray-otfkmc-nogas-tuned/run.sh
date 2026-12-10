#!/bin/bash
# shellcheck disable=SC2206
#SBATCH --nodes=1
#SBATCH --cpus-per-task=128
#SBATCH --ntasks-per-node=1
#SBATCH --tasks-per-node=1
#SBATCH --job-name=Ray-OTFKMC-Pd344-nogas
#SBATCH --partition=hfacnormal01
#SBATCH --exclusive

# High-throughput Ray OTF-KMC on bare Pd344 nanoparticle (EMT calculator).
#
# Key Ray efficiency knobs demonstrated here:
#   - ray_worker_mode=actor_pool     : persistent workers keep calculator warm
#   - ray_reserve_driver_cpus=-1     : auto-reserve 1 CPU for Driver/Actor/Raylet
#   - pin_worker_threads=true        : prevents OMP/BLAS oversubscription
#   - exploration.stopping_rule=batch_plateau + batch_size=16 : deterministic
#     Ray sliding-window exploration with contiguous dir_id prefix commit
#   - exploration.record_trajectories=false & persist_interval_seconds=30
#   - event.vib_mode=dimer_mask      : local-DOF vibrational pruning (opt-in;
#     set event.vib_mode=all for full-cluster Hessian parity)
#
# Local quick test:
#   cd examples/Pd-Cluster/ray-otfkmc-nogas-tuned
#   RXNETGEN_LOCAL_FAST=1 bash run.sh
#
# Slurm production submit:
#   sbatch run.sh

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

# Adjust budgets automatically when running a local smoke test.
if [[ "${RXNETGEN_LOCAL_FAST:-0}" == "1" ]]; then
    MAX_STEPS=2
    MAXTRY=16
    BATCH_SIZE=8
    SITE_ENV=10.0
    SITE_MOV=5.0
else
    MAX_STEPS=50
    MAXTRY=200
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
    run_type=otfkmc \
    restart=false \
    outputs=./outputs \
    max_steps="$MAX_STEPS" \
    atoms.filename=../structure.xyz \
    calculator=emt \
    site.env_threshold="$SITE_ENV" \
    site.max_moved_threshold="$SITE_MOV" \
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

# Optional opt-in algorithmic speedups (uncomment in rxnetgen-config above):
#   exploration.thetacutoff=15.0             # Batch-frozen Known-SP IP-SPS
#   exploration.skip_ts_vib_on_known_sp=true # Pre-TS-vib dedup on known SPs
#   exploration.seed_strategy=local_bank     # L0 Hessian soft-mode seed bank

rm -rf "$SCRIPT_DIR/outputs"
echo "Configuration generation finished: $SCRIPT_DIR/config.yaml"

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
    nodes_array=($nodes)
    head_node=${nodes_array[0]}
    ip_head="$head_node:6379"
    export ip_head
    echo "Launching Ray cluster via graphatoms-ray symmetric-run (head=$ip_head)"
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
