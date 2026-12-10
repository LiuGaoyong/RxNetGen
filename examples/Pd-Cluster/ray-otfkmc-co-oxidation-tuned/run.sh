#!/bin/bash
# shellcheck disable=SC2206
#SBATCH --nodes=1
#SBATCH --cpus-per-task=128
#SBATCH --ntasks-per-node=1
#SBATCH --tasks-per-node=1
#SBATCH --job-name=Ray-OTFKMC-Pd344-CO-O2
#SBATCH --partition=hfacnormal01
#SBATCH --exclusive

# High-throughput Ray OTF-KMC for CO + O2 oxidation on Pd344 nanoparticle.
#
# Key Ray optimizations exercised by gas-phase + surface catalysis:
#   - Parallel _init_gases()          : CO and O2 optimized concurrently
#   - Compact adsorbate_atoms payload : sends only 2-atom adsorbate coords
#     instead of copying the 280-atom Pd cluster per adsorption candidate
#   - Pre-product-vib dedup           : skips redundant Hessian on known ads
#   - Incremental pattern-deduped + pre-filtered matching with dynamic chunks
#   - TS-free ApplyPayload reaction application
#
# Local quick test:
#   cd examples/Pd-Cluster/ray-otfkmc-co-oxidation-tuned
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
    NFIB=4
    SITE_ENV=10.0
    SITE_MOV=5.0
else
    MAX_STEPS=100
    MAXTRY=128
    BATCH_SIZE=16
    NFIB=10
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
    +event.gas_sticking="{CO:1.0,O2:1.0}" \
    +initial_gas_pressure="{CO:101325.0,O2:50662.5}" \
    event.temperature=500.0 \
    event.vib_mode=dimer_mask \
    exploration.stopping_rule=batch_plateau \
    exploration.batch_size="$BATCH_SIZE" \
    exploration.plateau_batches=2 \
    exploration.maxtry="$MAXTRY" \
    exploration.nfibonacci="$NFIB" \
    exploration.rng_seed=42 \
    exploration.skip_product_vib_on_known=true \
    exploration.record_trajectories=false \
    exploration.persist_interval_seconds=30.0 \
    exploration.persist_every_n_new=10 \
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
