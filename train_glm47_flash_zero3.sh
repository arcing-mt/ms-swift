#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# The 40 fixed 8202-token samples give one full global batch of 32 at microbatch 4.
# With drop_last enabled, microbatch 8 on eight cards needs at least 64 samples.
# Use --max_steps 10 for the ten-step benchmark.
# Set MUSA_PROFILE=1 to export a CPU+MUSA Chrome trace for the inclusive
# MUSA_PROFILE_START_STEP..MUSA_PROFILE_END_STEP range. The defaults are 1..1
# on rank 0, and MUSA_PROFILE_DIR defaults to output_dir/profiler.
# Set MUSA_PROFILE_RECORD_SHAPES=1 for input shapes and MUSA_PROFILE_WITH_STACK=1 for call stacks.
# MUSA_MATE_ATTN_BWD defaults to the S8202 backward with 128-row dO tiles and reordered dQ atomics.
# Set it to false to use stock MATE.
# musa_mate uses MATE grouped GEMMs for both expert passes.
# --tf32 true enables TF32 for muDNN and MUSA matmul in each training process.
# Use --experts_impl eager to compare against the original expert implementation.
dataset="${DATASET:-$repo/data/random-8202-seed42.jsonl}"
if (( $# )) && [[ $1 != --* ]]; then
    dataset=$1
    shift
fi
python=${SWIFT_PYTHON:-"$repo/../.venvs/ms-swift/bin/python"}
model_dir="${MODEL_DIR:-$repo/../models/GLM-4.7-Flash}"
output_dir="${OUTPUT_DIR:-$repo/output/glm47-flash-full-zero3}"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export MUSA_PROFILE=${MUSA_PROFILE:-0}
export MUSA_PROFILE_START_STEP=${MUSA_PROFILE_START_STEP:-1}
export MUSA_PROFILE_END_STEP=${MUSA_PROFILE_END_STEP:-1}
export MUSA_PROFILE_RANK=${MUSA_PROFILE_RANK:-0}
export MUSA_PROFILE_DIR=${MUSA_PROFILE_DIR:-$output_dir/profiler}
export MUSA_PROFILE_RECORD_SHAPES=${MUSA_PROFILE_RECORD_SHAPES:-0}
export MUSA_PROFILE_WITH_STACK=${MUSA_PROFILE_WITH_STACK:-0}
# Use torch_musa RMSNorm, MLA RoPE and SwiGLU; keep the existing top-4 fusion.
export MUSA_NATIVE_GLM_KERNELS=${MUSA_NATIVE_GLM_KERNELS:-true}
export MUSA_MATE_ATTN_BWD=${MUSA_MATE_ATTN_BWD:-true}
export MUSA_ROPE=${MUSA_ROPE:-true}
export MUSA_MOE_COMBINE=${MUSA_MOE_COMBINE:-true}
export MUSA_MOE_COMBINE_BACKWARD=${MUSA_MOE_COMBINE_BACKWARD:-true}
# Write dK and dV directly into the gradient of the packed KV projection.
export MUSA_KV_DIRECT_BACKWARD=${MUSA_KV_DIRECT_BACKWARD:-true}
export MUSA_QKV_LAYOUT=${MUSA_QKV_LAYOUT:-true}
export MUSA_MOE_SHARED=${MUSA_MOE_SHARED:-true}
export MUSA_MOE_SWIGLU=${MUSA_MOE_SWIGLU:-true}
export MUSA_MOE_DISPATCH_BACKWARD=${MUSA_MOE_DISPATCH_BACKWARD:-true}
export MUSA_MOE_DIRECT_OUTPUT=${MUSA_MOE_DIRECT_OUTPUT:-true}
export MUSA_CHUNKED_CE=${MUSA_CHUNKED_CE:-true}
export MUSA_LINEAR_CE_CHUNK_SIZE=${MUSA_LINEAR_CE_CHUNK_SIZE:-2560}
export PYTORCH_MUSA_ALLOC_CONF=${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TOKENIZERS_PARALLELISM=false

# The early down reduction shares the CE AllGather stream and registered window.
callbacks=(musa_profiler)
if [[ ${MUSA_CE_ALLGATHER:-1} == 1 ]]; then
    # Use rank-0 barriers to avoid per-peer CE completion stalls on MCCL 2.11.4.
    export MCCL_ACE_COLL_BACKEND=${MCCL_ACE_COLL_BACKEND:-1}
    callbacks+=(musa_ce_allgather)
fi
export MUSA_MOE_AVG=${MUSA_MOE_AVG:-1}
export MUSA_MOE_EARLY_CE=${MUSA_MOE_EARLY_CE:-1}
if [[ $MUSA_MOE_AVG != 0 || $MUSA_MOE_EARLY_CE != 0 ]]; then
    callbacks+=(musa_moe_reduce)
fi
# Set MUSA_ATTN_OFFLOAD=0 to recompute attention instead of caching output and LSE.
if [[ ${MUSA_ATTN_OFFLOAD:-1} == 1 ]]; then
    callbacks+=(musa_attn_offload)
    export MUSA_ATTN_OFFLOAD_LAYERS=${MUSA_ATTN_OFFLOAD_LAYERS-all}
    export MUSA_ATTN_OFFLOAD_BUDGET_GIB=${MUSA_ATTN_OFFLOAD_BUDGET_GIB-24}
    export MUSA_ATTN_OFFLOAD_D2H_DEPTH=${MUSA_ATTN_OFFLOAD_D2H_DEPTH-2}
    export MUSA_ATTN_OFFLOAD_PREFETCH=${MUSA_ATTN_OFFLOAD_PREFETCH-1}
elif [[ $MUSA_ATTN_OFFLOAD != 0 ]]; then
    echo 'MUSA_ATTN_OFFLOAD must be 1 or 0.' >&2
    exit 2
fi

if (( ${#callbacks[@]} > 1 )) && [[ " $* " =~ [[:space:]]--callbacks[=[:space:]] ]]; then
    echo 'Remove the --callbacks override when using MUSA training callbacks.' >&2
    exit 2
fi

topology=(--standalone --nnodes=1 --nproc-per-node=8)
if [[ ${NNODES:-1} != 1 ]]; then
    topology=(
        --nnodes="$NNODES"
        --nproc-per-node=8
        --node-rank="${NODE_RANK:?Set NODE_RANK to the zero-based rank of this node}"
        --master-addr="${MASTER_ADDR:?Set MASTER_ADDR to the rank 0 host}"
        --master-port="${MASTER_PORT:?Set MASTER_PORT to the shared rendezvous port}"
    )
fi

exec "$python" -m torch.distributed.run "${topology[@]}" \
    --module swift.cli.sft \
    --model "$model_dir" \
    --dataset "$dataset" \
    --tuner_type full --deepspeed "$repo/swift/config/zero3_glm47_flash.json" --ddp_backend mccl \
    --torch_dtype bfloat16 --bf16 true --tf32 true --optimizer musa_fused_adamw \
    --attn_impl flash_attention_3 --experts_impl musa_mate --gradient_checkpointing true \
    --callbacks "${callbacks[@]}" \
    --max_length 8202 --per_device_train_batch_size 5 --gradient_accumulation_steps 1 \
    --num_train_epochs 1 --learning_rate 1e-5 \
    --strict true --split_dataset_ratio 0 --logging_steps 1 --save_strategy no \
    --dataloader_num_workers 0 --dataloader_drop_last true --report_to none \
    --output_dir "$output_dir" "$@"
