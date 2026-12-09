#!/usr/bin/env python3
# Copyright (c) ModelScope Contributors. All rights reserved.
"""MFU for full-parameter GLM-4.7-Flash training on this node (fixed-length causal SFT, MTP disabled)."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean

# Reference denominator for this node's benchmark reports.
BF16_PEAK_TFLOPS_PER_GPU = 500
MODEL_CONFIG = Path(os.environ.get('GLM47_MODEL_CONFIG', 'models/GLM-4.7-Flash/config.json'))


def training_flops(config, seq_length, head_rows):
    """Training FLOPs per sample. head_rows is the number of projected logits rows, including shift alignment."""
    if config['model_type'] != 'glm4_moe_lite' or config['hidden_act'] != 'silu':
        raise ValueError('Expected GLM-4.7-Flash with SwiGLU.')
    if not 1 <= head_rows <= seq_length:
        raise ValueError('head_rows must be between 1 and seq_length.')
    hidden = config['hidden_size']
    heads = config['num_attention_heads']
    layers = config['num_hidden_layers']
    dense = config['first_k_dense_replace']
    moe = layers - dense
    q_rank, kv_rank = config['q_lora_rank'], config['kv_lora_rank']
    nope, rope, value = config['qk_nope_head_dim'], config['qk_rope_head_dim'], config['v_head_dim']

    # One forward GEMM costs 2*M*K*N FLOPs. Sum the MLA projection sizes before multiplying by token count.
    q_proj = q_rank * (hidden + heads * (nope + rope))
    kv_proj = hidden * (kv_rank + rope) + kv_rank * heads * (nope + value)
    out_proj = heads * value * hidden
    projections = 2 * seq_length * layers * (q_proj + kv_proj + out_proj)
    active_experts = config['num_experts_per_tok'] + config['n_shared_experts']
    ffn_width = dense * config['intermediate_size'] + moe * active_experts * config['moe_intermediate_size']
    ffn = 6 * seq_length * hidden * ffn_width  # gate, up and down projections

    # QK and AV together. SFT counts the exact causal triangle, Megatron uses S^2/2.
    attention_width = layers * heads * (nope + rope + value)
    head_per_row = 2 * hidden * config['vocab_size']
    router = 2 * seq_length * moe * hidden * config['n_routed_experts']
    mla_norm = 2 * seq_length * layers * (q_rank + kv_rank)  # the two +1 terms in Megatron's MLA formula
    sft = projections + ffn + seq_length * (seq_length + 1) * attention_width + router + head_rows * head_per_row
    megatron = projections + ffn + seq_length**2 * attention_width + mla_norm + seq_length * head_per_row
    # Forward plus weight and input gradients. Activation recomputation is excluded from both numerators.
    return {'sft_effective': 3 * sft, 'megatron': 3 * megatron}


def mfu_metrics(flops_per_sample, step_seconds, global_batch, gpus):
    if not math.isfinite(step_seconds) or step_seconds <= 0 or min(global_batch, gpus) <= 0:
        raise ValueError('Step time, global batch size and GPU count must be positive and finite.')
    result = {}
    for name, flops in flops_per_sample.items():
        total = flops * global_batch / (step_seconds * 1e12)
        per_gpu = total / gpus
        result[name] = {
            'training_flops_per_sample': flops,
            'tflops_per_gpu': per_gpu,
            'total_tflops': total,
            'mfu_pct': 100 * per_gpu / BF16_PEAK_TFLOPS_PER_GPU,
        }
    return result


def swift_step_seconds(path, first, last):
    # Trainer's train_speed(s/it) is cumulative from the start of the run. Ignore final summary/eval rows.
    elapsed = {0: 0.0}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if 'loss' in row:
            step = int(row['global_step/max_steps'].split('/')[0])
            if step <= next(reversed(elapsed)):
                raise ValueError(f'Duplicate or out-of-order training step in {path}: {step}')
            elapsed[step] = step * row['train_speed(s/it)']
    if 1 not in elapsed or first - 1 not in elapsed or last not in elapsed:
        raise ValueError('A fresh Swift log with step 1 and both window endpoints is required.')
    return (elapsed[last] - elapsed[first - 1]) / (last - first + 1)


def rank_step_seconds(folder, first, last, gpus):
    prefix = 'time' if (folder / 'time-0.jsonl').is_file() else 'rank'
    expected = {folder / f'{prefix}-{rank}.jsonl' for rank in range(gpus)}
    if set(folder.glob(f'{prefix}-*.jsonl')) != expected:
        raise ValueError(f'Timer files in {folder} do not match --gpus {gpus}.')
    by_rank = []
    for rank in range(gpus):
        path = folder / f'{prefix}-{rank}.jsonl'
        times = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            step, seconds = row['step'], row['seconds']
            if step in times or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f'Invalid timer in {path} at step {step}')
            times[step] = seconds
        if any(step not in times for step in range(first, last + 1)):
            raise ValueError(f'Incomplete timing window in {path}')
        by_rank.append(times)
    return mean(max(times[step] for times in by_rank) for step in range(first, last + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--global-batch', required=True, type=int, help='Samples per optimizer update across all GPUs.')
    parser.add_argument('--gpus', type=int, default=8)
    parser.add_argument('--config', type=Path, default=MODEL_CONFIG, help='HF model config.json (unpadded GLM vocab).')
    parser.add_argument('--seq-length', type=int, default=8202)
    parser.add_argument(
        '--head-rows', type=int, help='SFT LM-head rows per sample (default 4101 for the 8202 dataset).')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--step-seconds', type=float, help='Measured mean optimizer step time.')
    source.add_argument('--swift-log', type=Path, help='Fresh rank-0 ms-swift logging.jsonl.')
    source.add_argument('--rank-timers', type=Path, help='Directory of time-RANK.jsonl or rank-RANK.jsonl step timers.')
    parser.add_argument('--steps', nargs=2, type=int, metavar=('FIRST', 'LAST'), help='Inclusive timing window.')
    args = parser.parse_args()
    if args.head_rows is None:
        if args.seq_length != 8202:
            parser.error('Specify --head-rows for a different sequence length.')
        args.head_rows = 4101
    if args.global_batch < 1 or args.gpus < 1:
        parser.error('--global-batch and --gpus must be positive.')
    if args.step_seconds is None and args.steps is None:
        parser.error('Supply --steps FIRST LAST to select a timing window.')
    if args.step_seconds is not None and args.steps is not None:
        parser.error('--step-seconds already specifies the mean for the selected window.')
    try:
        seconds = args.step_seconds
        if args.steps:
            first, last = args.steps
            if not 1 <= first <= last:
                raise ValueError('Expected 1 <= FIRST <= LAST.')
            if args.swift_log:
                seconds = swift_step_seconds(args.swift_log, first, last)
            else:
                seconds = rank_step_seconds(args.rank_timers, first, last, args.gpus)
        flops = training_flops(json.loads(args.config.read_text()), args.seq_length, args.head_rows)
        metrics = mfu_metrics(flops, seconds, args.global_batch, args.gpus)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                'peak_bf16_tflops_per_gpu': BF16_PEAK_TFLOPS_PER_GPU,
                'global_batch': args.global_batch,
                'gpus': args.gpus,
                'seq_length': args.seq_length,
                'sft_head_rows': args.head_rows,
                'steps': args.steps,
                'step_seconds': seconds,
                **metrics,
            },
            indent=2))


if __name__ == '__main__':
    main()
