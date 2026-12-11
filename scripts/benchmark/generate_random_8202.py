# Copyright (c) ModelScope Contributors. All rights reserved.
"""Generate the fixed-length GLM-4.7-Flash SFT benchmark dataset."""
import argparse
import json
import os
import random
import re
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
TARGET_LENGTH = 8202


def make_row(user, assistant):
    return {
        'messages': [
            {
                'role': 'user',
                'content': ''.join(user)
            },
            {
                'role': 'assistant',
                'content': ''.join(assistant)
            },
        ]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, default=40, help='Number of dialogues (default: 40).')
    parser.add_argument(
        '--output',
        type=Path,
        default=os.getenv('DATASET') or REPO / 'data/random-8202-seed42.jsonl',
        help='Output JSONL (defaults to the training launcher dataset).')
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error('--num-samples must be positive')

    from swift.model import get_model_processor
    from swift.template import get_template
    model_dir = Path(os.getenv('MODEL_DIR') or REPO.parent / 'models/GLM-4.7-Flash')
    _, processor = get_model_processor(str(model_dir.resolve(strict=True)), load_model=False)
    template = get_template(processor, template_type='glm4_7', loss_scale='default+ignore_empty_think')
    template.set_mode('train')
    vocab = sorted(' ' + token[1:] for token in processor.get_vocab() if re.fullmatch(r'Ġ[A-Za-z]+', token))
    rng = random.Random(42)
    overhead = len(template.encode(make_row([' A'], [' B']))['input_ids']) - 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        pending = Path(tmp) / 'dataset.jsonl'
        with pending.open('w', encoding='utf-8') as f:
            for index in range(args.num_samples):
                user = rng.choices(vocab, k=4096)
                assistant = rng.choices(vocab, k=TARGET_LENGTH - overhead - len(user))
                row = make_row(user, assistant)
                encoded = template.encode(row)
                delta = TARGET_LENGTH - len(encoded['input_ids'])
                if delta:
                    if delta < 0:
                        del assistant[delta:]
                    else:
                        assistant.extend(rng.choices(vocab, k=delta))
                    row = make_row(user, assistant)
                    encoded = template.encode(row)
                if len(encoded['input_ids']) != TARGET_LENGTH or len(encoded['labels']) != TARGET_LENGTH:
                    raise ValueError(f'Sample {index + 1} does not encode to {TARGET_LENGTH} positions.')
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        pending.replace(args.output)
    print(f'{args.output}: {args.num_samples} samples, {TARGET_LENGTH} tokens each')


if __name__ == '__main__':
    main()
