# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import torch
from pathlib import Path
from transformers import TrainerControl, TrainerState
from typing import TYPE_CHECKING, Optional

from swift.utils import get_logger
from .base import TrainerCallback

if TYPE_CHECKING:
    from swift.trainers import Trainer, TrainingArguments

logger = get_logger()


def _enabled(value: str) -> bool:
    return value.lower() in {'1', 'true', 'yes', 'on'}


def _step_from_env(name: str) -> int:
    value = os.environ.get(name)
    if value is None:
        raise ValueError(f'{name} is required when MUSA_PROFILE is enabled.')
    try:
        step = int(value)
    except ValueError as exc:
        raise ValueError(f'{name} must be an integer, got {value!r}.') from exc
    if step < 1:
        raise ValueError(f'{name} must be at least 1, got {step}.')
    return step


def _musa_activity():
    from torch.profiler import ProfilerActivity

    # torch_musa exposes the private-use activity as MUSA in some releases and
    # as PrivateUse1 in others.
    activity = getattr(ProfilerActivity, 'MUSA', None)
    if activity is None:
        activity = getattr(ProfilerActivity, 'PrivateUse1', None)
    if activity is None:
        raise RuntimeError('The installed PyTorch build does not expose a MUSA profiler activity.')
    return activity


class MusaProfilerCallback(TrainerCallback):
    """Export a rank-local CPU and MUSA Chrome trace for an inclusive step range."""

    def __init__(self, args: 'TrainingArguments', trainer: 'Trainer'):
        super().__init__(args, trainer)
        self.enabled = _enabled(os.environ.get('MUSA_PROFILE', '0'))
        self.rank = int(os.environ.get('LOCAL_RANK', '0'))
        self.target_rank = int(os.environ.get('MUSA_PROFILE_RANK', '0'))
        self.start_step: Optional[int] = None
        self.end_step: Optional[int] = None
        self.profiler = None
        self.trace_path: Optional[Path] = None
        self.metadata_path: Optional[Path] = None
        if self.enabled and self.rank == self.target_rank:
            self.start_step = _step_from_env('MUSA_PROFILE_START_STEP')
            self.end_step = _step_from_env('MUSA_PROFILE_END_STEP')
            if self.end_step < self.start_step:
                raise ValueError('MUSA_PROFILE_END_STEP must be at least MUSA_PROFILE_START_STEP.')
            output_dir = Path(os.environ.get('MUSA_PROFILE_DIR', args.output_dir))
            output_dir.mkdir(parents=True, exist_ok=True)
            stem = f'trace-rank{self.rank}-steps{self.start_step}-{self.end_step}'
            self.trace_path = output_dir / f'{stem}.json'
            self.metadata_path = output_dir / f'{stem}.metadata.json'

    def _sync(self) -> None:
        musa = getattr(torch, 'musa', None)
        if musa is not None and musa.is_available():
            musa.synchronize()

    def on_step_begin(self, args: 'TrainingArguments', state: TrainerState, control: TrainerControl, **kwargs):
        if self.start_step is None or self.profiler is not None:
            return
        step = state.global_step + 1
        if step != self.start_step:
            return
        from torch.profiler import ProfilerActivity, profile

        self._sync()
        self.profiler = profile(
            activities=[ProfilerActivity.CPU, _musa_activity()],
            record_shapes=_enabled(os.environ.get('MUSA_PROFILE_RECORD_SHAPES', '0')),
            profile_memory=False,
            with_stack=_enabled(os.environ.get('MUSA_PROFILE_WITH_STACK', '0')),
            with_modules=False,
        )
        self.profiler.start()
        logger.info(f'MUSA profiler started on rank {self.rank} for optimizer steps '
                    f'{self.start_step}..{self.end_step}.')

    def on_step_end(self, args: 'TrainingArguments', state: TrainerState, control: TrainerControl, **kwargs):
        if self.profiler is None or self.end_step is None or state.global_step < self.end_step:
            return
        self._finish(state.global_step)

    def on_train_end(self, args: 'TrainingArguments', state: TrainerState, control: TrainerControl, **kwargs):
        if self.profiler is not None:
            self._finish(state.global_step)

    def _finish(self, completed_step: int) -> None:
        profiler = self.profiler
        self.profiler = None
        self._sync()
        profiler.stop()
        error = None
        try:
            profiler.export_chrome_trace(str(self.trace_path))
        except Exception as exc:
            error = str(exc)
            logger.error(f'Failed to export MUSA profiler trace: {exc}')
        metadata = {
            'rank': self.rank,
            'start_step': self.start_step,
            'end_step': self.end_step,
            'completed_step': completed_step,
            'record_shapes': profiler.record_shapes,
            'with_stack': profiler.with_stack,
            'trace_path': str(self.trace_path) if error is None else None,
            'trace_error': error,
        }
        self.metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        if error is None:
            logger.info(f'Wrote MUSA profiler trace to {self.trace_path}')
