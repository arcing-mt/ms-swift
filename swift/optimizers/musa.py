# Copyright (c) ModelScope Contributors. All rights reserved.
from swift.utils import get_logger
from .base import OptimizerCallback


class MusaFusedAdamWCallback(OptimizerCallback):

    def create_optimizer(self, model=None):
        from torch_musa.optim import FusedAdamW

        trainer = self.trainer
        if trainer.optimizer is not None:
            return trainer.optimizer
        model = trainer.model if model is None else model
        args = self.args
        decay_names = set(trainer.get_decay_parameter_names(model))
        groups = [
            {
                'params': [p for n, p in model.named_parameters() if p.requires_grad and n in decay_names],
                'weight_decay': args.weight_decay,
            },
            {
                'params': [p for n, p in model.named_parameters() if p.requires_grad and n not in decay_names],
                'weight_decay': 0.0,
            },
        ]
        get_logger().info('Using torch_musa.optim.FusedAdamW.')
        return FusedAdamW(
            groups, lr=args.learning_rate, betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_epsilon)
