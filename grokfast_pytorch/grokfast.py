from __future__ import annotations
from typing import Callable

from functools import partial

import torch
from torch.optim.optimizer import Optimizer

# functions

def exists(val):
    pass

# tensor helpers

def log(t, eps = 1e-20):
    pass

def entropy(prob):
    pass

def spectral_entropy_reg_loss_hook(optimizer, *args, **kwargs):
    pass

# class

class GrokFastAdamW(Optimizer):
    def __init__(
        self,
        params,
        lr = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay = 0.,
        eps = 1e-8,
        regen_reg_rate = 0.,
        grokfast = True,
        grokfast_alpha = 0.98,
        grokfast_lamb = 2.,
        grokfast_after_step = 0,
        normalize_lr = True,
        add_spectral_entropy_reg = False,
        spectral_entropy_reg_weight = 0.1,
        use_svd_lowrank = False,
        svd_lowrank_kwargs: dict = dict()
    ):
        assert lr > 0.
        assert all([0. <= beta <= 1. for beta in betas])
        assert weight_decay >= 0.
        assert regen_reg_rate >= 0.
        assert eps > 0.
        assert not (weight_decay >0. and regen_reg_rate > 0.), 'weight decay and regenerative regularization cannot be used together'

        # in order for fair comparison
        # reduce the learning rate by a factor of (1 + grokfast_lamb)

        if grokfast and normalize_lr:
            lr /= (1. + grokfast_lamb)

        self._init_lr = lr

        defaults = dict(
            lr = lr,
            betas = betas,
            eps = eps,
            weight_decay = weight_decay,
            regen_reg_rate = regen_reg_rate,
            grokfast = grokfast,
            grokfast_alpha = grokfast_alpha,
            grokfast_lamb = grokfast_lamb,
            grokfast_after_step = grokfast_after_step,
            add_spectral_entropy_reg = add_spectral_entropy_reg,
            spectral_entropy_reg_weight = spectral_entropy_reg_weight,
            use_svd_lowrank = use_svd_lowrank,
            svd_lowrank_kwargs = svd_lowrank_kwargs
        )

        super().__init__(params, defaults)

        # maybe spectral entropy reg
        # https://openreview.net/forum?id=07N9jCfIE4

        if not add_spectral_entropy_reg:
            return

        self.register_step_pre_hook(partial(spectral_entropy_reg_loss_hook, self))

    def turn_on_grokfast(self):
        pass

    def turn_off_grokfast(self):
        pass

    def clear_grokfast_state(self):
        pass

    @torch.no_grad()
    def step(
        self,
        closure: Callable | None = None
    ):

        pass
