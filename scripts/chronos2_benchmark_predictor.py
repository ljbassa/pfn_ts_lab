"""Chronos-2 official pretrained inference in the shared point protocol."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from importlib.metadata import version

from pfn_ts.benchmarks.predictor import _prepare_history
from pfn_ts.engine.repro import state_digest

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class Chronos2Forecaster:
    def __init__(self, device='cpu', context_length=96, all_missing='zero'):
        checkpoint = os.environ.get('PFN_TS_CHRONOS2_CHECKPOINT')
        if not checkpoint:
            raise ValueError('Set PFN_TS_CHRONOS2_CHECKPOINT to a local Chronos-2 snapshot')
        checkpoint = Path(checkpoint).expanduser().resolve()
        from chronos import Chronos2Pipeline
        if context_length != 96 or all_missing != 'zero':
            raise ValueError('The shared protocol requires context 96 and all-missing zero')
        torch.manual_seed(0)
        np.random.seed(0)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.context_length = context_length
        self.pipeline = Chronos2Pipeline.from_pretrained(str(checkpoint), device_map=device, local_files_only=True)
        self.pipeline.model.eval().requires_grad_(False)
        self._digest = state_digest(self.pipeline.model)
        self.metadata = {
            'model': 'Chronos-2', 'model_id': 'amazon/chronos-2',
            'checkpoint': str(checkpoint), 'checkpoint_revision': checkpoint.name,
            'checkpoint_sha256': sha(checkpoint / 'model.safetensors'),
            'config_sha256': sha(checkpoint / 'config.json'),
            'implementation': 'chronos-forecasting', 'implementation_version': version('chronos-forecasting'),
            'transformers_version': version('transformers'), 'torch_version': torch.__version__,
            'adapter_sha256': sha(Path(__file__)), 'device': device,
            'context_length_max': 96, 'missing_history': 'ffill then bfill within selected context; all-missing channels zero',
            'point_forecast': 'native 0.5 quantile (also returned as mean by official pipeline)',
            'channels': 'joint attention within a series; native GIFT evaluator supplies separate channels',
            'input_normalization': 'native Chronos-2 instance normalization',
            'cross_learning_between_items': False, 'future_covariates': False,
            'timestamps_used': False, 'parameter_updates': False,
            'long_horizon': 'official Chronos-2 pipeline autoregression beyond native prediction limit',
        }

    def predict(self, history, prediction_length, freq=None, *, timestamps=None, start=None):
        if isinstance(prediction_length, bool) or int(prediction_length) != prediction_length or prediction_length < 1:
            raise ValueError('prediction_length must be a positive integer')
        values = _prepare_history(history, self.context_length, all_missing='zero')
        with torch.inference_mode():
            quantiles, _ = self.pipeline.predict_quantiles(
                inputs=[values.T.copy()], prediction_length=int(prediction_length),
                quantile_levels=[0.5], context_length=96, cross_learning=False,
                limit_prediction_length=False,
            )
        result = quantiles[0][..., 0].cpu().numpy().T
        if result.shape != (int(prediction_length), values.shape[1]) or not np.isfinite(result).all():
            raise ValueError(f'Chronos-2 returned invalid forecast: {result.shape}')
        return result

    def verify_unchanged(self):
        if state_digest(self.pipeline.model) != self._digest:
            raise RuntimeError('Chronos-2 state changed during evaluation')
