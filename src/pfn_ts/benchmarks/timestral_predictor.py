"""Local Timestral point adapter for the shared benchmark protocols."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import numpy as np
import torch

from .predictor import _prepare_history
from pfn_ts.engine.repro import state_digest

class TimestralPointPredictor:
    def __init__(self, checkpoint=None, *, device='cpu', context_length=96, all_missing='reject'):
        checkpoint = checkpoint or os.environ.get('PFN_TS_TIMESTRAL_CHECKPOINT')
        if not checkpoint:
            raise ValueError('Set PFN_TS_TIMESTRAL_CHECKPOINT to a local Timestral snapshot')
        from timestral import TimestralForecaster
        if context_length < 1:
            raise ValueError('context_length must be positive')
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.context_length = int(context_length)
        if all_missing not in ('reject', 'zero'):
            raise ValueError('all_missing must be reject or zero')
        self.all_missing = all_missing
        torch.manual_seed(0)
        np.random.seed(0)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.forecaster = TimestralForecaster.from_pretrained(self.checkpoint, device=device, local_files_only=True)
        self.forecaster.model.eval().requires_grad_(False)
        self._digest = state_digest(self.forecaster.model)
        def sha(path):
            with path.open('rb') as f:
                return hashlib.file_digest(f, 'sha256').hexdigest()
        import timestral
        self.metadata = {
            'model': 'Timestral-209M', 'checkpoint': str(self.checkpoint),
            'checkpoint_revision': self.checkpoint.name,
            'checkpoint_sha256': sha(self.checkpoint / 'model.safetensors'),
            'config_sha256': sha(self.checkpoint / 'config.json'),
            'implementation': str(Path(timestral.__file__).resolve()),
            'implementation_version': timestral.__version__,
            'context_length_max': self.context_length,
            'missing_history': 'last 96; context-only forward fill and backfill leading gaps; all-missing channel policy: ' + all_missing,
            'input_normalization': 'raw values; Timestral native causal patch scaling',
            'point_forecast': 'median', 'symmetric_averaging': True,
            'clip_nonnegative': True, 'future_covariates': False,
            'timestamps_used': False, 'parameter_updates': False, 'seed': 0,
            'device': device, 'torch_version': torch.__version__,
            'adapter_sha256': sha(Path(__file__)),
        }

    def predict(self, history, prediction_length, freq=None, *, timestamps=None, start=None):
        if isinstance(prediction_length, bool) or int(prediction_length) != prediction_length or prediction_length < 1:
            raise ValueError('prediction_length must be a positive integer')
        values = _prepare_history(history, self.context_length, all_missing=self.all_missing)
        with torch.inference_mode():
            result = self.forecaster.forecast(values.T[None], int(prediction_length),
                symmetric_averaging=True, clip_nonnegative=True).median.cpu().numpy()[0].T
        if result.shape != (int(prediction_length), values.shape[1]) or not np.isfinite(result).all():
            raise ValueError('Timestral returned invalid forecast')
        return result

    def verify_unchanged(self):
        if state_digest(self.forecaster.model) != self._digest:
            raise RuntimeError('Timestral parameters or buffers changed')
