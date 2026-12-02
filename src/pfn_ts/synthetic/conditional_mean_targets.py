"""Opt-in training labels that integrate only future AR innovations.

The sampled calendar prior and all observations stay unchanged. Synthetic
latent parameters are used to construct training labels, never model inputs.
Fixed validation must keep using the canonical sampled calendar bank.
"""
from copy import deepcopy
import hashlib
import json

import numpy as np
import torch

from .calendar_coherent import CalendarCoherentCorpusBank, calendar_harmonics
from .corpus import CorpusBank
from ..data.episodes import EpisodeBatch


KIND = 'calendar_ar_conditional_mean_v1'


def validate_training_target_projection(value):
    if not isinstance(value, dict):
        raise ValueError('training_target_projection must be a mapping')
    unknown = set(value) - {'enabled', 'type'}
    if unknown:
        raise ValueError(f'Unknown training_target_projection keys: {sorted(unknown)}')
    config = {'enabled': False, 'type': KIND, **deepcopy(value)}
    if type(config['enabled']) is not bool:
        raise ValueError('training_target_projection.enabled must be boolean')
    if config['type'] != KIND:
        raise ValueError(f'training_target_projection.type must be {KIND}')
    return config


def validate_projection_compatibility(config):
    """Fail closed when callers build banks without first validating config."""
    projection = validate_training_target_projection(config['training_target_projection'])
    if not projection['enabled']:
        return
    if not (config.get('calendar_coherent') or {}).get('enabled'):
        raise ValueError('Conditional AR mean targets require an enabled calendar_coherent prior')
    validation = config.get('validation') or {}
    if (config.get('conditional_events') is not None
            or (config.get('narrow_shift') or {}).get('enabled')
            or (config.get('events') or {}).get('enabled')
            or (config.get('seasonal_residual') or {}).get('enabled')
            or (validation.get('event_panel') or {}).get('enabled')
            or validation.get('conditional_v2_panel') is not None):
        raise ValueError('Conditional AR mean targets require a separate event-free configuration without seasonal residual')
    if config.get('training', {}).get('loss_name', 'normalized_mse') != 'normalized_mse':
        raise ValueError('Conditional AR mean targets require the unchanged normalized MSE')


class CalendarARConditionalMeanTargetBank(CalendarCoherentCorpusBank):
    """A distinct training-target view over the unchanged calendar prior."""

    def __init__(self, *args, training_target_projection, **kwargs):
        projection = validate_training_target_projection(training_target_projection)
        if not projection['enabled']:
            raise ValueError('Conditional mean target bank requires enabled=True; use the canonical calendar bank when disabled')
        super().__init__(*args, **kwargs)
        if self.manifest['purpose'] != 'train':
            raise ValueError('Conditional mean targets are training-only; validation must retain sampled AR targets')
        self.training_target_projection = projection
        # Canonical parameter/branch/calendar streams depend on base_digest or
        # the already-created CalendarShift. Do not alter any of those keys.
        self.sampled_bank_digest = self.digest
        self.target_projection_fingerprint = hashlib.sha256(json.dumps(
            projection, sort_keys=True).encode()).hexdigest()
        self.digest = hashlib.sha256(json.dumps(dict(
            sampled_bank_sha256=self.sampled_bank_digest,
            training_target_projection=self.target_projection_fingerprint),
            sort_keys=True).encode()).hexdigest()
        self.schema['training_target_projection'] = dict(
            config=deepcopy(projection), fingerprint=self.target_projection_fingerprint,
            sampled_bank_sha256=self.sampled_bank_digest, training_view_sha256=self.digest,
            original_targets_unchanged=True, observed_context_unchanged=True,
            validation_targets='canonical sampled AR; projection forbidden',
            latent_parameters_given_to_model=False)

    def episode(self, ref, L, H, noise=0., noise_seed=None):
        sampled = super().episode(ref, L, H, noise=noise, noise_seed=noise_seed)
        metadata = self.last_calendar_metadata
        metadata['training_target_projection'] = dict(
            type=KIND, fingerprint=self.target_projection_fingerprint,
            applied=metadata['stratum'] == 'augmented', training_only=True,
            latent_parameters_given_to_model=False)
        if metadata['stratum'] == 'original':
            return sampled

        parameters, center, scale, ar = self._trajectory_components(
            ref['family'], int(ref['trajectory']))
        cut = int(ref['start']) + L
        phi = np.asarray(parameters['ar_phi'])
        ar_mean = phi**np.arange(1, H+1)[:, None] * ar[cut-1]
        # Re-render the retained components once in float64 instead of
        # subtracting a latent effect from an already-rounded float32 label.
        # This deterministic base call draws no new/global RNG and uses the
        # exact same source crop, measurement noise and calendar key.
        base = CorpusBank.episode(self, ref, L, H, noise=noise, noise_seed=noise_seed)
        original_future = base.target.numpy().astype(np.float64)
        seasonal = calendar_harmonics(base.inputs.time_features_query.numpy(), parameters)
        trend = base.inputs.t_query.numpy()[:, None]/96*np.asarray(parameters['trend_per_96'])
        target = (center + parameters['background_weight']*(original_future-center)
                  + scale*(seasonal+trend+ar_mean)).astype(np.float32)
        if not np.isfinite(target).all():
            raise FloatingPointError('Conditional mean AR target is nonfinite')
        metadata['training_target_projection'].update(
            context_end_index=cut-1, query_first_index=cut,
            first_future_power=1, horizon=H,
            retained_components='original noisy GP background, center, known calendar and trend')
        return EpisodeBatch(sampled.inputs, torch.from_numpy(target.copy()), sampled.origins)
