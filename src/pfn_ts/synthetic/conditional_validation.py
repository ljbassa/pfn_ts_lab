"""Uniform-crop conditional challenge panels and cutoff-aware forecast errors."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np

from .event_validation import FixedEventPanel, WEIGHTS
from ..engine.repro import atomic_json


class FixedConditionalPanel(FixedEventPanel):
    FORMAT = 'pfn-ts-conditional-validation-v1'

    @classmethod
    def create(cls, bank, base, path, event_config):
        refs = []
        families = [event_config['family']] if event_config.get('family') else list(WEIGHTS)
        for family in families:
            for source in base.manifest['episodes']:
                ref = dict(deepcopy(source), event_family=family)
                L = int(ref.get('lookback', base.manifest.get('lookback', 0)))
                H = int(ref.get('horizon', base.manifest.get('horizon', 0)))
                bank.episode(ref, L, H, noise=base.manifest['noise'])
                ref.update(event_metadata=deepcopy(bank.last_event_metadata),
                           event_stats=deepcopy(bank.last_event_stats))
                refs.append(ref)
        manifest = deepcopy(base.manifest)
        weights = {families[0]: 1.} if len(families) == 1 else dict(WEIGHTS)
        manifest.update(format=cls.FORMAT, base_manifest_sha256=base.digest,
            conditional_events=deepcopy(event_config), event_weights=weights,
            event_panels='forced families, unchanged uniform base crops; no context/future outcome selection',
            episodes=refs, total_num_episodes=len(refs))
        path = Path(path)
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError('Immutable conditional validation manifest changed')
        else:
            atomic_json(path, manifest)
        return cls(bank, path)


class ConditionalDiagnostics:
    """Aggregate element-weighted errors; every row is audit-only evaluation."""
    def __init__(self):
        self.groups = {}
        self.evidence = {}

    def add(self, prediction, batch, entry, eps):
        meta = entry['event_metadata']
        audit = meta['episode_audit']
        error = (prediction - batch.target).detach().cpu().numpy()[0].astype(np.float64)
        context = batch.inputs.z_context.detach().cpu().numpy()[0].astype(np.float64)
        scale = np.maximum(context.std(0), eps)
        selected = entry.get('channel_indices', list(range(error.shape[-1])))
        affected = np.array([c in meta['channels'] for c in selected])
        future = np.arange(audit['forecast_cut'], audit['forecast_cut']+audit['horizon'])
        onset, release = meta.get('destination_onset'), meta.get('effect_release')
        windows = dict(all=np.ones_like(future, dtype=bool))
        if onset is not None:
            windows['onset_plus_minus_8'] = np.abs(future-onset) <= 8
        if release is not None:
            windows['release_plus_minus_8'] = np.abs(future-release) <= 8
        delay = meta.get('delay_steps', 0)
        source = future-delay
        visible = (source >= audit['crop_start']) & (source < audit['forecast_cut'])
        windows['source_indices_visible'] = visible
        windows['source_indices_not_visible'] = ~visible
        if audit['source_visible_onset']:
            windows['source_visible_onset_episode'] = np.ones_like(future, dtype=bool)
        if audit['source_visible_release']:
            windows['source_visible_release_episode'] = np.ones_like(future, dtype=bool)
        if audit['effect_visible_in_context']:
            windows['response_already_in_context'] = np.ones_like(future, dtype=bool)
        if not audit['effect_visible_in_context'] and not audit['effect_visible_in_future']:
            windows['no_effect_episode'] = np.ones_like(future, dtype=bool)
        for key in ('source_onset_in_context', 'source_release_in_context', 'destination_onset_in_future',
                    'source_visible_onset', 'source_visible_release', 'effect_visible_in_context',
                    'effect_visible_in_future', 'driver_filter_history_covered', 'phase_sibling_visible'):
            self.evidence[key] = self.evidence.get(key, 0) + int(audit[key])
        for name, time_mask in windows.items():
            for targets, channel_mask in (('all_targets', np.ones_like(affected)),
                                           ('affected', affected), ('unaffected', ~affected)):
                values = error[np.ix_(time_mask, channel_mask)]
                if not values.size:
                    continue
                key = f"{meta['family']}/{name}/{targets}"
                sums = self.groups.setdefault(key, dict(elements=0, raw_squared_error=0., raw_absolute_error=0., normalized_squared_error=0.))
                sums['elements'] += int(values.size)
                sums['raw_squared_error'] += float((values**2).sum())
                sums['raw_absolute_error'] += float(np.abs(values).sum())
                sums['normalized_squared_error'] += float(((values/scale[channel_mask])**2).sum())

    def result(self):
        return dict(evidence_counts=self.evidence,
            description='Cutoff-aware element means; source-visible does not imply family/parameter identifiability. '
                        'No event detection head or timing-accuracy claim. Onset/release windows use +/-8 ticks.',
            groups={key: dict(elements=s['elements'], raw_mse=s['raw_squared_error']/s['elements'],
                             raw_mae=s['raw_absolute_error']/s['elements'],
                             context_normalized_mse=s['normalized_squared_error']/s['elements'])
                    for key, s in self.groups.items()})
