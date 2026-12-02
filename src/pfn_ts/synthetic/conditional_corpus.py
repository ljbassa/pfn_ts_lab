"""Separate, crop-consistent experimental adapter over immutable TimePFN banks.

Only a config containing ``conditional_events`` selects this adapter. All three
experimental controls share noise and candidate acceptance; the original
CorpusBank and random-event launcher retain their previous behavior.
"""
from collections import Counter, OrderedDict
from copy import deepcopy
import hashlib
import json

import numpy as np
import torch

from .corpus import CorpusBank
from .conditional_events import (validate_conditional_config, named_rng,
    driver_state, delayed_state, render_event, episode_audit)
from .events import FAMILIES, apply_events, validate_event_config
from ..data.episodes import ForecastInputs, EpisodeBatch
from ..data.continuous_calendar import calendar_phases, assemble14


class ConditionalSamplingError(ValueError):
    def __init__(self, identity, family, rejections):
        self.audit = dict(identity=identity, requested_family=family, rejections=dict(rejections))
        super().__init__('Conditional candidate budget exhausted; no fallback: ' + json.dumps(self.audit, sort_keys=True))


class ConditionalCorpusBank(CorpusBank):
    def __init__(self, *args, conditional_events, **kwargs):
        if (kwargs.pop('events', None) or {}).get('enabled'):
            raise ValueError('Do not combine legacy events.enabled with conditional_events adapter')
        super().__init__(*args, events=None, **kwargs)
        self.conditional = validate_conditional_config(conditional_events)
        # Existing runner bookkeeping, not a second augmentation pass.
        self.events = validate_event_config(dict(enabled=True, seed=self.conditional['seed']))
        self._conditional_cache = OrderedDict()
        self.last_conditional_audit = None

    def _identity(self, ref):
        selected = sorted(ref.get('channel_indices', range(self.channels)))
        if len(selected) < 2 or len(set(selected)) != len(selected) or min(selected) < 0 or max(selected) >= self.channels:
            raise ValueError('Conditional experiments need >=2 distinct visible channels')
        return dict(corpus=self.digest, base_regime=ref['family'],
                    requested_trajectory=int(ref['trajectory']), selected_channels=selected)

    def _noisy_base(self, regime, trajectory, noise):
        base = np.asarray(self.trajectory(regime, trajectory), np.float32).copy()
        if noise:
            key = dict(corpus=self.digest, base_regime=regime, trajectory=int(trajectory), noise=float(noise))
            rng = named_rng(self.conditional['seed'], key, 'full_observation_noise')
            base *= rng.normal(1., noise, size=base.shape).astype(np.float32)
        return base

    def _candidate(self, base, identity, family, base_attempt, proposal):
        cfg = self.conditional
        selected = np.asarray(identity['selected_channels'])
        rng = named_rng(cfg['seed'], identity, 'driver', base_attempt, proposal)
        driver = int(rng.choice(selected))
        direction = int(rng.choice([-1, 1]))
        prefix = base[:cfg['calibration_steps']].astype(np.float64)
        center = np.median(prefix, axis=0)
        scales = np.maximum(prefix.std(0, ddof=0), cfg['scale_floor'])
        driver_center = float(prefix[:, driver].mean())
        u = direction * (base[:, driver].astype(np.float64) - driver_center) / scales[driver]
        r, q = driver_state(u, cfg['ema_beta'], cfg['theta_on'], cfg['theta_off'])
        roots = np.flatnonzero(q & ~np.r_[False, q[:-1]])
        if family == 'clean':
            if len(roots):
                return None, 'clean_has_trigger'
            src = source_release = None
        else:
            if not len(roots):
                return None, 'no_root'
            if len(roots) != 1:
                return None, 'multiple_roots'
            src = int(roots[0])
            if src < cfg['calibration_steps'] + cfg['warmup_steps']:
                return None, 'calibration_or_warmup_root'
            if src + cfg['delay_steps'] >= len(base):
                return None, 'destination_outside_trajectory'
            falls = np.flatnonzero(~q & np.r_[False, q[:-1]])
            source_release = int(falls[0]) if len(falls) else None
            if (source_release is None or source_release + cfg['delay_steps'] >= len(base)) and not cfg['allow_right_censored_release']:
                return None, 'right_censored_release'
        s, rises, falls = delayed_state(q, cfg['delay_steps'])
        affected_rng = named_rng(cfg['seed'], identity, 'affected', base_attempt, proposal)
        groups = cfg['channel_group_probabilities']
        group = str(affected_rng.choice(('single', 'subset', 'all'), p=[groups[k] for k in ('single','subset','all')]))
        eligible = selected[selected != driver]
        # The available sidecars do not expose LMC loadings. Use only prefix
        # correlation as a documented proxy, never claim known latent ancestry.
        centered = prefix - prefix.mean(0)
        norms = np.sqrt((centered * centered).sum(0))
        correlation = (centered[:, driver] @ centered) / np.maximum(norms[driver] * norms, 1e-30)
        related = sorted((int(c) for c in eligible if abs(correlation[c]) >= cfg['sibling_min_abs_correlation']),
                         key=lambda c: (-abs(correlation[c]), c))
        siblings = []
        if cfg['reserve_correlated_sibling'] and group != 'all' and len(eligible) >= 2 and related:
            siblings = [related[0]]
            eligible = eligible[eligible != siblings[0]]
        if group == 'all':
            affected = eligible
        else:
            number = 1 if group == 'single' else max(1, min(len(eligible), int(round(len(selected) * affected_rng.uniform(*cfg['subset_fraction_range'])))))
            ranked = [c for c in related if c in eligible]
            remaining = [int(c) for c in eligible if c not in ranked]
            affected_rng.shuffle(remaining)
            # Select among normal-prefix related channels when available.
            affected = np.asarray((ranked + remaining)[:number], dtype=int)
        if family == 'clean':
            affected = np.array([], dtype=int)
        amplitude = np.zeros(self.channels)
        load = 0.
        if src is not None:
            history = u[max(0, src-cfg['load_window']+1):src+1]
            load = float(np.clip(np.maximum(history-cfg['theta_off'], 0).mean(), 0, cfg['load_cap']))
            amplitude[affected] = direction * scales[affected] * (cfg['amplitude_base_scale'] + cfg['amplitude_load_scale'] * load)
        dst = None if src is None else src + cfg['delay_steps']
        dst_release = (None if source_release is None or source_release + cfg['delay_steps'] >= len(base)
                       else source_release + cfg['delay_steps'])
        audit = dict(prior_version=cfg['version'], clean_mode=cfg['clean_mode'], family=family,
            base_regime=identity['base_regime'], driver_channels=[driver],
            channels=sorted(map(int, affected)), group=group, direction=direction,
            driver_center=driver_center, driver_scale=float(scales[driver]),
            driver_scaling='causal_calibration_prefix', calibration_steps=cfg['calibration_steps'],
            trigger_valid_from=cfg['calibration_steps'] + cfg['warmup_steps'],
            crop_start_range=[0, self.length-1], ema_beta=cfg['ema_beta'],
            theta_on=cfg['theta_on'], theta_off=cfg['theta_off'], delay_steps=cfg['delay_steps'],
            source_onset=src, source_release=source_release,
            destination_onset=dst, destination_release=dst_release,
            number_of_root_events=int(len(roots)),
            effect_has_finite_release=family in ('amplitude_suppression','observed_hold') and dst_release is not None,
            gate_right_censored=bool(src is not None and dst_release is None),
            effect_release=dst_release if family in ('amplitude_suppression','observed_hold') else None,
            response_parameters=dict(amplitudes=amplitude.tolist(), load=load,
                load_window=cfg['load_window'], load_cap=cfg['load_cap'],
                tau_steps=cfg['tau_steps'], rho=float(np.exp(-1/cfg['tau_steps'])),
                gamma=cfg['suppression_gamma'], center=center.tolist(),
                scale=scales.tolist(), amplitude_policy='signed_observed_load'),
            phase_sibling_channels=siblings,
            normal_relationship=dict(selection='prefix_abs_correlation_proxy',
                regime=identity['base_regime'], known_lmc_loading=False,
                driver_to_affected=[float(correlation[c]) for c in affected],
                phase_sibling_correlation=[float(correlation[c]) for c in siblings],
                independent_target_identity_evidence='unknown' if identity['base_regime']=='independent' else 'partial'),
            background_coupling_enabled=False)
        return (audit, s, amplitude, center), None

    def trajectory_with_events(self, ref, noise=0.):
        cfg = self.conditional
        if not np.isfinite(noise) or noise < 0:
            raise ValueError('Noise must be finite/nonnegative')
        if self.length <= cfg['calibration_steps'] + cfg['warmup_steps'] + cfg['delay_steps']:
            raise ValueError('Trajectory too short for conditional calibration/warmup/delay')
        identity = self._identity(ref)
        forced_family = ref.get('event_family', cfg['family'])
        if forced_family is not None and forced_family not in FAMILIES:
            raise ValueError('Unknown requested event family')
        cache_key = json.dumps([identity, float(noise), forced_family], sort_keys=True)
        if cache_key in self._conditional_cache:
            self._conditional_cache.move_to_end(cache_key)
            return self._conditional_cache[cache_key]
        rng = named_rng(cfg['seed'], identity, 'family')
        family = forced_family or str(rng.choice(FAMILIES, p=[cfg['family_probabilities'][k] for k in FAMILIES]))
        rejections = Counter()
        accepted = None
        for base_attempt in range(cfg['max_base_attempts']):
            trajectory = identity['requested_trajectory']
            if base_attempt:
                retry_rng = named_rng(cfg['seed'], identity, 'base_retry', base_attempt)
                trajectory = int(retry_rng.integers(self.family_inventory[ref['family']]['trajectories']))
            base = self._noisy_base(ref['family'], trajectory, noise)
            if family == 'clean' and cfg['clean_mode'] == 'original_unconditional':
                accepted = (dict(prior_version=cfg['version'], clean_mode=cfg['clean_mode'],
                    family='clean', base_regime=ref['family'], driver_channels=[], channels=[],
                    source_onset=None, source_release=None, destination_onset=None, destination_release=None,
                    number_of_root_events=0, root_state_evaluated=False,
                    effect_has_finite_release=False, phase_sibling_channels=[],
                    background_coupling_enabled=False), np.zeros(self.length, bool), 0., 0.)
                proposal = -1
                break
            for proposal in range(cfg['mechanism_proposals_per_base']):
                accepted, reason = self._candidate(base, identity, family, base_attempt, proposal)
                if accepted is not None:
                    break
                rejections[reason] += 1
            if accepted is not None:
                break
        if accepted is None:
            raise ConditionalSamplingError(identity, family, rejections)
        audit, state, amplitude, center = accepted
        audit.update(event_mode=cfg['event_mode'], requested_family=family,
            base_lineage_id=dict(corpus=self.digest, regime=ref['family'], trajectory=trajectory),
            requested_base_lineage_id=identity, accepted_base_attempt=base_attempt,
            accepted_proposal=proposal, rejection_count=int(sum(rejections.values())),
            rejected_candidates=dict(rejections), candidate_acceptance_reason=(
                'unconditional_clean' if proposal == -1 else 'no_root_clean' if family=='clean' else 'unique_post_warmup_root'),
            mechanism_seed_key=dict(seed=cfg['seed'], identity=identity, base_attempt=base_attempt, proposal=proposal),
            noise_policy='existing_multiplicative_noise_on_full_trajectory_before_event',
            noise_std=float(noise), clean_base_sha256=hashlib.sha256(base.tobytes()).hexdigest(),
            matched_candidate_selection=True)
        mode = cfg['event_mode']
        if mode == 'conditional':
            params = audit.get('response_parameters', {})
            _, observed, _ = render_event(base, family, state, audit['channels'], amplitude=amplitude,
                rho=params.get('rho', .8), gamma=cfg['suppression_gamma'], center=center)
        elif mode == 'off':
            observed = base.copy()
            audit['matched_conditional_plan'] = {k: deepcopy(audit.get(k)) for k in ('source_onset','source_release','destination_onset','destination_release','channels','response_parameters','number_of_root_events')}
            audit.update(family='clean', channels=[], driver_channels=[], source_onset=None,
                source_release=None, destination_onset=None, destination_release=None,
                effect_release=None, phase_sibling_channels=[], response_parameters={},
                number_of_root_events=0, effect_has_finite_release=False, gate_right_censored=False)
        else:
            legacy = validate_event_config(dict(enabled=True, seed=cfg['seed']))
            event_rng = named_rng(cfg['seed'], identity, 'legacy_event')
            selected = np.asarray(identity['selected_channels'])
            values, metadata = apply_events(base[:, selected], legacy, event_rng, forced_family=family)
            observed = base.copy()
            observed[:, selected] = values
            audit['matched_conditional_plan'] = {k: deepcopy(audit.get(k)) for k in ('source_onset','source_release','destination_onset','destination_release','channels','response_parameters','number_of_root_events')}
            audit.update(driver_channels=[], channels=selected[np.asarray(metadata['channels'], dtype=int)].tolist(),
                source_onset=None, source_release=None, destination_onset=metadata.get('start'),
                destination_release=metadata.get('end') if metadata.get('end', self.length) is not None and metadata.get('end', self.length) < self.length else None,
                effect_release=metadata.get('end') if family in ('amplitude_suppression', 'observed_hold') and metadata.get('end', self.length) < self.length else None,
                gate_right_censored=metadata.get('right_censored', False),
                group=metadata.get('group'), response_parameters=deepcopy(metadata),
                effect_has_finite_release=bool(family in ('amplitude_suppression', 'observed_hold') and metadata.get('end', self.length) < self.length),
                number_of_root_events=0,
                legacy_metadata=metadata, phase_sibling_channels=[])
        common_method = deepcopy(cfg)
        common_method.pop('event_mode')
        token = hashlib.sha256(json.dumps([identity, family, audit['base_lineage_id'],
            audit['clean_base_sha256'], common_method], sort_keys=True).encode()).hexdigest()
        audit['trajectory_id'] = token
        observed.flags.writeable = base.flags.writeable = False
        result = observed, base, audit
        self._conditional_cache[cache_key] = result
        while len(self._conditional_cache) > 16:
            self._conditional_cache.popitem(last=False)
        return result

    def episode(self, ref, L, H, noise=0., noise_seed=None):
        start = int(ref['start'])
        if min(L, H) < 1 or not 0 <= start <= self.length-L-H:
            raise ValueError('Episode crop crosses trajectory boundary')
        observed, clean, audit = self.trajectory_with_events(ref, noise)
        selected = self._identity(ref)['selected_channels']
        z = observed[start:start+L+H].copy()
        stats = episode_audit(audit, z[:, selected], clean[start:start+L+H, selected], start, L, H, self.conditional)
        stats['allowed_crop_start_range'] = [0, self.length-L-H]
        audit = deepcopy(audit)
        audit['episode_audit'] = stats
        self.last_event_metadata = self.last_conditional_audit = audit
        self.last_event_stats = stats
        self._record_event_stats(stats)
        counts = self._event_stats['counts']
        for key in ('source_onset_in_context','source_release_in_context','destination_onset_in_future',
                    'source_visible_onset','source_visible_release','effect_visible_in_future'):
            counts['conditional_' + key] = counts.get('conditional_' + key, 0) + int(stats[key])
        for reason, number in audit['rejected_candidates'].items():
            key = 'candidate_rejections_' + reason
            counts[key] = counts.get(key, 0) + number
        key = 'requested_family_' + audit['requested_family']
        counts[key] = counts.get(key, 0) + 1
        counts['base_resampled'] = counts.get('base_resampled', 0) + int(audit['accepted_base_attempt'] > 0)
        times = torch.arange(start, start+L+H, dtype=torch.float64) * self.step_hours
        time_features = self.time_features[start:start+L+H]
        if self._calendar_shift is not None:
            # Preserve the existing calendar shift key policy; audit is never a feature.
            nonce = ref.get('noise_seed') if noise_seed is None else noise_seed
            key = dict(family=ref['family'], trajectory=int(ref['trajectory']), start=start,
                       L=int(L), H=int(H), effective_noise_seed=None if nonce is None else int(nonce))
            time_features = calendar_phases(self._calendar_shift.timestamps(times, key))
        if self.time_feature_mode == 'continuous_calendar14':
            time_features = assemble14(time_features, times[:L], times[L:])
        origin = int(ref['trajectory']) * (self.length+1) + start+L
        return EpisodeBatch(ForecastInputs(torch.from_numpy(z[:L]), times[:L], times[L:],
            time_features[:L].clone(), time_features[L:].clone()),
            torch.from_numpy(z[L:]), torch.tensor(origin))
