"""Opt-in witnessed-shift study on immutable GP/LMC trajectories.

This is deliberately a restricted experimental sampling distribution. Oracle
event traces select crops with a past response and a future shift whose cause
is already observed. The SCM, stored GP/LMC background, noise, calendar, and
model inputs remain the existing conditional-v2 implementation. These filters
are not an observed-only identifiability certificate and are never applied to
the broad production prior.
"""
from collections import Counter, OrderedDict
from copy import deepcopy

import numpy as np
import torch

from ..data.episodes import EpisodeBatch, ForecastInputs
from .conditional_events import named_rng
from .conditional_v2 import audit_context, quiet_horizon, strata_weights
from .conditional_v2_corpus import ConditionalV2CorpusBank, QuotaExhausted, _parameters


DEFAULT_NARROW_SHIFT = dict(enabled=True, training_stratum='mixed',
    render_mode='event', past_response_margin=4, max_trajectory_proposals=256,
    clean_relative_tolerance=.02)


def validate_narrow_shift_config(config):
    if not isinstance(config, dict):
        raise ValueError('narrow_shift must be a mapping')
    unknown = set(config)-set(DEFAULT_NARROW_SHIFT)
    if unknown:
        raise ValueError(f'Unknown narrow_shift keys: {sorted(unknown)}')
    cfg = {**DEFAULT_NARROW_SHIFT, **deepcopy(config)}
    if cfg['enabled'] is not True:
        raise ValueError('The narrow-shift bank requires enabled=True')
    if cfg['training_stratum'] not in ('mixed', 'clean'):
        raise ValueError('narrow_shift.training_stratum must be mixed or clean')
    if cfg['render_mode'] not in ('event', 'carrier_only'):
        raise ValueError('narrow_shift.render_mode must be event or carrier_only')
    tolerance = cfg['clean_relative_tolerance']
    if (isinstance(tolerance, (bool, np.bool_)) or not isinstance(tolerance, (int, float))
            or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError('narrow_shift.clean_relative_tolerance must be finite and nonnegative')
    for key in ('past_response_margin', 'max_trajectory_proposals'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'narrow_shift.{key} must be a positive integer')
    return cfg


def witnessed_shift_crop(rendered, system, start, length, horizon, *, margin=4):
    """Return audit and admission using oracle state, with no value rewriting."""
    cut, end = start+length, start+length+horizon
    evidence = audit_context(rendered, system, start, length, horizon)
    events = rendered['state']['events']
    # A response and its cause must both be in context. Leave observations on
    # both sides of the response onset, rather than accepting a last-tick jump.
    witnesses = [e for e in events
        if start <= e['source_onset'] and start+margin <= e['target_onset'] < cut-margin]
    future = [e for e in events if cut <= e['target_onset'] < end]
    unseen = [e for e in future if not start <= e['source_onset'] < cut]
    quiet = quiet_horizon(rendered, system, cut, horizon)
    accepted = bool(witnesses and not evidence['initial_state_ambiguity'] and not unseen)
    if not quiet:
        accepted = bool(accepted and future)
    return dict(accepted=accepted, family='clean' if quiet else 'permanent_shift',
        visible_past_witness_count=len(witnesses), future_onset_count=len(future),
        unseen_future_cause_count=len(unseen),
        future_cause_fully_in_context=bool(future and not unseen),
        initial_state_ambiguity=bool(evidence['initial_state_ambiguity']))


class NarrowWitnessedShiftCorpusBank(ConditionalV2CorpusBank):
    """Restricted 96->96/C7 crop pool, with exact mixed or clean-only training."""
    def __init__(self, *args, narrow_shift, **kwargs):
        self.narrow_shift = validate_narrow_shift_config(narrow_shift)
        super().__init__(*args, **kwargs)
        cfg = self.conditional
        if (cfg['family'] != 'permanent_shift' or not cfg['normal_carrier']
                or 'global_hold' in cfg or cfg['tau_range'][0] < 2
                or cfg['tau_range'][1] > 8 or cfg['delay_range'][0] < 4
                or cfg['delay_range'][1] > 16):
            raise ValueError('Narrow shift requires permanent_shift, normal carrier, '
                             'tau within [2,8], delay within [4,16], no global hold')
        self._narrow_crops = OrderedDict()

    def _admissible_starts(self, rendered, system, trajectory, noise, L, H):
        key = (system.system_id, trajectory, float(noise), L, H)
        if key not in self._narrow_crops:
            pools = dict(clean=[], permanent_shift=[])
            low, high = self.conditional['burnin_steps'], self.length-L-H
            for start in range(low, high+1):
                audit = witnessed_shift_crop(rendered, system, start, L, H,
                    margin=self.narrow_shift['past_response_margin'])
                if audit['accepted']:
                    pools[audit['family']].append(start)
            self._narrow_crops[key] = pools
            while len(self._narrow_crops) > 128:
                self._narrow_crops.popitem(last=False)
        self._narrow_crops.move_to_end(key)
        return self._narrow_crops[key]

    def _select_episode(self, ref, L, H, noise):
        if (L, H, len(self._selected(ref))) != (96, 96, 7):
            raise ValueError('The narrow witnessed-shift study is fixed at 96->96/C7')
        cfg = self.conditional
        sampling = ref.get('v2_sampling', cfg['sampling'])
        # Preserve an unfiltered natural-pool diagnostic. Its oracle audit
        # explicitly records whether it meets the restricted admission rule.
        if sampling == 'natural':
            return super()._select_episode(ref, L, H, noise)
        if sampling not in ('stratified', 'explicit'):
            raise ValueError('Unknown narrow-shift sampling mode')
        requested = ref.get('event_family')
        quota_key = ref['family'] if sampling == 'stratified' and requested is None else None
        key = {k:v for k,v in ref.items() if k not in
               ('event_metadata', 'event_stats', 'evaluation_pool')}
        rng = named_rng(cfg['seed'], key, 'narrow_witnessed_shift_episode', L, H)
        if requested is None:
            if self.narrow_shift['training_stratum'] == 'clean':
                requested = 'clean'
            else:
                count = self._event_stats.get('v2_quota_cursor', {}).get(quota_key, 0)
                order = ['clean']*10+['permanent_shift']*10
                quota_rng = named_rng(cfg['seed'], dict(regime=quota_key, cycle=count//20),
                                      'accepted_quota_order')
                requested = str(quota_rng.permutation(order)[count%20])
        if requested not in strata_weights(cfg):
            raise ValueError('Narrow shift accepts only clean or permanent_shift')
        proposals, counts = [], Counter()
        budget = self.narrow_shift['max_trajectory_proposals'] if sampling == 'stratified' else 1
        for attempt in range(budget):
            candidate = deepcopy(ref)
            if sampling == 'stratified':
                sid = int(ref['system_index']) if 'system_index' in ref else int(rng.integers(self.system_count(ref['family'])))
                n = self.family_inventory[ref['family']]['trajectories']
                member = int(rng.integers(min(n, cfg['trajectories_per_system'])))
                candidate.update(system_index=sid,
                    trajectory=(sid*cfg['trajectories_per_system']+member)%n)
            rendered, system = self.rendered_trajectory(candidate, noise)
            if sampling == 'explicit':
                start = int(ref['start'])
                if not cfg['burnin_steps'] <= start <= self.length-L-H:
                    raise ValueError('Explicit crop outside post-burnin trajectory')
                admission = witnessed_shift_crop(rendered, system, start, L, H,
                    margin=self.narrow_shift['past_response_margin'])
                starts = [start] if admission['accepted'] and admission['family'] == requested else []
                available = {admission['family']:len(starts)}
            else:
                pools = self._admissible_starts(rendered, system, candidate['trajectory'], noise, L, H)
                starts = pools[requested]
                available = {name:len(values) for name, values in pools.items()}
            counts.update(available)
            p = _parameters(system)
            p.update(stratum=requested if starts else 'no_admissible_crop',
                admissible_crop_counts=available,
                duration_values=[e['duration'] for e in rendered['state']['events']],
                relative_onsets=[])
            proposals.append(p)
            if not starts:
                continue
            start = int(rng.choice(starts))
            candidate['start'] = start
            p.update(start=start, relative_onsets=[e['target_onset']-(start+L)
                for e in rendered['state']['events']])
            selection = dict(sampling=sampling, quota_key=quota_key,
                requested_stratum=requested, attempts=attempt+1, proposed_parameters=proposals,
                accepted_parameters=deepcopy(p), proposed_strata=dict(counts),
                desired_underlying_family='permanent_shift', regime_preserved=True,
                natural_candidate_strata=dict(counts),
                evidence_filter='narrow_witnessed_shift', oracle_future_selection=True,
                original_scm_and_background_preserved=True)
            return candidate, rendered, system, requested, selection
        raise QuotaExhausted(dict(requested_stratum=requested, regime=ref['family'],
            lookback=L, horizon=H, channels=7, budget=budget,
            proposed_parameters=proposals, proposed_admissible_crops=dict(counts),
            profile='narrow_witnessed_shift', no_fallback=True))

    def episode(self, ref, L, H, noise=0., noise_seed=None):
        batch = super().episode(ref, L, H, noise, noise_seed)
        meta = self.last_event_metadata
        candidate = meta['accepted_crop']
        rendered, system = self.rendered_trajectory(candidate, noise)
        selected = self._selected(ref)
        cut = candidate['start']+L
        increment = rendered['effect'][cut:cut+H]-rendered['effect'][cut-1]
        tolerance = 1e-6*np.asarray(system.reference_scale)
        mask = np.abs(increment[:, selected]) > tolerance[selected]
        admission = witnessed_shift_crop(rendered, system, candidate['start'], L, H,
            margin=self.narrow_shift['past_response_margin'])
        meta['narrow_shift'] = dict(profile='narrow_witnessed_shift',
            family=meta['family'], affected_channels=[selected.index(i) for i in system.affected],
            event_region_mask=mask.tolist(), event_region_shape=[H, len(selected)],
            event_region_definition='future event-effect increment from forecast-cut minus one; excludes historical offset',
            event_region_tolerance='1e-6 times fixed system calibration standard deviation',
            oracle_for_audit_only=True, observation_only_identifiability_verified=False,
            original_scm_and_background_preserved=True, admission=admission,
            training_stratum=self.narrow_shift['training_stratum'],
            training_render_mode=self.narrow_shift['render_mode'])
        if self.narrow_shift['render_mode'] == 'carrier_only':
            # Canonical selected crop and noise stay paired; only the additive
            # event process is removed from this control's context and target.
            start = candidate['start']
            z = (rendered['observed'][start:cut+H]-rendered['effect'][start:cut+H]).astype(np.float32)
            inputs = batch.inputs
            batch = EpisodeBatch(ForecastInputs(torch.from_numpy(z[:L].copy()),
                inputs.t_context, inputs.t_query, inputs.time_features_context,
                inputs.time_features_query), torch.from_numpy(z[L:].copy()), batch.origins)
        return batch
