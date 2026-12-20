"""Opt-in system-level SCM over the unchanged immutable GP/LMC corpus.

Existing source samplers still choose the regime and L/C schedule. This bank
adds deterministic, bounded post-generation episode stratification within that
regime. Source-sampler exposure describes requests; accepted lineage and crops
are recorded separately. No evidence requirement is an acceptance predicate.
"""
from collections import Counter, OrderedDict
from copy import deepcopy
import hashlib
import json

import numpy as np
import torch

from .corpus import CorpusBank
from .events import validate_event_config
from .conditional_events import named_rng
from .conditional_v2 import (validate_v2_config, draw_system, advance_system,
                             quiet_horizon, audit_context, strata_weights, active_mix,
                             GLOBAL_HOLD_FAMILY)
from ..data.episodes import ForecastInputs, EpisodeBatch
from ..data.continuous_calendar import calendar_phases, assemble14


def _parameters(system):
    m = system.mechanism
    return dict(system_id=system.system_id, family=system.family, tau=m.tau,
        beta=m.beta, delay=m.delay, theta_on=m.theta_on, theta_off=m.theta_off,
        parameter_cell=list(system.parameter_cell), split=system.split)


class QuotaExhausted(ValueError):
    def __init__(self, audit):
        self.audit = audit
        super().__init__('Conditional v2 quota exhausted; no fallback or parameter shortening: '+json.dumps(audit, sort_keys=True))


class ConditionalV2CorpusBank(CorpusBank):
    def __init__(self, *args, conditional_events, **kwargs):
        if (kwargs.pop('events', None) or {}).get('enabled'):
            raise ValueError('Do not stack legacy events on conditional v2')
        super().__init__(*args, events=None, **kwargs)
        self.conditional = validate_v2_config(conditional_events)
        self.events = validate_event_config(dict(enabled=True, seed=self.conditional['seed']))
        self._systems, self._renders = OrderedDict(), OrderedDict()
        self.last_conditional_audit = None

    def _selected(self, ref):
        values = list(ref.get('channel_indices', range(self.channels)))
        if (len(values)<3 or len(set(values))!=len(values)
                or any(type(x) is not int or not 0<=x<self.channels for x in values)):
            raise ValueError('V2 needs >=3 visible channels: driver, sentinel, response')
        return sorted(values)

    def system_count(self, regime):
        cfg = self.conditional
        n = self.family_inventory[regime]['trajectories']
        return max(cfg['minimum_systems_per_regime'],
                   (n+cfg['trajectories_per_system']-1)//cfg['trajectories_per_system'])

    def system(self, ref):
        cfg = self.conditional
        regime = ref['family']
        sid = int(ref.get('system_index', int(ref['trajectory'])//cfg['trajectories_per_system']))
        if not 0<=sid<self.system_count(regime):
            raise ValueError('system_index outside configured finite system bank')
        identity = dict(corpus=self.digest, regime=regime, system_index=sid,
                        selected_channels=self._selected(ref))
        key = json.dumps(identity, sort_keys=True)
        if key not in self._systems:
            n = self.family_inventory[regime]['trajectories']
            canonical = (sid*cfg['trajectories_per_system'])%n
            calibration = self.trajectory(regime, canonical)
            split = cfg['split']
            if split == 'auto':
                split = 'train' if self.manifest['purpose']=='train' else 'holdout'
            self._systems[key] = draw_system(cfg, identity, calibration, identity['selected_channels'], split)
            while len(self._systems)>128:
                self._systems.popitem(last=False)
        self._systems.move_to_end(key)
        return self._systems[key]

    def rendered_trajectory(self, ref, noise=0.):
        if not np.isfinite(noise) or noise<0:
            raise ValueError('Noise must be finite/nonnegative')
        system = self.system(ref)
        trajectory = int(ref['trajectory'])
        noise_seed = ref.get('observation_noise_seed')
        key = (system.system_id, trajectory, float(noise), noise_seed)
        if key not in self._renders:
            base = np.asarray(self.trajectory(ref['family'], trajectory), dtype=np.float64).copy()
            # Upstream GP/LMC samples (including generator white/process terms)
            # stay intact. Existing multiplicative observation perturbation is
            # represented as one additive residual, applied after suppression.
            noise_identity = dict(system_id=system.system_id, trajectory=trajectory)
            if noise_seed is not None:
                noise_identity['noise_seed'] = noise_seed
            rng = named_rng(self.conditional['seed'], noise_identity, 'v2_observation_noise')
            obs_noise = base*rng.normal(0., noise, base.shape) if noise else np.zeros_like(base)
            rendered = advance_system(base, system, obs_noise,
                normal_carrier=self.conditional['normal_carrier'],
                global_hold=self.conditional.get('global_hold'),
                global_hold_identity=trajectory)
            rendered['base_sha256'] = hashlib.sha256(base.tobytes()).hexdigest()
            self._renders[key] = rendered
            while len(self._renders)>16:
                self._renders.popitem(last=False)
        self._renders.move_to_end(key)
        return self._renders[key], system

    def _select_episode(self, ref, L, H, noise, *, excluded_bases=(), excluded_systems=()):
        cfg = self.conditional
        low, high = cfg['burnin_steps'], self.length-L-H
        if high<low:
            raise ValueError(f'V2 requires T >= burnin+L+H ({low+L+H}); no implicit burnin reduction')
        sampling = ref.get('v2_sampling', cfg['sampling'])
        if sampling not in ('natural','stratified','explicit'):
            raise ValueError('Unknown v2 sampling mode')
        # Fixed refs can request a deterministic natural pool or one stratum.
        requested = ref.get('event_family')
        request_key = {k:v for k,v in ref.items() if k not in ('event_metadata','event_stats','evaluation_pool')}
        rng = named_rng(cfg['seed'], request_key, 'v2_episode_quota', L, H)
        quota_key = ref['family'] if sampling == 'stratified' and requested is None else None
        if sampling == 'stratified' and requested is None:
            count = self._event_stats.get('v2_quota_cursor',{}).get(quota_key,0)
            weights = strata_weights(cfg)
            order = [name for name,weight in weights.items() for _ in range(round(20*weight))]
            quota_rng = named_rng(cfg['seed'],dict(regime=quota_key,cycle=count//20),'accepted_quota_order')
            requested = str(quota_rng.permutation(order)[count%20])
        if requested is not None and requested not in strata_weights(cfg):
            raise ValueError('Unknown v2 episode stratum')
        # Clean is sampled over the same underlying family mixture as active.
        mix = active_mix(cfg)
        desired_family = (str(rng.choice(list(mix), p=list(mix.values())))
                          if requested == 'clean' else requested)
        if requested == 'clean' and cfg['family']:
            desired_family = cfg['family']
        proposals, counts = [], Counter()
        budget = cfg['quota_attempts'] if sampling == 'stratified' else 1
        for attempt in range(budget):
            candidate = deepcopy(ref)
            if sampling == 'explicit':
                start = int(ref['start'])
                if not low<=start<=high:
                    raise ValueError('Explicit crop outside post-burnin trajectory')
            else:
                sid = int(ref['system_index']) if 'system_index' in ref else int(rng.integers(self.system_count(ref['family'])))
                n = self.family_inventory[ref['family']]['trajectories']
                member = int(rng.integers(min(n,cfg['trajectories_per_system'])))
                candidate.update(system_index=sid,
                    trajectory=(sid*cfg['trajectories_per_system']+member)%n)
                start = int(rng.integers(low, high+1))
            candidate['start'] = start
            if ((ref['family'], candidate['trajectory']) in excluded_bases
                    or (ref['family'], candidate.get('system_index')) in excluded_systems):
                continue
            rendered, system = self.rendered_trajectory(candidate, noise)
            p = _parameters(system)
            p.update(duration_values=[e['duration'] for e in rendered['state']['events']],
                relative_onsets=[e['target_onset']-(start+L) for e in rendered['state']['events']])
            quiet = quiet_horizon(rendered, system, start+L, H, cfg['shock_quiet_relative_tolerance'])
            stratum = 'clean' if quiet else system.family
            p.update(stratum=stratum, start=start)
            proposals.append(p)
            counts[stratum] += 1
            if sampling != 'stratified' or (stratum==requested and system.family==desired_family):
                return candidate, rendered, system, stratum, dict(
                    sampling=sampling, requested_stratum=requested,
                    quota_key=quota_key,
                    desired_underlying_family=desired_family, attempts=attempt+1,
                    proposed_parameters=proposals, natural_candidate_strata=dict(counts),
                    accepted_parameters=p, regime_preserved=True, evidence_filter=False)
        raise QuotaExhausted(dict(requested_stratum=requested, desired_underlying_family=desired_family,
            regime=ref['family'], lookback=L, horizon=H, channels=len(self._selected(ref)),
            budget=budget, proposed_parameters=proposals, proposed_strata=dict(counts)))

    def episode(self, ref, L, H, noise=0., noise_seed=None, *, excluded_bases=(), excluded_systems=()):
        if excluded_bases or excluded_systems:
            selected_episode = self._select_episode(
                ref, L, H, noise, excluded_bases=excluded_bases, excluded_systems=excluded_systems)
        else:
            selected_episode = self._select_episode(ref, L, H, noise)
        candidate, rendered, system, stratum, selection = selected_episode
        start, b = candidate['start'], candidate['start']+L
        selected = self._selected(ref)
        evidence = audit_context(rendered, system, start,L,H)
        observed = rendered['observed']
        z = observed[start:b+H].astype(np.float32)
        affected = list(system.affected)
        flat = np.ptp(z[:L,affected], axis=0)<=1e-6
        intervals = rendered['state']['events']
        future_onset = any(b<=e['target_onset']<b+H for e in intervals)
        context_onset = any(start<=e['target_onset']<b for e in intervals)
        release = any(b<=e['target_release']<b+H for e in intervals)
        stats = dict(family=stratum, channels=len(selected), event_channels=len(affected),
            no_affected_values=stratum=='clean', context_affected=bool(context_onset or rendered['gate'][start:b].any()),
            active_at_context_end=bool(rendered['gate'][b-1]), release_in_horizon=release,
            persists_to_horizon_end=bool(rendered['gate'][b+H-1]),
            future_only_onset=future_onset and not context_onset,
            full_flat_channels=int(flat.sum()), **evidence)
        trajectory_key = [system.system_id, candidate['trajectory'], noise]
        if 'observation_noise_seed' in ref:
            trajectory_key.append(ref['observation_noise_seed'])
        token = hashlib.sha256(json.dumps(trajectory_key, sort_keys=True).encode()).hexdigest()
        global_hold = system.family == GLOBAL_HOLD_FAMILY
        audit = dict(prior_version='conditional_v2', event_mode='conditional_v2', family=stratum,
            response_family=system.family, channels=affected,
            driver_channels=[] if global_hold else [system.driver],
            sentinel_channels=[] if global_hold else [system.sentinel], system=system.as_dict(),
            base_lineage_id=dict(corpus=self.digest,regime=ref['family'],trajectory=candidate['trajectory']),
            requested_base_lineage_id=deepcopy(ref), accepted_crop=deepcopy(candidate),
            clean_base_sha256=rendered['base_sha256'], trajectory_id=token,
            episode_audit=evidence, selection=selection, events=deepcopy(intervals),
            continuation_state=deepcopy(rendered['state']),
            noise_policy='one base-proportional observation residual after suppression, before exact hold',
            calibration='one canonical base-prefix per system, reused; no per-trajectory/crop scaling',
            center_policy='fixed generator-defined zero level',
            matched_candidate_selection=False, observation_only_probe_verified=False)
        if global_hold:
            audit.update(event_layer='exogenous acquisition hold after observation noise',
                trigger_required=False, all_observed_channels_held=True,
                hold_config=deepcopy(self.conditional['global_hold']),
                latent_process_continues=True, time_and_calendar_continue=True,
                noise_policy='normal carrier plus observation residual; final exact all-channel hold')
        self.last_event_metadata = self.last_conditional_audit = audit
        self.last_event_stats = stats
        self._record_event_stats(stats)
        if selection['quota_key'] is not None:
            cursors = self._event_stats.setdefault('v2_quota_cursor',{})
            key = selection['quota_key']
            cursors[key] = cursors.get(key,0)+1
        counts = self._event_stats['counts']
        for name in ('source_visible_onset','source_visible_release','initial_state_ambiguity',
                     'cold_start','pending_event_after_horizon','target_release_after_horizon'):
            counts['v2_'+name] = counts.get('v2_'+name,0)+int(evidence[name])
        counts['v2_quota_proposals'] = counts.get('v2_quota_proposals',0)+selection['attempts']
        self._sampling_statistics(selection, stats, L, H, ref['family'])
        times = torch.arange(start,b+H,dtype=torch.float64)*self.step_hours
        features = self.time_features[start:b+H]
        if self._calendar_shift is not None:
            key = dict(system_id=system.system_id,trajectory=candidate['trajectory'],start=start,
                       L=L,H=H,noise_seed=ref.get('noise_seed') if noise_seed is None else noise_seed)
            features = calendar_phases(self._calendar_shift.timestamps(times,key))
        if self.time_feature_mode=='continuous_calendar14':
            features = assemble14(features,times[:L],times[L:])
        origin = int(candidate['trajectory'])*(self.length+1)+b
        return EpisodeBatch(ForecastInputs(torch.from_numpy(z[:L].copy()),times[:L],times[L:],
            features[:L].clone(),features[L:].clone()),torch.from_numpy(z[L:].copy()),torch.tensor(origin))

    def _sampling_statistics(self,selection,stats,L,H,regime):
        # _event_stats is already saved/rolled back by the existing runner.
        root = self._event_stats.setdefault('v2_sampling',{})
        key = f'L{L}_H{H}_C{stats["channels"]}/{regime}/{selection["sampling"]}'
        group = root.setdefault(key,dict(proposed={},accepted={},systems={},evidence={}))
        for kind, rows in (('proposed',selection['proposed_parameters']),('accepted',[selection['accepted_parameters']])):
            dest = group[kind]
            for row in rows:
                for name, values in [('tau',[row['tau']]),('beta',[row['beta']]),('delay',[row['delay']]),
                                     ('theta_on',[row['theta_on']]),('theta_off',[row['theta_off']]),
                                     ('duration',row['duration_values']),('onset_relative_to_cut',row['relative_onsets'])]:
                    a = dest.setdefault(name,dict(count=0,sum=0.,sum_squared=0.,min=None,max=None))
                    for v in values:
                        a.update(count=a['count']+1,sum=a['sum']+v,sum_squared=a['sum_squared']+v*v,
                                 min=v if a['min'] is None else min(a['min'],v),max=v if a['max'] is None else max(a['max'],v))
                for name,value in [('stratum',row['stratum']),('underlying_family',row['family']),
                                   ('parameter_cell',str(row['parameter_cell']))]:
                    d = dest.setdefault(name,{})
                    d[value] = d.get(value,0)+1
        sid = selection['accepted_parameters']['system_id']
        group['systems'][sid] = group['systems'].get(sid,0)+1
        for name,value in stats.items():
            if isinstance(value,(bool,np.bool_)):
                group['evidence'][name] = group['evidence'].get(name,0)+int(value)
