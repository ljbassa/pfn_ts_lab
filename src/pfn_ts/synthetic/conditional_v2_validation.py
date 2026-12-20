"""Separate fixed quota and natural panels; structural evidence error groups."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np

from .event_validation import FixedEventPanel
from .conditional_v2 import strata_weights
from ..engine.repro import atomic_json
from .mixed import _select_channels


class FixedConditionalV2Panel(FixedEventPanel):
    FORMAT = 'pfn-ts-conditional-validation-v2'

    @classmethod
    def build_manifest(cls, bank, base, event_config):
        refs = []
        weights = strata_weights(event_config)
        for stratum in [*weights, None]:
            for source in base.manifest['episodes']:
                ref = deepcopy(source)
                ref.update(v2_sampling='natural' if stratum is None else 'stratified',
                           evaluation_pool='natural' if stratum is None else 'stratified')
                if stratum is not None:
                    ref['event_family'] = stratum
                L = int(ref.get('lookback',base.manifest.get('lookback',0)))
                H = int(ref.get('horizon',base.manifest.get('horizon',0)))
                bank.episode(ref,L,H,noise=base.manifest['noise'])
                ref.update(event_metadata=deepcopy(bank.last_event_metadata),
                           event_stats=deepcopy(bank.last_event_stats),
                           evaluation_pool='natural' if stratum is None else 'stratified')
                refs.append(ref)
        manifest = deepcopy(base.manifest)
        manifest.update(format=cls.FORMAT,base_manifest_sha256=base.digest,
            conditional_events=deepcopy(event_config),event_weights=weights,episodes=refs,
            total_num_episodes=len(refs),
            event_panels='post-generation quiet/active strata plus separate unfiltered natural pool; no evidence filter')
        if getattr(bank, 'narrow_shift', {}).get('enabled'):
            manifest['narrow_shift'] = deepcopy(bank.narrow_shift)
            manifest['event_panels'] = ('separate narrow witnessed-shift experiment; '
                'oracle crop admission, clean/active strata plus unfiltered natural diagnostics')
        return manifest

    @classmethod
    def create(cls, bank, base, path, event_config):
        manifest = cls.build_manifest(bank, base, event_config)
        path = Path(path)
        if path.exists():
            if json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
                raise ValueError('Immutable conditional v2 validation manifest changed')
        else:
            atomic_json(path,manifest)
        return cls(bank,path)


class FixedEpisodePriorPanel(FixedConditionalV2Panel):
    FORMAT = 'pfn-ts-episode-prior-validation-v1'

    @classmethod
    def create(cls, bank, base, path, event_config, raw_bank):
        path = Path(path)
        weights = {'raw': .25, 'clean': .25, **{
            name: .10 for name in strata_weights(event_config) if name != 'clean'}}
        if not path.exists():
            manifest = cls.build_manifest(bank, base, event_config)
            raw = [dict(ref, event_family='raw', evaluation_pool='raw') for ref in base.refs]
            manifest['episodes'].extend(raw)
            manifest.update(event_weights=weights, total_num_episodes=len(manifest['episodes']),
                            raw_episodes=len(raw))
            atomic_json(path, manifest)
        panel = cls(bank, path)
        panel.raw_bank = raw_bank
        expected = dict(base_manifest_sha256=base.digest, conditional_events=event_config,
                        event_weights=weights, raw_episodes=len(base.refs),
                        total_num_episodes=(len(weights) + 1) * len(base.refs))
        if (any(panel.manifest.get(key) != value for key, value in expected.items())
                or len(panel.refs) != expected['total_num_episodes'] or raw_bank.digest != bank.digest):
            raise ValueError('Immutable episode-prior validation manifest changed')
        return panel

    def batches(self, batch_size=1):
        if batch_size != 1:
            raise ValueError('Episode-prior validation uses one episode per batch')
        for entry in self.refs:
            ref = {key: value for key, value in entry.items() if key not in ('event_metadata', 'event_stats')}
            bank = self.raw_bank if ref.get('event_family') == 'raw' else self.bank
            batch = bank.batch([ref], ref['lookback'], ref['horizon'], self.manifest['noise'])
            yield _select_channels(batch, [ref['channel_indices']])


class ConditionalV2Diagnostics:
    def __init__(self):
        self.groups, self.counts, self.natural = {}, {}, []

    def add(self,prediction,batch,entry,eps):
        meta, stats = entry['event_metadata'], entry['event_stats']
        audit = meta['episode_audit']
        err = (prediction-batch.target).detach().cpu().numpy()[0].astype(float)
        context = batch.inputs.z_context.detach().cpu().numpy()[0].astype(float)
        scale = np.maximum(context.std(0),eps)
        score = float(np.mean((err/scale)**2))
        pool = entry.get('evaluation_pool','stratified')
        if pool=='natural':
            self.natural.append(score)
        labels = [pool+'/'+meta['family'],pool+'/cause/'+audit['current_cause'],
                  pool+'/mechanism/'+audit['mechanism_evidence']]
        for key in ('initial_state_ambiguity','cold_start','source_visible_onset','source_visible_release',
                    'pending_event_after_horizon','target_release_after_horizon','duration_witness_strong'):
            if audit[key]:
                labels.append(pool+'/'+key)
            self.counts[pool+'/'+key] = self.counts.get(pool+'/'+key,0)+int(audit[key])
        for label in labels:
            g = self.groups.setdefault(label,dict(episodes=0,normalized_mse_sum=0.,raw_squared_error=0.,elements=0))
            g['episodes']+=1; g['normalized_mse_sum']+=score
            g['raw_squared_error']+=float((err**2).sum());g['elements']+=int(err.size)

    def result(self):
        return dict(evidence_counts=self.counts,
            natural_pool=dict(episodes=len(self.natural),normalized_mse=float(np.mean(self.natural)) if self.natural else None),
            description='Oracle structural audits only; arbitrary GP identifiability is unverified. Natural pool is separate from quota-weighted checkpoint selection.',
            groups={k:dict(episodes=v['episodes'],normalized_mse=v['normalized_mse_sum']/v['episodes'],
                           raw_mse=v['raw_squared_error']/v['elements']) for k,v in self.groups.items()})
