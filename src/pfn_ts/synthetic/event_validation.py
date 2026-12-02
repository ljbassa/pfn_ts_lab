"""Fixed, paired clean/event challenge panel for all ablation arms.

All episode references are inherited from the existing fixed validation panel.
The extra event seed is keyed independently by CorpusBank and never advances
the training sampler. Event metadata remains in the manifest, not model input.
"""
from copy import deepcopy
from pathlib import Path
import json

from ..engine.repro import atomic_json, sha256_file


WEIGHTS = {
    'clean': 0.50,
    'transient_shock': 0.15,
    'permanent_shift': 0.10,
    'amplitude_suppression': 0.15,
    'observed_hold': 0.10,
}


class FixedEventPanel:
    """Five forced event families for each existing fixed validation episode."""
    FORMAT = 'pfn-ts-event-validation-v1'

    def __init__(self, bank, path):
        self.bank, self.path = bank, Path(path)
        self.manifest = json.loads(self.path.read_text())
        if self.manifest.get('format') != self.FORMAT or self.manifest['bank_digest'] != bank.digest:
            raise ValueError('Event panel corpus identity changed')
        self.refs = self.manifest['episodes']
        self.digest = sha256_file(self.path)

    @classmethod
    def create(cls, bank, base, path, event_config):
        refs = []
        # The five views have the same base/crop/noise/shape; only the forced
        # event family and its keyed parameters differ.
        for family in WEIGHTS:
            for source in base.manifest['episodes']:
                ref = dict(deepcopy(source), event_family=family)
                L = int(ref.get('lookback', base.manifest.get('lookback', 0)))
                H = int(ref.get('horizon', base.manifest.get('horizon', 0)))
                # No onset can occur before the prefix boundary. Such a window
                # cannot supply an observed-context event and is skipped.
                if family != 'clean' and int(ref['start']) + L <= bank.events['prefix_steps']:
                    continue
                # Condition event panels only on whether an event touches the
                # observed context. Do not select on future release or outcome.
                # Counter-keyed attempts use no sampler/global RNG.
                for attempt in range(10000):
                    if family != 'clean':
                        ref['event_attempt'] = attempt
                    bank.episode(ref, L, H, noise=base.manifest['noise'])
                    if family == 'clean' or bank.last_event_stats['context_affected']:
                        break
                else:
                    raise RuntimeError(f'Could not construct context-affected {family} validation episode')
                ref['event_metadata'] = deepcopy(bank.last_event_metadata)
                ref['event_stats'] = deepcopy(bank.last_event_stats)
                refs.append(ref)
        base_groups = {(int(r.get('lookback', base.manifest.get('lookback', 0))),
                        int(r.get('horizon', base.manifest.get('horizon', 0))),
                        int(r.get('channels', bank.channels))) for r in base.manifest['episodes']}
        for family in WEIGHTS:
            covered = {(int(r.get('lookback', base.manifest.get('lookback', 0))),
                        int(r.get('horizon', base.manifest.get('horizon', 0))),
                        int(r.get('channels', bank.channels))) for r in refs if r['event_family'] == family}
            if covered != base_groups:
                raise ValueError(f'Event panel has no feasible observed-context event for {family}; '
                                 'increase context length or choose other validation references')
        manifest = deepcopy(base.manifest)
        manifest.update(format=cls.FORMAT, base_manifest_sha256=base.digest,
                        event_config=deepcopy(event_config), event_weights=deepcopy(WEIGHTS),
                        event_panels='forced family per paired base reference; non-clean events selected '
                                     'on observed-context exposure only; not a test distribution',
                        episodes=refs, total_num_episodes=len(refs))
        path = Path(path)
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError('Immutable fixed event validation manifest changed')
        else:
            atomic_json(path, manifest)
        return cls(bank, path)

    def batches(self, batch_size=1):
        if batch_size != 1:
            raise ValueError('Event validation uses one potentially variable-shape episode per batch')
        for entry in self.refs:
            ref = {k: v for k, v in entry.items() if k not in ('event_metadata', 'event_stats')}
            L = int(ref.get('lookback', self.manifest.get('lookback', 0)))
            H = int(ref.get('horizon', self.manifest.get('horizon', 0)))
            batch = self.bank.batch([ref], L, H, self.manifest['noise'])
            if 'channel_indices' in ref:
                from .mixed import _select_channels
                batch = _select_channels(batch, [ref['channel_indices']])
            yield batch
