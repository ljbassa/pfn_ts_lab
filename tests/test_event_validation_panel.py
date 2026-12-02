"""Exercise paired validation manifests and challenge selection semantics."""
from copy import deepcopy
import random

import numpy as np
import pytest
import torch

from pfn_ts.synthetic.corpus import CorpusBank
from pfn_ts.synthetic.event_validation import FixedEventPanel, WEIGHTS
from pfn_ts.synthetic.lengths import LengthFixedValidation
from pfn_ts.synthetic.validation import synthetic_metrics
from test_fresh_corpus import fixture_bank


def test_paired_event_panel_is_immutable_and_rng_isolated(tmp_path):
    source = fixture_bank(tmp_path, 'panel_val', purpose='validation', length=192,
                          channels=20, correlated_count=3, independent_count=61)
    bank = CorpusBank(source.root, allow_smoke=True, events={'enabled': True, 'seed': 910101})
    base = LengthFixedValidation.create(bank, tmp_path/'base.json', [(48, 24), (64, 24)],
                                        num_episodes=2, seed=19, channel_mix=[7, 20])
    before = (random.getstate(), deepcopy(np.random.get_state()), torch.random.get_rng_state().clone())
    a = FixedEventPanel.create(bank, base, tmp_path/'a.json', {'enabled': True, 'seed': 910101})
    b = FixedEventPanel.create(bank, base, tmp_path/'b.json', {'enabled': True, 'seed': 910101})
    assert a.digest == b.digest
    assert len(a.refs) <= 5 * len(base.refs)
    assert set(r['event_family'] for r in a.refs) == set(WEIGHTS)
    assert all('event_metadata' in r and 'event_stats' in r for r in a.refs)
    assert all(r['event_stats']['context_affected'] for r in a.refs if r['event_family'] != 'clean')
    assert any(r['event_attempt'] > 0 for r in a.refs if r['event_family'] != 'clean')
    for x, y in zip(a.batches(), b.batches()):
        assert torch.equal(x.inputs.z_context, y.inputs.z_context)
        assert torch.equal(x.target, y.target)
    assert before[0] == random.getstate()
    after = np.random.get_state()
    assert before[1][0] == after[0] and np.array_equal(before[1][1], after[1])
    assert before[1][2:] == after[2:]
    assert torch.equal(before[2], torch.random.get_rng_state())
    FixedEventPanel.create(bank, base, tmp_path/'a.json', {'enabled': True, 'seed': 910101})
    with pytest.raises(ValueError, match='manifest changed'):
        FixedEventPanel.create(bank, base, tmp_path/'a.json', {'enabled': True, 'seed': 10})


def test_family_scores_use_predeclared_weights_not_sample_counts():
    from pfn_ts.data.episodes import ForecastInputs, EpisodeBatch

    class Predictor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = {'module': {'context_std_eps': 1e-3}}
        def forward(self, inputs):
            return torch.zeros((1, 1, inputs.z_context.shape[-1]))

    class Panel:
        digest = 'fixed'
        def __init__(self):
            self.manifest = {'episodes': [], 'channel_mix': [], 'length_pairs': []}
            self.values = []
            # Deliberately unequal panel counts; selection must not use them as weights.
            for i, family in enumerate(WEIGHTS):
                for _ in range(i + 1):
                    self.manifest['episodes'].append({'family': 'correlated', 'event_family': family})
                    self.values.append(float(i + 1))
        def batches(self, batch_size=1):
            for value in self.values:
                ctx = torch.tensor([[[-1.], [1.]]])
                inputs = ForecastInputs(ctx, torch.tensor([[0., 1.]]), torch.tensor([[2.]]))
                yield EpisodeBatch(inputs, torch.tensor([[[value ** .5]]]), torch.tensor([2]))

    result = synthetic_metrics(Predictor(), Panel(), 'cpu')
    assert result['overall'] == pytest.approx(sum(w * (i + 1) for i, w in enumerate(WEIGHTS.values())))
    assert result['event_weights'] == WEIGHTS
    assert result['episodes'] == 15
