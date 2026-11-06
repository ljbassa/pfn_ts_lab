"""RNG restoration when resume changes the number of visible GPUs."""
import random

import numpy as np
import pytest
import torch

from pfn_ts.engine.checkpoints import capture_rng, restore_rng


@pytest.mark.parametrize('saved_count,visible_count', [(4, 2), (2, 2), (2, 4), (4, 0)])
def test_restore_rng_across_device_counts_preserves_available_streams(
        monkeypatch, saved_count, visible_count):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    state = capture_rng()
    state['cuda'] = [torch.Generator().manual_seed(100 + i).get_state()
                     for i in range(saved_count)]
    expected = (torch.rand(3), np.random.random(3), random.random())
    generators = [torch.Generator().manual_seed(200 + i) for i in range(visible_count)]
    untouched = [g.get_state().clone() for g in generators]

    def restore_cuda(states):
        # Like CUDA, indexing a generator that is not visible raises IndexError.
        for index, rng_state in enumerate(states):
            generators[index].set_state(rng_state)

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: visible_count > 0)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: visible_count)
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', restore_cuda)
    restore_rng(state)
    assert torch.equal(torch.rand(3), expected[0])
    np.testing.assert_array_equal(np.random.random(3), expected[1])
    assert random.random() == expected[2]
    for index, generator in enumerate(generators):
        wanted = state['cuda'][index] if index < saved_count else untouched[index]
        assert torch.equal(generator.get_state(), wanted)
