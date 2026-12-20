"""Task schedule, calendar and source-lineage checks for the paired runs."""
from collections import Counter
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pfn_ts.synthetic.benchmark_prior import (
    BenchmarkPlan, active_families, schedule, sources, visible_activity,
)
from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.task_calendar import calendar, prepare_context


def test_task_and_context_stratification():
    tasks = {s: [dict(suite=s, name=str(j), H=j+3, C=1, freq='D') for j in range(n)]
             for s, n in zip(('time', 'gift', 'fev'), (3, 4, 5))}
    draws = list(islice(schedule(tasks), 1200))
    assert all((a['suite'], a['name']) != (b['suite'], b['name']) for a, b in zip(draws, draws[1:]))
    assert Counter(r['suite'] for r in draws) == dict.fromkeys(tasks, 400)
    assert sum(r['L'] == 96 for r in draws) == 1080
    assert {r['L'] for r in draws} == {8, 16, 32, 64, 96}
    for suite, rows in tasks.items():
        selected = [r['name'] for r in draws if r['suite'] == suite]
        for i in range(0, len(selected), len(rows)):
            block = selected[i:i + len(rows)]
            assert len(set(block)) == len(block)
    families = ['shock', 'shift', 'suppression', 'hold', 'global_hold']
    assert Counter(f for u in range(5) for f in active_families(families, u)) == dict.fromkeys(families, 8)


def test_timestamps_and_context_gaps():
    t, f = calendar(dict(suite='gift', L=8, H=900, freq='10S'), np.random.default_rng(1234))
    assert t.shape == (908,) and f.shape == (908, 14)
    torch.testing.assert_close(t, torch.arange(908, dtype=torch.float64) / 360)
    assert torch.isfinite(f).all()
    x = torch.tensor([[torch.nan, torch.nan], [1., torch.nan], [torch.nan, torch.nan]])
    torch.testing.assert_close(prepare_context(x), torch.tensor([[1., 0.]]).repeat(3, 1))
    with pytest.raises(ValueError):
        prepare_context(torch.tensor([[torch.inf]]))


def test_visible_future_shift_and_shared_gp_ids():
    effect = np.zeros((10, 7))
    effect[2:, 3] = 1.
    effect[8:, 3] = 2.
    system = SimpleNamespace(family='permanent_shift', affected=[3])
    args = (dict(effect=effect), system, np.zeros_like(effect))
    assert not visible_activity(*args, [0, 2], .01).any()
    assert np.flatnonzero(visible_activity(*args, [3], .01)).tolist() == [2, 8]
    assert sources([40, 'independent', 76, [18]]) == sources([160, 'independent', 72, [98]])


def test_two_rank_update_and_resume():
    cfg = load_config('configs/conditional_events/episode_parallel_attention.yaml')
    root = Path(cfg['episode_parallel']['benchmark_input'])
    if not (root / 'train.npy').exists():
        pytest.skip('Local benchmark-shaped training inputs unavailable')
    plans = [BenchmarkPlan(root, cfg, rank, lambda rows: rows) for rank in range(2)]
    packed = []
    for left, right in zip(*(p.batches(0) for p in plans), strict=True):
        a, b = left[0].target, right[0].target
        assert a.shape == b.shape and not torch.equal(a, b)
        packed.append([left[1], right[1]])
        for row in left[1] + right[1]:
            task = row['task']
            assert len(set(row['targets'])) == min(8, task['C'])
            assert 0 <= min(row['targets']) <= max(row['targets']) < task['C']
            assert row['start'] + task['L'] + task['H'] <= row['bank_length']
            if row['kind'] != 'raw':
                assert row['start'] >= 320
            if row['kind'] == 'natural':
                assert row['attempt'] == 0
    assert plans[0].check_quota(0, packed) == dict(raw=16, natural=8, active=8)
    p = plans[0]
    state = p.state_dict()
    next_tasks = list(islice(p.stream, 12))
    p.load_state_dict(state, 1)
    assert next_tasks == list(islice(p.stream, 12))
    with pytest.raises(ValueError):
        plans[1].load_state_dict(state, 1)
