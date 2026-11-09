"""CPU-only diagnostic arithmetic/instrumentation checks; no asset downloads."""
import copy
import importlib.util
import math
from pathlib import Path

import pytest
import torch
from torch import nn

_PATH = Path(__file__).resolve().parents[1] / "scripts/diagnose_time14.py"
_SPEC = importlib.util.spec_from_file_location("diagnose_time14", _PATH)
diag = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(diag)


class NativeStyleNormalizer(nn.Module):
    """Native formula fixture; tests instrumentation, not vendor replacement."""
    normalize_x = True
    train_only = True
    remove_outliers = False
    in_keys = ["data"]
    out_key = "data"

    def forward(self, payload):
        x = payload["data"]
        context = x[:, :payload["eval_pos"]]
        self.mean = context.mean(1)
        self.std = ((context - self.mean[:, None]).square().sum(1) / (context.shape[1] - 1)).sqrt() + 1e-20
        payload["data"] = ((x - self.mean[:, None]) / self.std[:, None]).clamp(-100, 100)
        return payload


class LaterScale(nn.Module):
    def forward(self, payload):
        payload["data"] = payload["data"] * 2
        return payload


class FakeCore(nn.Module):
    features_per_group = 2

    def __init__(self):
        super().__init__()
        self.x_preprocess = nn.Sequential(NativeStyleNormalizer(), LaterScale())


def test_query_metric_matches_prior_squared_singular_entropy_definition():
    # Two orthogonal centered temporal directions with singular values 3 and 1.
    base = torch.tensor([[1., 1.], [-1., 1.], [1., -1.], [-1., -1.]]) / 2
    q = base * torch.tensor([3., 1.])
    result = diag.query_metrics(q[None])
    assert result["q_pc1_energy_fraction"] == pytest.approx(.9)
    assert result["q_effective_rank_energy"] == pytest.approx(math.exp(-.9*math.log(.9)-.1*math.log(.1)))
    assert result["q_effective_rank_singular"] == pytest.approx(math.exp(-.75*math.log(.75)-.25*math.log(.25)))
    assert result["q_s2_s1"] == pytest.approx(1/3)
    assert result["q_time_rms"] == pytest.approx(math.sqrt(10/8))
    shifted = diag.query_metrics(q + 8)
    assert shifted["q_time_rms"] == pytest.approx(result["q_time_rms"])
    assert shifted["q_total_rms"] > result["q_total_rms"]
    assert shifted["q_time_to_total_ratio"] < result["q_time_to_total_ratio"]


def test_constant_query_convention_and_invalid_inputs():
    result = diag.query_metrics(torch.zeros(5, 3))
    assert all(value == 0 for value in result.values())
    constant = diag.query_metrics(torch.ones(5, 3))
    assert constant["q_total_rms"] == 1
    assert constant["q_effective_rank_energy"] == 0
    with pytest.raises(ValueError):
        diag.query_metrics(torch.full((3, 2), float("nan")))


def test_actual_stage_hook_counts_clipping_before_later_scaling_and_keeps_prefix():
    table = torch.tensor([[[0., 0., 4., 0., 2.], [1., 0., 4., 1., 3.], [2., 0., 4., 2., 4.],
                           [1000., 1., 4., -1000., 5.], [4., 2., 4., 4., 6.]]])
    original = table.clone()
    core = FakeCore()
    probe = diag.NativePreprocessProbe(core)
    try:
        full = probe.run(table, 3)
        metadata = probe.run(table[..., :3], 3)
        assert full["clip_count"] == 4
        assert full["clip_low_count"] == 1
        assert full["clip_high_count"] == 3
        assert full["columns_clipped"] == 3
        assert full["actual_abs_max"] == 100  # LaterScale's 200 is excluded.
        assert full["context_constant_query_changes_columns"] == 1
        assert full["_counts"].tolist() == [1, 2, 0, 1, 0]
        assert torch.equal(full["_counts"][:3], metadata["_counts"])
        assert torch.equal(table, original)
        altered = table.clone()
        altered[:, 3:] += 7
        changed = probe.run(altered, 3)
        assert torch.equal(full["_mean"], changed["_mean"])
        assert torch.equal(full["_std"], changed["_std"])
    finally:
        probe.close()
    assert not core.x_preprocess[0]._forward_hooks
    assert not core.x_preprocess[0]._forward_pre_hooks


def test_probe_rejects_incompatible_native_flags():
    core = FakeCore()
    core.x_preprocess[0].remove_outliers = True
    with pytest.raises(RuntimeError, match="remove_outliers=False"):
        diag.NativePreprocessProbe(core)


def test_snapshot_records_exact_bytes_and_refuses_overwrite(tmp_path):
    source, dest = tmp_path / "active.pt", tmp_path / "snapshots/best.pt"
    source.write_bytes(b"immutable inode version one")
    info = diag.snapshot(source, dest)
    source.write_bytes(b"version two")
    assert dest.read_bytes() == b"immutable inode version one"
    assert info["sha256"] == diag.sha256_file(dest)
    assert info["bytes"] == len(dest.read_bytes())
    with pytest.raises(FileExistsError):
        diag.snapshot(source, dest)


def test_comparison_requires_same_original_256_and_explicit_fresh14():
    new = diag.load_config(Path(__file__).resolve().parents[1] / "configs/experiment/synthetic_full40_continuous_calendar14_lr1e5.yaml")
    legacy = copy.deepcopy(new)
    legacy["module"]["time_feature_mode"] = "running_calendar"
    diag.validate_comparison(legacy, new, {"episodes": [None]*256})
    with pytest.raises(ValueError, match="256"):
        diag.validate_comparison(legacy, new, {"episodes": [None]*255})
    different = copy.deepcopy(new)
    different["run"]["seed"] = 1
    with pytest.raises(ValueError, match="seed0"):
        diag.validate_comparison(legacy, different, {"episodes": [None]*256})
    different = copy.deepcopy(new)
    different["module"]["d_model"] = 128
    with pytest.raises(ValueError, match="Only the time-feature schema"):
        diag.validate_comparison(legacy, different, {"episodes": [None]*256})


def test_real14_frontend_raw_calendar_and_bounds_reject_wrong_zero_one_domain():
    import pandas as pd
    from pfn_ts.data.continuous_calendar import continuous_calendar_features
    from pfn_ts.data.episodes import ForecastInputs
    from pfn_ts.modules.temporal import TemporalFeatureGenerator, FeatureTable
    torch.manual_seed(0)
    dates = pd.date_range("2000-01-30 21:00:00", periods=12, freq="h")
    raw = continuous_calendar_features(dates[:6], dates[6:])[None]
    inputs = ForecastInputs(torch.randn(1, 6, 3), torch.arange(6, dtype=torch.float64)[None],
                            torch.arange(6, 12, dtype=torch.float64)[None], raw[:, :6], raw[:, 6:])
    cfg = {"module": {"time_feature_mode": "continuous_calendar14", "d_model": 8,
                       "n_heads": 2, "n_layers": 1, "features_per_variable": 4,
                       "dropout": 0., "context_std_eps": .001}}
    frontend = TemporalFeatureGenerator(cfg["module"]).eval()
    table, q = diag.features_and_q(frontend, inputs, cfg)
    joined, dim = diag.check_raw_features(table, inputs, "continuous_calendar14")
    assert dim == 14 and joined.shape == (1, 12, 26)
    assert torch.equal(joined[..., :14], raw)
    assert q.shape == (1, 6, 8)
    q.square().mean().backward()
    assert frontend.cross_attention.q.weight.grad is not None
    assert torch.isfinite(frontend.cross_attention.q.weight.grad).all()
    wrong = raw.clone()
    wrong[..., :2] = (wrong[..., :2]+1)/2
    bad_inputs = ForecastInputs(inputs.z_context, inputs.t_context, inputs.t_query, wrong[:, :6], wrong[:, 6:])
    bad_table = FeatureTable(wrong[:, :6], wrong[:, 6:])
    with pytest.raises(AssertionError, match="minima must be exactly -1"):
        diag.check_raw_features(bad_table, bad_inputs, "continuous_calendar14")
