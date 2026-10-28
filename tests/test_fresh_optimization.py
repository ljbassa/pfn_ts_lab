"""CPU DEBUG fixtures: these tests do not establish actual LimiX GPU success."""
from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import nn

from pfn_ts.backbones.base import ScalarBackbone, check_contract
from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.engine.repro import state_digest
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic.optimization import (
    audit_target_chunk_invariance,
    full_target_backward,
    monolithic_full_loss,
    profile_full_update,
)


class DebugAllFeatureBackbone(ScalarBackbone):
    """Fast differentiable CPU-only stand-in; no pretrained PFN claim.

    Like the inspected native LimiX, random feature embeddings depend on P and
    feature_seed, never scalar target task batch size.  All P input columns are
    retained, making full160 shape/backward tests inexpensive on CPU.
    """
    debug_only = True

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.feature_seed = 194

    def forward_scalar(self, xc, yc, xq):
        check_contract(xc, yc, xq)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.feature_seed)
            embeddings = torch.randn(xc.shape[-1], device=xc.device)
        context = xc * embeddings
        query = xq * embeddings
        similarity = query @ context.transpose(-1, -2) / xc.shape[-1]
        result = (similarity.softmax(-1) * yc[:, None, :]).sum(-1)
        return result * self.scale + 0.05 * xq.square().mean(-1) + 0.03 * xc.square().mean((1, 2))[:, None]


def model_config(*, dropout=0.0):
    # This config has no data/ETTh CSV key or column schema whatsoever.
    return {
        'run': {'variant': 'B2'},
        'module': {'d_model': 8, 'n_heads': 2, 'n_layers': 1,
                   'dropout': dropout, 'features_per_variable': 4,
                   'periods_hours': [6., 24., 168., 720.], 'time_scale_hours': 96.,
                   'context_std_eps': 1e-3},
        'backbone': {'name': 'debug_ridge', 'task_chunk_size': 5,
                     'checkpoint_tasks': False},
        'policy': {'mode': 'frozen', 'last_n_blocks': 1},
        'training': {'lr': 1e-3},
    }


def debug_model(*, dropout=0.0, ridge=False):
    model = TemporalPFN(model_config(dropout=dropout))
    if not ridge:
        model.backbone = DebugAllFeatureBackbone()
        model.backbone.configure_policy('frozen')
    return model


def synthetic_batch(channels=7, *, batch_size=2, lookback=8, horizon=5):
    rng = torch.Generator().manual_seed(87654 + channels)
    context = torch.randn(batch_size, lookback, channels, generator=rng)
    future = torch.randn(batch_size, horizon, channels, generator=rng)
    times = torch.arange(lookback + horizon, dtype=torch.float64).expand(batch_size, -1)
    return EpisodeBatch(ForecastInputs(context, times[:, :lookback], times[:, lookback:]),
                        future, torch.arange(batch_size))


@pytest.mark.parametrize('chunk', [1, 3, 5, 100])
@pytest.mark.parametrize('dropout', [0.0, 0.2])
def test_monolithic_vjp_loss_every_parameter_gradient_and_one_update(chunk, dropout):
    torch.manual_seed(20)
    reference = debug_model(dropout=dropout).train()
    chunked = deepcopy(reference).train()
    batch = synthetic_batch(channels=7, batch_size=2, horizon=5)
    initial_backbone = state_digest(reference.backbone)
    rng = torch.random.get_rng_state()
    expected = monolithic_full_loss(reference, batch)
    expected.backward()
    after_reference_rng = torch.random.get_rng_state()
    torch.random.set_rng_state(rng)
    actual, report = full_target_backward(chunked, batch, target_chunk_size=chunk)
    torch.testing.assert_close(torch.tensor(actual), expected.detach(), atol=2e-6, rtol=2e-6)
    assert torch.equal(torch.random.get_rng_state(), after_reference_rng)
    assert report['target_tasks'] == 14 and report['target_elements'] == 70
    assert report['feature_count'] == 37 and report['target_coverage'] == '7/7'
    assert report['target_chunks'] == (14 + chunk - 1) // chunk
    assert report['input_grad_norm']['context'] > 0 and report['input_grad_norm']['query'] > 0
    assert report['debug_only']
    for (name_a, parameter_a), (name_b, parameter_b) in zip(
            reference.feature_generator.named_parameters(), chunked.feature_generator.named_parameters()):
        assert name_a == name_b and parameter_a.grad is not None and parameter_b.grad is not None
        torch.testing.assert_close(parameter_b.grad, parameter_a.grad, atol=3e-6, rtol=2e-4)
    optimizer_a = torch.optim.SGD(reference.optimizer_groups(), lr=0.005)
    optimizer_b = torch.optim.SGD(chunked.optimizer_groups(), lr=0.005)
    optimizer_a.step()
    optimizer_b.step()
    for name, state in reference.feature_generator.state_dict().items():
        torch.testing.assert_close(chunked.feature_generator.state_dict()[name], state, atol=1e-7, rtol=2e-6)
    assert state_digest(reference.backbone) == initial_backbone
    assert state_digest(chunked.backbone) == initial_backbone
    assert all(parameter.grad is None for parameter in chunked.backbone.parameters())


def test_actual_debug_ridge_vjp_reference_small_fixture():
    torch.manual_seed(17)
    reference = debug_model(ridge=True)
    chunked = deepcopy(reference)
    batch = synthetic_batch(channels=3, batch_size=1)
    expected = monolithic_full_loss(reference, batch)
    expected.backward()
    actual, _ = full_target_backward(chunked, batch, target_chunk_size=2)
    torch.testing.assert_close(torch.tensor(actual), expected.detach(), atol=1e-5, rtol=1e-4)
    for (_, parameter_a), (_, parameter_b) in zip(
            reference.feature_generator.named_parameters(), chunked.feature_generator.named_parameters()):
        torch.testing.assert_close(parameter_b.grad, parameter_a.grad, atol=2e-4, rtol=1e-3)


def test_microbatch_gradient_accumulation_matches_full_batch_and_exact_last_chunk():
    torch.manual_seed(70)
    reference = debug_model()
    accumulated = deepcopy(reference)
    batch = synthetic_batch(channels=7, batch_size=3)
    expected = monolithic_full_loss(reference, batch)
    expected.backward()
    weighted_losses = 0.0
    # Deliberately unequal microbatches: 2 and 1 episodes.  Neither simple chunk
    # means nor a blind divisor=2 is the correct all-element mean objective.
    for first, last in [(0, 2), (2, 3)]:
        inputs = batch.inputs
        microbatch = EpisodeBatch(ForecastInputs(inputs.z_context[first:last],
                                                 inputs.t_context[first:last], inputs.t_query[first:last]),
                                  batch.target[first:last], batch.origins[first:last])
        loss, _ = full_target_backward(accumulated, microbatch, target_chunk_size=4,
                                       loss_divisor=3 / (last - first))
        weighted_losses += loss * (last - first) / 3
    torch.testing.assert_close(torch.tensor(weighted_losses), expected.detach(), atol=2e-6, rtol=2e-6)
    for (_, parameter_a), (_, parameter_b) in zip(
            reference.feature_generator.named_parameters(), accumulated.feature_generator.named_parameters()):
        torch.testing.assert_close(parameter_b.grad, parameter_a.grad, atol=3e-6, rtol=2e-4)


@pytest.mark.parametrize('channels', [20, 40, 80, 160])
def test_full_profile_keeps_all_features_and_targets_without_real_csv(tmp_path, channels, monkeypatch):
    torch.manual_seed(42)
    model = debug_model()
    batch = synthetic_batch(channels=channels, batch_size=1, lookback=4, horizon=3)
    frozen_digest = state_digest(model.backbone)
    feature_sizes = []
    targets = []
    scalar_forward = model.backbone.forward_scalar
    def collect_task_shape(xc, yc, xq):
        feature_sizes.append(xc.shape[-1])
        targets.append(xc.shape[0])
        return scalar_forward(xc, yc, xq)
    monkeypatch.setattr(model.backbone, 'forward_scalar', collect_task_shape)
    loss, report = full_target_backward(model, batch, target_chunk_size=13)
    assert torch.isfinite(torch.tensor(loss))
    assert set(feature_sizes) == {9 + 4 * channels} and sum(targets) == channels
    assert targets[-1] == channels % 13
    assert report['target_coverage'] == f'{channels}/{channels}' and report['target_elements'] == 3 * channels
    assert report['input_grad_norm']['context'] > 0 and report['input_grad_norm']['query'] > 0
    for component in ['value_embedding', 'time_embedding', 'temporal', 'cross_attention', 'projection']:
        gradients = [p.grad for p in getattr(model.feature_generator, component).parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in gradients)
        assert sum(float(g.norm()) for g in gradients) > 0
    assert state_digest(model.backbone) == frozen_digest
    assert not list(tmp_path.glob('*.csv'))


def test_identical_parameter_state_strict_load_supports_160_7_1_16_channels(tmp_path):
    torch.manual_seed(30)
    model = debug_model().eval()
    path = tmp_path / 'debug_parameter_state.pt'
    torch.save(model.state_dict(), path)
    state = torch.load(path, weights_only=True)
    initial_digest = state_digest(model)
    for channels in [160, 80, 40, 20, 7, 1, 16]:
        restored = debug_model().eval()
        restored.load_state_dict(state, strict=True)
        batch = synthetic_batch(channels, batch_size=1, lookback=4, horizon=3)
        with torch.no_grad():
            prediction = restored(batch.inputs)
            features, _, _ = restored.make_features(batch.inputs)
        assert prediction.shape == (1, 3, channels)
        assert features.x_context.shape == (1, 4, 9 + 4 * channels)
        assert features.x_query.shape == (1, 3, 9 + 4 * channels)
        assert state_digest(restored) == initial_digest


def test_future_truth_only_changes_loss_not_R_X_or_prediction():
    torch.manual_seed(18)
    model = debug_model().eval()
    batch = synthetic_batch(channels=7, batch_size=1)
    changed_truth = EpisodeBatch(batch.inputs, batch.target + 31.0, batch.origins)
    memories = []
    hook = model.feature_generator.temporal.register_forward_hook(lambda _, __, out: memories.append(out.detach().clone()))
    try:
        with torch.no_grad():
            first_features, first_z, first_stats = model.make_features(batch.inputs)
            first_prediction = model(batch.inputs)
            second_features, second_z, second_stats = model.make_features(changed_truth.inputs)
            second_prediction = model(changed_truth.inputs)
    finally:
        hook.remove()
    torch.testing.assert_close(memories[0], memories[2], atol=0, rtol=0)
    torch.testing.assert_close(first_z, second_z, atol=0, rtol=0)
    torch.testing.assert_close(first_stats.mean, second_stats.mean, atol=0, rtol=0)
    torch.testing.assert_close(first_stats.std, second_stats.std, atol=0, rtol=0)
    torch.testing.assert_close(first_features.x_context, second_features.x_context, atol=0, rtol=0)
    torch.testing.assert_close(first_features.x_query, second_features.x_query, atol=0, rtol=0)
    torch.testing.assert_close(first_prediction, second_prediction, atol=0, rtol=0)
    loss_before, _ = full_target_backward(model, batch, target_chunk_size=3)
    model.zero_grad(set_to_none=True)
    loss_after, _ = full_target_backward(model, changed_truth, target_chunk_size=3)
    assert loss_after > loss_before


def test_native_style_feature_rng_chunk_size_invariance_preserves_mode_and_rng():
    torch.manual_seed(60)
    model = debug_model(dropout=0.2).train()
    batch = synthetic_batch(channels=7, batch_size=2)
    before_rng = torch.random.get_rng_state()
    result = audit_target_chunk_invariance(model, batch.inputs, chunk_sizes=[1, 3, 5, 14])
    assert result['status'] == 'passed' and result['debug_only']
    assert result['native_feature_seed'] == 194
    assert model.training and torch.equal(before_rng, torch.random.get_rng_state())


def test_profile_reports_cpu_debug_and_does_not_claim_limix_gpu_success():
    torch.manual_seed(61)
    model = debug_model()
    batch = synthetic_batch(channels=7, batch_size=1)
    optimizer = torch.optim.Adam(model.optimizer_groups())
    report = profile_full_update(model, batch, target_chunk_size=3, optimizer=optimizer,
                                  grad_clip=1.0, require_full_profile=False)
    assert report['completed_optimizer_updates'] == 1 and report['runtime_seconds'] > 0
    assert report['frozen_state_unchanged'] and report['trainable_state_changed']
    assert report['debug_only'] and not report['actual_limix_full160_gpu_update']
    assert report['peak_gpu_allocated_bytes'] is None and report['peak_gpu_reserved_bytes'] is None
    with pytest.raises(ValueError, match='L=96/H=96/C=160'):
        profile_full_update(model, batch, target_chunk_size=3, optimizer=optimizer)


@pytest.mark.parametrize('divisor', [0, -1, float('nan'), float('inf')])
def test_reject_invalid_loss_divisor(divisor):
    with pytest.raises(ValueError, match='loss_divisor'):
        full_target_backward(debug_model(), synthetic_batch(), target_chunk_size=3, loss_divisor=divisor)


def test_accept_trainable_pfn_and_reject_disabled_autograd():
    model = debug_model()
    model.backbone.configure_policy('full')
    _, report = full_target_backward(model, synthetic_batch(), target_chunk_size=3)
    assert model.backbone.scale.grad is not None
    assert not report['backbone_parameter_gradients_absent']
    model.backbone.configure_policy('frozen')
    with torch.no_grad(), pytest.raises(RuntimeError, match='autograd'):
        full_target_backward(model, synthetic_batch(), target_chunk_size=3)


def test_differentiable_observed_values_do_not_reuse_shared_label_graph_per_chunk():
    model = debug_model()
    batch = synthetic_batch(channels=7, batch_size=1)
    batch.inputs.z_context.requires_grad_(True)
    batch.target.requires_grad_(True)
    _, report = full_target_backward(model, batch, target_chunk_size=3)
    assert report['target_coverage'] == '7/7'
    assert batch.inputs.z_context.grad is not None
    assert torch.isfinite(batch.inputs.z_context.grad).all()
    assert batch.target.grad is None  # Future truth is loss data, never an input.


def test_legacy_native_batch_axis_mask_guard_preserves_every_target_with_small_chunks(monkeypatch):
    from pfn_ts.backbones.limix import LimiXBackbone

    model = debug_model()
    # Exercise the native guard on the CPU fixture, without loading real PFN weights.
    # Verify safe chunking covers all160 targets unchanged.
    model.backbone._regression_task_type = 'reg'
    monkeypatch.setattr(model.backbone, 'check_task_batch',
                        LimiXBackbone.check_task_batch.__get__(model.backbone))
    batch = synthetic_batch(channels=160, batch_size=1, lookback=4, horizon=3)
    with pytest.raises(ValueError, match='task-batch axis'):
        full_target_backward(model, batch, target_chunk_size=5)
    with pytest.raises(ValueError, match='task-batch axis'):
        monolithic_full_loss(model, batch)
    _, report = full_target_backward(model, batch, target_chunk_size=4)
    assert report['target_tasks'] == 160 and report['target_coverage'] == '160/160'
    audit = audit_target_chunk_invariance(model, batch.inputs, chunk_sizes=(1, 3, 4))
    assert audit['chunk_sizes'] == [4, 1, 3, 4]
