"""CPU gradient references for selectable feature/prediction-module training."""
from copy import deepcopy

import pytest
import torch
from torch import nn

from pfn_ts.backbones.base import MultiOutputBackbone
from pfn_ts.engine.repro import state_digest
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic.optimization import (
    audit_target_chunk_invariance,
    full_target_backward,
    monolithic_full_loss,
    profile_full_update,
)

from test_fresh_optimization import DebugAllFeatureBackbone, model_config, synthetic_batch


class DebugVectorBackbone(MultiOutputBackbone):
    debug_only = True

    def __init__(self, *, query_only=False):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.unused_head = nn.Linear(1, 1)  # Like a native PFN's classification head.
        self.query_only = query_only

    def forward(self, xc, yc, xq):
        query = xq.square().mean(-1)
        if not self.query_only:
            query = query + 0.1 * xc.square().mean((1, 2))[:, None]
        return query[..., None] * self.scale + yc[:, -1:, :]


def adaptation_model(*, multi_output, train_features, train_backend, query_only=False):
    cfg = model_config()
    cfg['policy'].update(feature_mode='trainable' if train_features else 'frozen',
                         mode='full' if train_backend else 'frozen', pfn_lr=1e-3)
    # Build with the existing debug scalar adapter, then replace it with a tiny
    # deterministic contract fixture; real MLP behavior is covered separately.
    model = TemporalPFN(cfg)
    model.backbone = (DebugVectorBackbone(query_only=query_only)
                      if multi_output else DebugAllFeatureBackbone())
    model.backbone.configure_policy(cfg['policy']['mode'])
    return model.train()


@pytest.mark.parametrize('multi_output', [False, True])
@pytest.mark.parametrize('train_features,train_backend', [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize('chunk', [1, 4])
def test_adaptation_full_target_matches_monolithic_all_gradients_and_update(
        multi_output, train_features, train_backend, chunk):
    torch.manual_seed(172)
    reference = adaptation_model(multi_output=multi_output, train_features=train_features,
                                 train_backend=train_backend)
    actual = deepcopy(reference)
    batch = synthetic_batch(channels=3, batch_size=2, lookback=5, horizon=2)
    frozen_names = [name for name, parameter in reference.named_parameters() if not parameter.requires_grad]
    frozen_before = state_digest(reference, frozen_names)
    expected_loss = monolithic_full_loss(reference, batch)
    (expected_loss / 2.5).backward()
    actual_loss, report = full_target_backward(actual, batch, target_chunk_size=chunk, loss_divisor=2.5)
    torch.testing.assert_close(torch.tensor(actual_loss), expected_loss.detach(), atol=2e-6, rtol=2e-6)
    assert report['target_elements'] == 12 and report['target_coverage'] == '3/3'
    assert report['target_chunking_applied'] is not multi_output
    assert report['output_mode'] == 'multi_output'
    for (name, expected), (actual_name, observed) in zip(reference.named_parameters(), actual.named_parameters()):
        assert name == actual_name
        if expected.grad is None:
            assert observed.grad is None
        else:
            assert observed.grad is not None, name
            torch.testing.assert_close(observed.grad, expected.grad, atol=3e-6, rtol=3e-4)
    for model in (reference, actual):
        optimizer = torch.optim.SGD(model.optimizer_groups(), lr=0.005)
        optimizer.step()
        assert state_digest(model, frozen_names) == frozen_before
    for name, expected in reference.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[name], expected, atol=1e-7, rtol=2e-6)


def test_multi_output_may_ignore_context_feature_table_and_unused_parameters():
    model = adaptation_model(multi_output=True, train_features=True, train_backend=True, query_only=True)
    _, report = full_target_backward(model, synthetic_batch(channels=3), target_chunk_size=1)
    assert report['input_grad_norm']['context'] == 0
    assert report['input_grad_norm']['query'] > 0
    assert not report['backbone_gradients']['unused_head.weight']['present']
    assert model.backbone.scale.grad is not None
    assert any(parameter.grad is not None for parameter in model.feature_generator.parameters())


@pytest.mark.parametrize('multi_output', [False, True])
def test_profile_updates_and_clips_trainable_backend_with_frozen_front(multi_output):
    model = adaptation_model(multi_output=multi_output, train_features=False, train_backend=True)
    before = state_digest(model.feature_generator)
    optimizer = torch.optim.SGD(model.optimizer_groups())
    report = profile_full_update(model, synthetic_batch(channels=3, batch_size=1),
                                 target_chunk_size=2, optimizer=optimizer,
                                 grad_clip=0.01, require_full_profile=False)
    assert report['trainable_state_changed'] and report['backbone_state_changed']
    assert not report['feature_generator_state_changed']
    assert report['frozen_state_unchanged'] and state_digest(model.feature_generator) == before
    gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    norm = torch.sqrt(sum(gradient.square().sum() for gradient in gradients))
    assert float(norm) <= 0.010001
    assert report['gradient_norm_before_clipping'] > 0


def test_multi_output_chunk_audit_explicitly_reports_no_scalar_chunking():
    model = adaptation_model(multi_output=True, train_features=True, train_backend=True)
    rng_before = torch.random.get_rng_state()
    report = audit_target_chunk_invariance(model, synthetic_batch(channels=3).inputs)
    assert report['status'] == 'not_applicable' and report['chunk_sizes'] == []
    assert model.training and torch.equal(rng_before, torch.random.get_rng_state())


def test_fully_frozen_training_is_rejected():
    model = adaptation_model(multi_output=False, train_features=False, train_backend=False)
    with pytest.raises(ValueError, match='trainable'):
        full_target_backward(model, synthetic_batch(channels=3), target_chunk_size=1)
