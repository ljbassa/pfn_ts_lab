"""Fixed calendar metadata must not acquire a native zero-variance gradient."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from pfn_ts import model as model_module
from pfn_ts.backbones import limix
from pfn_ts.backbones.debug_ridge import DebugRidgeBackbone
from pfn_ts.data.calendar import synthetic_time_features
from pfn_ts.synthetic import parallel


class _ZeroVarianceCore(nn.Module):
    """Reproduce the native sqrt(var)+epsilon normalization singularity."""

    def __init__(self, width):
        super().__init__()
        self.reg_y_decoder = nn.Linear(width, 1, bias=False)
        with torch.no_grad():
            self.reg_y_decoder.weight.copy_(torch.linspace(0.1, 0.9, width)[None])

    def forward(self, x, y, eval_pos, task_type='cls'):
        context = x[:, :eval_pos]
        mean = context.mean(1, keepdim=True)
        # Adding epsilon after sqrt matches the native undefined derivative.
        std = ((context - mean).square().sum(1, keepdim=True) / (eval_pos - 1)).sqrt() + 1e-20
        normalized = (x - mean) / std
        return self.reg_y_decoder(normalized[:, eval_pos:])


@pytest.fixture
def native_like_adapter(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'fixture.ckpt'
    checkpoint.write_bytes(b'CPU normalization fixture, not pretrained weights')

    def create(count=0, width=23):
        monkeypatch.setattr(limix, 'load_native',
                            lambda *_: (_ZeroVarianceCore(width), {'num_buckets': 0}))
        adapter = limix.LimiXBackbone(
            {'fixed_input_features': count}, source_override=tmp_path,
            checkpoint_override=checkpoint)
        adapter.configure_policy('frozen')
        return adapter

    return create


def _features(frontend=None, time_dim=19):
    times = torch.arange(22, dtype=torch.float32)
    if time_dim == 14:
        import pandas as pd
        from pfn_ts.data.continuous_calendar import continuous_calendar_features
        timestamps = pd.date_range('2000-01-01', periods=22, freq='h')
        calendar = continuous_calendar_features(timestamps[:16], timestamps[16:])[None]
    else:
        calendar = synthetic_time_features(times.double())[None]
    basis = torch.stack([torch.sin(times / 3), torch.cos(times / 5)], -1)[None]
    if frontend is None:
        learned = torch.cat([basis, basis.square()], -1)
    else:
        learned = frontend(basis)
    return torch.cat([calendar, learned], -1)


@pytest.mark.parametrize('time_dim', [14, 19])
def test_constant_calendar_guard_preserves_forward_and_restores_common_x_gradients(native_like_adapter, time_dim):
    unsafe = native_like_adapter(width=time_dim + 4)
    guarded = native_like_adapter(time_dim, width=time_dim + 4)
    values = _features(time_dim=time_dim)
    xc = values[:, :16].clone().requires_grad_(True)
    xq = values[:, 16:].clone().requires_grad_(True)
    labels = torch.zeros(1, 16)
    reference = unsafe.forward_scalar(xc, labels, xq)
    reference.square().mean().backward()
    assert torch.isfinite(reference).all()
    assert not torch.isfinite(xc.grad[..., :time_dim]).all()
    assert torch.isfinite(xc.grad[..., time_dim:]).all()

    guarded_context = values[:, :16].clone().requires_grad_(True)
    guarded_query = values[:, 16:].clone().requires_grad_(True)
    actual = guarded.forward_scalar(guarded_context, labels, guarded_query)
    assert torch.equal(actual, reference)
    actual.square().mean().backward()
    for inputs in (guarded_context, guarded_query):
        assert torch.isfinite(inputs.grad).all()
        assert torch.count_nonzero(inputs.grad[..., :time_dim]) == 0
        assert torch.count_nonzero(inputs.grad[..., time_dim:]) > 0
    assert all(parameter.grad is None for parameter in guarded.parameters())


@pytest.mark.parametrize('time_dim', [14, 19])
def test_guard_preserves_finite_nonzero_frontend_parameter_gradients(native_like_adapter, time_dim):
    adapter = native_like_adapter(time_dim, width=time_dim + 4)
    torch.manual_seed(41)
    frontend = nn.Linear(2, 4, bias=False)
    values = _features(frontend, time_dim=time_dim)
    prediction = adapter.forward_scalar(values[:, :16], torch.zeros(1, 16), values[:, 16:])
    prediction.square().mean().backward()
    assert frontend.weight.grad is not None
    assert torch.isfinite(frontend.weight.grad).all()
    assert torch.count_nonzero(frontend.weight.grad) > 0
    assert all(parameter.grad is None for parameter in adapter.parameters())


def test_legacy_identity_omits_guard_and_guard_identity_records_it(native_like_adapter):
    legacy = native_like_adapter()
    assert 'fixed_input_features' not in legacy.identity()
    guarded = native_like_adapter(19)
    identity = guarded.identity()
    assert identity.pop('fixed_input_features') == 19
    assert identity == legacy.identity()


@pytest.mark.parametrize('count', [-1, True, 1.5, None, '19'])
def test_invalid_fixed_input_count_fails_before_loading_weights(count):
    with pytest.raises(ValueError, match='nonnegative integer'):
        limix.LimiXBackbone({'fixed_input_features': count})


@pytest.mark.parametrize('count', [23, 24])
def test_fixed_input_count_must_leave_a_learned_suffix(native_like_adapter, count):
    adapter = native_like_adapter(count)
    values = _features()
    with pytest.raises(ValueError, match='smaller than the input feature count'):
        adapter.forward_scalar(values[:, :16], torch.zeros(1, 16), values[:, 16:])


@pytest.mark.parametrize('mode,variant,name,expected', [
    ('continuous_calendar14', 'B2', 'limix', 14),
    ('continuous_calendar14', 'B1', 'limix', 14),
    ('continuous_calendar14', 'B0', 'limix', None),
    ('continuous_calendar14', 'B2', 'debug_ridge', None),
    ('running_calendar', 'B2', 'limix', 19),
    ('running_calendar', 'B1', 'limix', 19),
    ('running_calendar', 'B0', 'limix', None),
    ('relative', 'B2', 'limix', None),
    (None, 'B2', 'limix', None),
    ('running_calendar', 'B2', 'debug_ridge', None),
])
def test_model_injects_only_calendar_limix_execution_guard(cfg, monkeypatch, mode, variant, name, expected):
    cfg['module'].pop('time_feature_mode', None)
    if mode is not None:
        cfg['module']['time_feature_mode'] = mode
    cfg['run']['variant'] = variant
    cfg['backbone']['name'] = name
    before = deepcopy(cfg)
    received = []

    def fake_build(backbone_cfg):
        received.append(deepcopy(backbone_cfg))
        return DebugRidgeBackbone()

    monkeypatch.setattr(model_module, 'build_backbone', fake_build)
    model_module.TemporalPFN(cfg)
    assert received[0].get('fixed_input_features') == expected
    assert cfg == before


@pytest.mark.parametrize('count', [0, 14, 19])
def test_target_workers_receive_primary_guard_without_changing_saved_config(cfg, monkeypatch, count):
    model = model_module.TemporalPFN(cfg)
    model.backbone.fixed_input_features = count
    before = deepcopy(cfg)
    received = []

    def pipe():
        return (SimpleNamespace(close=lambda: None), SimpleNamespace(close=lambda: None))

    def process(*, target, args, daemon):
        received.append(args[1])
        return SimpleNamespace(pid=None, start=lambda: None)

    context = SimpleNamespace(Pipe=pipe, Process=process)
    monkeypatch.setattr(parallel.mp, 'get_context', lambda _: context)
    monkeypatch.setattr(parallel.TargetParallelExecutor, '_receive',
                        lambda *args, **kwargs: ('ready', None))
    with parallel.TargetParallelExecutor(model, ['cpu'] * 3):
        assert len(received) == 2
        for worker_config in received:
            if count:
                assert worker_config['fixed_input_features'] == count
            else:
                assert 'fixed_input_features' not in worker_config
    assert cfg == before
