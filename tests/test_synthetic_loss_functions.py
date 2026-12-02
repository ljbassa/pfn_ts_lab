"""Loss definitions and gradients on the actual synthetic training routes."""
from copy import deepcopy

import pytest
import torch

from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic.optimization import full_target_backward, monolithic_full_loss, _loss_sum
from pfn_ts.synthetic.parallel import TargetParallelExecutor


def model(name='normalized_mse', seasonal=False):
    cfg = {'run': {'variant': 'B2', 'device': 'cpu'},
        'module': {'d_model': 8, 'n_heads': 2, 'n_layers': 1, 'dropout': 0.,
                   'features_per_variable': 2, 'periods_hours': [6., 24.],
                   'time_scale_hours': 96., 'context_std_eps': 1e-3},
        'backbone': {'name': 'debug_ridge', 'task_chunk_size': 2, 'checkpoint_tasks': False},
        'policy': {'mode': 'frozen', 'last_n_blocks': 1},
        'training': {'lr': 1e-3, 'loss_name': name},
        'seasonal_residual': {'enabled': seasonal, 'periods_hours': [6.,24.], 'ridge_lambda': .01}}
    return TemporalPFN(cfg).train()


def batch(flat=False):
    rng = torch.Generator().manual_seed(203)
    x = torch.randn(2, 32, 3, generator=rng)
    if flat:
        x.fill_(2.)
    y = torch.randn(2, 7, 3, generator=rng)
    times = torch.arange(39, dtype=torch.float64).expand(2, -1)
    return EpisodeBatch(ForecastInputs(x, times[:, :32], times[:, 32:]), y, torch.arange(2))


def manual(pred, target, name):
    if name == 'normalized_mse':
        return (pred-target).square().mean()
    diff = torch.asinh(pred)-torch.asinh(target)
    return diff.square().mean() if name == 'asinh_mse' else (0.5*diff.abs()).mean()


@pytest.mark.parametrize('name', ['normalized_mse', 'asinh_mse', 'asinh_pinball50'])
@pytest.mark.parametrize('seasonal', [False, True])
def test_whole_target_loss_is_reconstructed_before_transform_and_chunk_gradients(name, seasonal):
    torch.manual_seed(921)
    reference = model(name, seasonal)
    chunked = deepcopy(reference)
    data = batch()
    features, z, stats = reference.make_features(data.inputs)
    labels, baseline = reference.pfn_targets(z, data.inputs)
    pred = reference.predict_normalized(features, labels)
    if baseline is not None:
        pred = pred + baseline
    expected = manual(pred, stats.normalize(data.target), name)
    actual = monolithic_full_loss(reference, data)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    actual.backward()
    result, report = full_target_backward(chunked, data, target_chunk_size=2, loss_divisor=2.)
    torch.testing.assert_close(torch.tensor(result), expected.detach(), rtol=1e-5, atol=1e-6)
    assert report['target_coverage'] == '3/3'
    for left, right in zip(reference.feature_generator.parameters(), chunked.feature_generator.parameters()):
        assert left.grad is not None and right.grad is not None
        torch.testing.assert_close(right.grad, left.grad / 2., rtol=1e-3, atol=2e-5)


@pytest.mark.parametrize('name', ['asinh_mse', 'asinh_pinball50'])
def test_flat_context_and_equal_prediction_produce_finite_gradients(name):
    prediction = torch.tensor([0., 0., -1000.], requires_grad=True)
    truth = torch.tensor([0., 1000., 1000.])
    loss = _loss_sum(prediction, truth, name)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(prediction.grad).all()
    assert prediction.grad[0] == 0
    torch.manual_seed(31)
    net = model(name)
    value, report = full_target_backward(net, batch(flat=True), target_chunk_size=2)
    assert torch.isfinite(torch.tensor(value)) and report['target_coverage'] == '3/3'
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in net.feature_generator.parameters() if p.requires_grad)


@pytest.mark.parametrize('name', ['asinh_mse', 'asinh_pinball50'])
@pytest.mark.parametrize('seasonal', [False, True])
def test_parallel_workers_match_single_device_loss_and_gradients(name, seasonal):
    torch.manual_seed(179)
    single = model(name, seasonal)
    parallel = deepcopy(single)
    data = batch()
    expected, _ = full_target_backward(single, data, target_chunk_size=2, loss_divisor=3.)
    with TargetParallelExecutor(parallel, ['cpu', 'cpu']) as executor:
        actual, report = executor.backward(data, target_chunk_size=2, loss_divisor=3.)
    assert actual == expected
    assert report['objective'] == name
    for left, right in zip(single.feature_generator.parameters(), parallel.feature_generator.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)


def test_invalid_training_loss_rejected():
    with pytest.raises(ValueError, match='training.loss_name'):
        full_target_backward(model('typo'), batch(), target_chunk_size=2)
