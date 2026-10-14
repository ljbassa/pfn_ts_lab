"""Exercise both official loader/forward contracts without downloading LimiX."""
import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from pfn_ts.backbones import limix


@pytest.fixture
def isolated_upstream_imports(monkeypatch):
    def upstream_names():
        return [name for name in sys.modules
                if name in ("model", "utils") or name.startswith(("model.", "utils."))]

    for name in upstream_names():
        monkeypatch.delitem(sys.modules, name)
    # import_upstream itself changes sys.path; keep those changes inside this fixture.
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(limix, "install_torch_flash_api", lambda: None)
    try:
        yield
    finally:
        for name in upstream_names():
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


@pytest.mark.parametrize("api", ["legacy", "modern"])
@pytest.mark.parametrize("namespace_model", [False, True], ids=["regular", "namespace"])
def test_upstream_loader_can_be_imported_twice(tmp_path, isolated_upstream_imports,
                                             api, namespace_model):
    root = tmp_path / "upstream"
    model = root / "model"
    model.mkdir(parents=True)
    if not namespace_model:
        (model / "__init__.py").write_text("")
    (model / "transformer.py").write_text("SENTINEL = object()\n")
    loader_dir = root / "utils" if api == "legacy" else model / "v1_0"
    loader_dir.mkdir()
    (loader_dir / "__init__.py").write_text("")
    (loader_dir / "loading.py").write_text("from model.transformer import SENTINEL\n")

    first = limix.import_upstream(root)
    assert (getattr(sys.modules["model"], "__file__", None) is None) == namespace_model
    second = limix.import_upstream(root)

    assert second is first
    assert second.SENTINEL is sys.modules["model.transformer"].SENTINEL


@pytest.mark.parametrize("name", ["model", "utils"])
@pytest.mark.parametrize("kind", ["module", "package", "namespace", "mixed_namespace", "unknown"])
def test_upstream_loader_rejects_conflicting_imports(tmp_path, monkeypatch,
                                                    isolated_upstream_imports, name, kind):
    root = tmp_path / "upstream"
    root.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    if kind == "unknown":
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    else:
        if kind == "module":
            (external / f"{name}.py").write_text("")
        else:
            (external / name).mkdir()
            if kind == "package":
                (external / name / "__init__.py").write_text("")
        monkeypatch.syspath_prepend(str(external))
        if kind == "mixed_namespace":
            (root / name).mkdir()
            monkeypatch.syspath_prepend(str(root))
        importlib.import_module(name)

    with pytest.raises(RuntimeError, match=f"Conflicting module '{name}'"):
        limix.import_upstream(root)


class _RegressionCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.reg_y_decoder = nn.Linear(3, 1)
        self.last_call = None

    def _predict(self, x, y, eval_pos, task_type):
        self.last_call = {
            "x": x.detach().clone(),
            "y": y.detach().clone(),
            "eval_pos": eval_pos,
            "task_type": task_type,
        }
        return self.reg_y_decoder(x[:, eval_pos:] + x[:, :eval_pos].mean(1, keepdim=True))


class _LegacyCore(_RegressionCore):
    def forward(self, x, y, eval_pos, task_type="cls"):
        assert task_type == "reg"
        return self._predict(x, y, eval_pos, task_type)


class _ModernCore(_RegressionCore):
    def forward(self, x, y, eval_pos, task_type="Classification"):
        assert task_type == "Regression"
        return {"reg_output": [self._predict(x, y, eval_pos, task_type)]}


@pytest.fixture(params=["legacy", "modern"])
def official_api(request, tmp_path, monkeypatch):
    api = request.param
    core = (_LegacyCore if api == "legacy" else _ModernCore)()
    config = {"num_buckets": 0, "features_per_group": 2, "dropout": 0.25}
    state_dict = {
        "reg_y_decoder.weight": torch.tensor([[0.25, 0.5, 1.0]]),
        "reg_y_decoder.bias": torch.tensor([0.3]),
    }
    checkpoint = tmp_path / "synthetic.ckpt"
    torch.save({"config": config, "state_dict": state_dict}, checkpoint)
    calls = {}

    def load_model(model_path, mask_prediction=True):
        calls.update(path=model_path, mask_prediction=mask_prediction)
        return core

    def load_from_checkpoint(payload, mask_prediction=True, deterministic=False):
        calls.update(payload=payload, mask_prediction=mask_prediction, deterministic=deterministic)
        return core, payload["config"]

    loader = (SimpleNamespace(load_model=load_model) if api == "legacy" else
              SimpleNamespace(load_from_checkpoint=load_from_checkpoint))
    monkeypatch.setattr(limix, "import_upstream", lambda source: loader)
    return SimpleNamespace(api=api, core=core, config=config, state_dict=state_dict,
                           checkpoint=checkpoint, source=tmp_path / "source", calls=calls)


def test_official_loader_contracts_preserve_weights_and_config(official_api):
    fixture = official_api
    core, config = limix.load_native(fixture.source, fixture.checkpoint)

    assert core is fixture.core
    assert config == {**fixture.config, "device": "cpu", "dtype": torch.float32}
    for key, value in fixture.state_dict.items():
        torch.testing.assert_close(core.state_dict()[key], value)
    assert fixture.calls["mask_prediction"] is False
    if fixture.api == "legacy":
        assert fixture.calls["path"] == str(fixture.checkpoint)
    else:
        assert fixture.calls["deterministic"] is True
        assert fixture.calls["payload"]["config"]["device"] == "cpu"
        assert fixture.calls["payload"]["config"]["dtype"] == torch.float32


@pytest.mark.parametrize("mismatch", ["missing", "unexpected"])
def test_official_loader_still_requires_strict_weights(official_api, mismatch):
    fixture = official_api
    state_dict = dict(fixture.state_dict)
    if mismatch == "missing":
        state_dict.pop("reg_y_decoder.bias")
        message = "Missing key"
    else:
        state_dict["unexpected_weight"] = torch.ones(1)
        message = "Unexpected key"
    torch.save({"config": fixture.config, "state_dict": state_dict}, fixture.checkpoint)

    with pytest.raises(RuntimeError, match=message):
        limix.load_native(fixture.source, fixture.checkpoint)


def test_regression_contract_preserves_gradients_and_masks_query_labels(official_api):
    fixture = official_api
    model = limix.LimiXBackbone({}, source_override=fixture.source,
                               checkpoint_override=fixture.checkpoint)
    model.configure_policy("frozen")
    xc = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3).requires_grad_()
    xq = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3).requires_grad_()
    yc = torch.arange(8, dtype=torch.float32).reshape(2, 4)

    prediction = model(xc, yc, xq)
    expected = fixture.core.reg_y_decoder(xq + xc.mean(1, keepdim=True)).squeeze(-1)
    assert prediction.shape == (2, 2)
    torch.testing.assert_close(prediction, expected)
    context_gradient, query_gradient = torch.autograd.grad(prediction.sum(), [xc, xq])
    weight = fixture.state_dict["reg_y_decoder.weight"]
    torch.testing.assert_close(context_gradient, weight.expand_as(xc) * (2 / 4))
    torch.testing.assert_close(query_gradient, weight.expand_as(xq))
    assert all(parameter.grad is None for parameter in model.parameters())

    call = fixture.core.last_call
    assert call["task_type"] == ("reg" if fixture.api == "legacy" else "Regression")
    assert call["eval_pos"] == 4
    torch.testing.assert_close(call["x"], torch.cat([xc, xq], dim=1))
    torch.testing.assert_close(call["y"][:, :4], yc)
    assert torch.isnan(call["y"][:, 4:]).all()
    with torch.no_grad():
        torch.testing.assert_close(model(xc, yc, xq), prediction)
