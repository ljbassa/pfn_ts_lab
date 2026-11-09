#!/usr/bin/env python3
"""CPU conditioning diagnostic: two saved 19D states versus fresh seed-0 14D.

This is not an accuracy evaluation or an ablation. No forecast/PFN transformer
forward, training, optimizer update, vendor edits, or GPU operation is performed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["PYTHONNOUSERSITE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from pfn_ts.backbones.limix import LimiXBackbone
from pfn_ts.data.episodes import ForecastInputs, EpisodeBatch
from pfn_ts.engine.repro import atomic_json, python_source_digest, sha256_file, state_digest
from pfn_ts.modules.normalization import context_stats
from pfn_ts.modules.temporal import TemporalFeatureGenerator
from pfn_ts.modules.time import time_feature_names
from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.corpus import CorpusBank, FixedValidation

torch.set_num_threads(1)


def snapshot(source, destination):
    """Hash and copy one open inode; atomic replacement of source is harmless."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    h = hashlib.sha256()
    try:
        with source.open("rb") as src, temporary.open("xb") as dst:
            before = os.fstat(src.fileno())
            for block in iter(lambda: src.read(1024 * 1024), b""):
                h.update(block)
                dst.write(block)
            after = os.fstat(src.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Source changed in place during snapshot: {source}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {"source": str(source.resolve()), "snapshot": str(destination.resolve()),
            "sha256": h.hexdigest(), "bytes": after.st_size}


def query_metrics(q):
    """Previous diagnostic definition: future-only, pre-head linear-Q output.

    Energy entropy uses squared singular values of temporally centered Q. A
    second singular-value entropy rank is explicitly named to prevent confusion.
    A wholly constant Q has rank/PC1/second-to-first ratio defined as zero.
    RMS arithmetic stays float32 as in the prior diagnostic; SVD is float64.
    """
    if q.ndim == 3 and q.shape[0] == 1:
        q = q[0]
    if q.ndim != 2 or min(q.shape) < 1 or not torch.isfinite(q).all():
        raise ValueError("Q must be a finite, nonempty [H,D] tensor")
    q = q.detach()
    centered = q - q.mean(0, keepdim=True)
    temporal = float(centered.square().mean().sqrt())
    total = float(q.square().mean().sqrt())
    singular = torch.linalg.svdvals(centered.double())
    energy = singular.square()
    positive = float(energy.sum()) > 0
    p = energy / energy.sum() if positive else torch.zeros_like(energy)
    s = singular / singular.sum() if positive else torch.zeros_like(singular)
    entropy = lambda probabilities: float(torch.exp(-(probabilities * probabilities.clamp_min(1e-300).log()).sum()))
    return {"q_time_rms": temporal, "q_total_rms": total,
            "q_time_to_total_ratio": temporal / total if total else 0.0,
            "q_effective_rank_energy": entropy(p) if positive else 0.0,
            "q_effective_rank_singular": entropy(s) if positive else 0.0,
            "q_pc1_energy_fraction": float(p[0]),
            "q_s2_s1": float(singular[1] / singular[0]) if positive and len(singular) > 1 else 0.0}


class NativePreprocessProbe:
    """Read-only hooks on the *loaded native* normalization module.

    Input padding/grouping mirrors the pinned native transformer.forward. The
    native x_preprocess executes normally. Hooks never replace inputs/outputs.
    Counts refer to the normalization stage, before later valid-feature scaling.
    """
    def __init__(self, core):
        self.core = core
        candidates = [m for m in core.x_preprocess.modules()
                      if all(hasattr(m, key) for key in ("normalize_x", "train_only", "remove_outliers", "in_keys", "out_key"))]
        if len(candidates) != 1:
            raise RuntimeError("Expected exactly one native NormalizationEncoder")
        self.normalizer = candidates[0]
        if not self.normalizer.normalize_x or self.normalizer.remove_outliers:
            raise RuntimeError("This reconstruction requires native normalize_x=True and remove_outliers=False")
        self.flags = {key: getattr(self.normalizer, key) for key in ("normalize_x", "train_only", "remove_outliers")}
        self.flags.update(module=type(self.normalizer).__name__, clip_min=-100, clip_max=100,
                          features_per_group=int(core.features_per_group),
                          scope="native normalization stage; later valid-feature scaling is excluded")
        self._captured = {}
        self._handles = [self.normalizer.register_forward_pre_hook(self._before),
                         self.normalizer.register_forward_hook(self._after)]

    def _before(self, module, args):
        self._captured["input"] = args[0][module.in_keys[0]].detach().clone()

    def _after(self, module, args, output):
        self._captured["output"] = output[module.out_key].detach().clone()
        self._captured["mean"] = module.mean.detach().clone()
        self._captured["std"] = module.std.detach().clone()

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @torch.no_grad()
    def run(self, table, lookback):
        if table.ndim != 3 or table.shape[0] != 1 or not 1 < lookback < table.shape[1]:
            raise ValueError("Probe requires one complete episode [1,L+H,P], L>1")
        if not torch.isfinite(table).all():
            raise ValueError("Diagnostic PFN input must be finite")
        before = table.clone()
        B, T, P = table.shape
        F = int(self.core.features_per_group)
        payload = {"data": table.clone(), "mask": torch.isnan(table).to(torch.int32)}
        padding = P % F  # Exact pinned vendor arithmetic, not a replacement policy.
        if padding:
            for key in payload:
                payload[key] = torch.cat([payload[key], payload[key].new_zeros(B, T, padding)], -1)
        for key in payload:
            payload[key] = payload[key].reshape(B, T, payload[key].shape[-1] // F, F)
        payload["eval_pos"] = lookback
        self._captured.clear()
        self.core.x_preprocess(payload)
        capture = self._captured
        preclip = (capture["input"] - capture["mean"].unsqueeze(1)) / capture["std"].unsqueeze(1)
        actual = capture["output"]
        if not torch.equal(actual, preclip.clamp(-100, 100)):
            raise AssertionError("Reconstructed clipping differs from actual native output")
        if not torch.equal(table, before):
            raise AssertionError("Native probe mutated its caller input")
        flatten = lambda value: value.reshape(B, T, -1)[..., :P]
        preclip, actual = flatten(preclip), flatten(actual)
        query = preclip[:, lookback:]
        low, high = query < -100, query > 100
        constant = (table[:, :lookback] == table[:, :1]).all(1)
        changes = (table[:, lookback:] != table[:, :1]).any(1)
        counts = (low | high).sum((0, 1))
        return {"clip_count": int(counts.sum()), "query_values": query.numel(),
                "clip_low_count": int(low.sum()), "clip_high_count": int(high.sum()),
                "columns_clipped": int((counts > 0).sum()),
                "context_constant_query_changes_columns": int((constant & changes).sum()),
                "preclip_abs_max": float(query.abs().max()),
                "actual_abs_max": float(actual[:, lookback:].abs().max()),
                "native_clip_matches_reconstruction": True,
                "_counts": counts, "_low": low.sum((0, 1)), "_high": high.sum((0, 1)),
                "_constant_changes": (constant & changes)[0],
                "_mean": capture["mean"], "_std": capture["std"]}


def features_and_q(frontend, inputs, cfg):
    captured = []
    handle = frontend.cross_attention.q.register_forward_hook(lambda module, args, output: captured.append(output))
    try:
        stats = context_stats(inputs.z_context, cfg["module"]["context_std_eps"])
        z = stats.normalize(inputs.z_context)
        table = frontend(z, inputs.t_context, inputs.t_query,
                         time_features_context=inputs.time_features_context,
                         time_features_query=inputs.time_features_query)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise AssertionError("Expected one actual pre-head Q projection")
    return table, captured[0][:, inputs.t_context.shape[1]:]


def check_raw_features(table, inputs, mode):
    raw = torch.cat([inputs.time_features_context, inputs.time_features_query], 1)
    joined = torch.cat([table.x_context, table.x_query], 1)
    dim = raw.shape[-1]
    if raw.requires_grad:
        raise AssertionError("Known time/calendar metadata must be nonlearned")
    if not torch.equal(joined[..., :dim], raw):
        raise AssertionError("Raw time/calendar metadata changed in final PFN table")
    if mode == "continuous_calendar14":
        running = raw[..., :2]
        if not bool((running >= -1).all() and (running <= 1).all()):
            raise AssertionError("14D running coordinates must lie in [-1,1]")
        if not torch.equal(running.amin(1), torch.full_like(running.amin(1), -1)):
            raise AssertionError("14D nondegenerate episode running minima must be exactly -1")
        if not torch.equal(running.amax(1), torch.ones_like(running.amax(1))):
            raise AssertionError("14D nondegenerate episode running maxima must be exactly 1")
        if not bool((raw[..., 2:].abs() <= 1).all()):
            raise AssertionError("Calendar sin/cos values must lie in [-1,1]")
    return joined, dim


def timestamp_check(inputs, ref, step_hours):
    times = torch.cat([inputs.t_context, inputs.t_query], 1)
    expected = (torch.arange(times.shape[1], dtype=torch.float64) + int(ref["start"])) * step_hours
    if not torch.equal(times[0], expected) or not torch.isfinite(times).all():
        raise AssertionError("Episode timestamps/crop/frequency changed")
    if not bool((times.diff(dim=1) > 0).all()):
        raise AssertionError("Diagnostic manifest requires strictly increasing times")
    return {"t_start_hours": float(times[0, 0]), "t_last_context_hours": float(inputs.t_context[0, -1]),
            "t_first_query_hours": float(inputs.t_query[0, 0]), "t_end_hours": float(times[0, -1]),
            "step_hours": float(step_hours)}


def scalar_probe(result):
    return {key: value for key, value in result.items() if not key.startswith("_")}


def frontend_checks(frontend, batch, cfg, native):
    """Small first-episode gradient, leakage and metadata alignment probes."""
    mode = cfg["module"]["time_feature_mode"]
    inputs = batch.inputs
    with torch.no_grad():
        baseline, q = features_and_q(frontend, inputs, cfg)
        poisoned = EpisodeBatch(inputs, torch.full_like(batch.target, float("nan")), batch.origins)
        other, other_q = features_and_q(frontend, poisoned.inputs, cfg)
        target_independent = torch.equal(baseline.x_query, other.x_query) and torch.equal(q, other_q)
        H = inputs.t_query.shape[1]
        permutation = torch.arange(H - 1, -1, -1)
        reordered = ForecastInputs(inputs.z_context, inputs.t_context, inputs.t_query[:, permutation],
                                    inputs.time_features_context, inputs.time_features_query[:, permutation])
        reordered_table, reordered_q = features_and_q(frontend, reordered, cfg)
        dim = inputs.time_features_context.shape[-1]
        calendar_order = torch.equal(reordered_table.x_query[..., 2:dim], baseline.x_query[:, permutation, 2:dim])
        shortened = ForecastInputs(inputs.z_context, inputs.t_context, inputs.t_query[:, :H//2],
                                    inputs.time_features_context, inputs.time_features_query[:, :H//2])
        short_table, short_q = features_and_q(frontend, shortened, cfg)
        calendar_prefix = torch.equal(short_table.x_query[..., 2:dim], baseline.x_query[:, :H//2, 2:dim])
        full = torch.cat([baseline.x_context, baseline.x_query], 1)
        original_stats = native.run(full, inputs.t_context.shape[1])
        altered = full.clone()
        altered[:, inputs.t_context.shape[1]:] += 3.25
        altered_stats = native.run(altered, inputs.t_context.shape[1])
        native_stats_independent = (torch.equal(original_stats["_mean"], altered_stats["_mean"]) and
                                    torch.equal(original_stats["_std"], altered_stats["_std"]))
    frontend.zero_grad(set_to_none=True)
    z = inputs.z_context.clone().requires_grad_()
    grad_inputs = ForecastInputs(z, inputs.t_context, inputs.t_query,
                                inputs.time_features_context, inputs.time_features_query)
    table, _ = features_and_q(frontend, grad_inputs, cfg)
    loss = table.x_query[..., dim:].square().mean()
    loss.backward()
    gradients = {name: {"present": parameter.grad is not None,
                        "finite": bool(torch.isfinite(parameter.grad).all()) if parameter.grad is not None else False,
                        "norm": float(parameter.grad.norm()) if parameter.grad is not None else 0.0}
                 for name, parameter in frontend.named_parameters() if parameter.requires_grad}
    if not all(value["present"] and value["finite"] for value in gradients.values()):
        raise AssertionError("Frontend gradient proxy has missing/nonfinite gradients")
    if not any(value["norm"] > 0 for value in gradients.values()):
        raise AssertionError("All frontend gradient proxy gradients are zero")
    if z.grad is None or not torch.isfinite(z.grad).all():
        raise AssertionError("Observed-value frontend proxy gradients are missing/nonfinite")
    if not (target_independent and calendar_order and calendar_prefix):
        raise AssertionError("Target exclusion or calendar slice/permutation check failed")
    if native.flags["train_only"] and not native_stats_independent:
        raise AssertionError("Native normalization statistics depend on query values")
    result = {"future_target_poison_invariant": target_independent,
              "calendar_suffix_query_permutation_exact": calendar_order,
              "calendar_suffix_query_prefix_exact": calendar_prefix,
              "q_query_prefix_max_abs_difference": float((short_q - q[:, :H//2]).abs().max()),
              "q_query_permutation_max_abs_difference": float((reordered_q - q[:, permutation]).abs().max()),
              "running_coordinate_domain": "all known context+query rows; current-H dependent" if mode == "continuous_calendar14" else "global index/elapsed, raw year; historical 19D",
              "native_query_poison_context_statistics_unchanged": native_stats_independent,
              "metadata_requires_grad": bool(inputs.time_features_context.requires_grad or inputs.time_features_query.requires_grad),
              "gradient_proxy": "mean squared learned query-feature suffix, no forecast or native backward",
              "gradient_proxy_loss": float(loss.detach()), "frontend_gradients": gradients,
              "observed_values_gradient_finite": z.grad is not None and bool(torch.isfinite(z.grad).all()),
              "observed_values_gradient_norm": float(z.grad.norm()) if z.grad is not None else 0.0}
    frontend.zero_grad(set_to_none=True)
    return result


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distributions(rows):
    result = {}
    metrics = list(query_metrics(torch.zeros(2, 2)))
    for family in ["all", *sorted({row["family"] for row in rows})]:
        subset = rows if family == "all" else [row for row in rows if row["family"] == family]
        result[family] = {"episodes": len(subset)}
        for key in metrics:
            values = torch.tensor([row[key] for row in subset], dtype=torch.float64)
            result[family][key] = {"mean": float(values.mean()), "median": float(values.quantile(.5)),
                                    "min": float(values.min()), "max": float(values.max())}
    return result


def validate_comparison(legacy_cfg, new_cfg, manifest):
    if len(manifest["episodes"]) != 256:
        raise ValueError("Required original fixed validation manifest has exactly 256 episodes")
    if legacy_cfg["module"].get("time_feature_mode", "relative") != "running_calendar":
        raise ValueError("Legacy baseline must be saved running_calendar 19D")
    if new_cfg["module"].get("time_feature_mode") != "continuous_calendar14":
        raise ValueError("New config must explicitly select continuous_calendar14")
    if int(new_cfg["run"]["seed"]) != 0:
        raise ValueError("New14 comparison is fresh seed0")
    for key in ("lookback", "horizon", "channels", "calendar_start", "time_step_hours"):
        if legacy_cfg["data"][key] != new_cfg["data"][key]:
            raise ValueError(f"Data comparison changed {key}")
    for cfg in (legacy_cfg, new_cfg):
        if cfg["policy"]["mode"] != "frozen" or cfg["run"]["variant"] != "B2":
            raise ValueError("Diagnostic requires frozen-backbone B2 frontends")
        if cfg["module"]["dropout"] != 0:
            raise ValueError("Deterministic saved/frontend comparison requires dropout0")
    if legacy_cfg["module"] != dict(new_cfg["module"], time_feature_mode="running_calendar"):
        raise ValueError("Only the time-feature schema may change between frontend configurations")


def run(args):
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty/new diagnostic output directory")
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.legacy_run).resolve()
    files = {"initial19": snapshot(run_dir / "initial.pt", out / "snapshots" / "initial19.pt"),
             "best19": snapshot(Path(args.legacy_best) if args.legacy_best else run_dir / "best.pt", out / "snapshots" / "best19.pt"),
             "manifest": snapshot(run_dir / "validation_episodes.json", out / "snapshots" / "validation_episodes.json")}
    saved = {name: torch.load(value["snapshot"], map_location="cpu", weights_only=True)
             for name, value in files.items() if name != "manifest"}
    if int(saved["initial19"]["global_update"]) != 0:
        raise ValueError("19D initial checkpoint must be update0")
    if int(saved["best19"]["global_update"]) != args.expected_best_update:
        raise ValueError("Best snapshot update differs; supply an explicit stable best1250 checkpoint")
    legacy_cfg = saved["best19"]["config"]
    if saved["initial19"]["config"]["module"] != legacy_cfg["module"]:
        raise ValueError("Legacy initial/best frontend architectures differ")
    new_cfg = load_config(args.new_config)
    manifest_path = Path(files["manifest"]["snapshot"])
    manifest = json.loads(manifest_path.read_text())
    validate_comparison(legacy_cfg, new_cfg, manifest)
    atomic_json(out / "new14_config.json", new_cfg)
    bank_kwargs = dict(calendar_start=legacy_cfg["data"]["calendar_start"])
    banks = {mode: CorpusBank(legacy_cfg["data"]["validation_corpus"], time_feature_mode=mode, **bank_kwargs)
             for mode in ("running_calendar", "continuous_calendar14")}
    fixed = {mode: FixedValidation(bank, manifest_path) for mode, bank in banks.items()}
    old_bank = banks["running_calendar"]
    if (fixed["running_calendar"].L, fixed["running_calendar"].H, old_bank.channels) != (96, 96, 40):
        raise ValueError("Required original C40 96x96 validation distribution changed")
    backend_cfg = copy.deepcopy(legacy_cfg["backbone"])
    if args.backbone_manifest:
        backend_cfg["manifest"] = str(Path(args.backbone_manifest).resolve())
    backend_cfg["fixed_input_features"] = 19
    backbone = LimiXBackbone(backend_cfg)
    backbone.configure_policy("frozen")
    before_digest = state_digest(backbone)
    source_before = python_source_digest(backbone.manifest["source_root"])
    for name, checkpoint in saved.items():
        if checkpoint.get("backbone_state") is not None:
            raise ValueError("Expected original frozen native backbone, not a tuned checkpoint")
        if checkpoint["backbone_current_digest"] != before_digest:
            raise ValueError(f"Native backbone differs from {name} checkpoint")
    probe = NativePreprocessProbe(backbone.core)
    states = [("19_initial_update0", legacy_cfg, saved["initial19"], 0),
              (f"19_best_update{args.expected_best_update}", legacy_cfg, saved["best19"], args.expected_best_update),
              ("14_fresh_seed0_untrained", new_cfg, None, 0)]
    all_rows, column_rows, models = [], [], {}
    reference_digest = None
    started = time.monotonic()
    try:
        for label, cfg, checkpoint, update in states:
            torch.manual_seed(0)
            frontend = TemporalFeatureGenerator(cfg["module"]).eval()
            if checkpoint is not None:
                frontend.load_state_dict(checkpoint["feature_state"], strict=True)
            frontend_digest = state_digest(frontend)
            mode = cfg["module"]["time_feature_mode"]
            names = list(time_feature_names(cfg["module"]))
            names += [f"learned_channel{c}_feature{p}" for c in range(old_bank.channels)
                      for p in range(cfg["module"]["features_per_variable"])]
            columns = {table_kind: torch.zeros(len(names) if table_kind == "full" else len(time_feature_names(cfg["module"])), 4, dtype=torch.int64)
                       for table_kind in ("metadata", "full")}
            rows, identity = [], hashlib.sha256()
            for episode_id, (ref, batch) in enumerate(zip(manifest["episodes"], fixed[mode].batches(1))):
                inputs = batch.inputs
                identity.update(json.dumps(ref, sort_keys=True).encode())
                for tensor in (inputs.z_context, batch.target, inputs.t_context, inputs.t_query):
                    identity.update(tensor.contiguous().numpy().tobytes())
                stamps = timestamp_check(inputs, ref, old_bank.step_hours)
                with torch.no_grad():
                    table, q = features_and_q(frontend, inputs, cfg)
                    joined, dim = check_raw_features(table, inputs, mode)
                    results = {"metadata": probe.run(joined[..., :dim], fixed[mode].L),
                               "full": probe.run(joined, fixed[mode].L)}
                if not torch.equal(results["metadata"]["_counts"], results["full"]["_counts"][:dim]):
                    raise AssertionError("Full native metadata clipping differs from metadata-only probe")
                row = {"model": label, "mode": mode, "update": update, "episode_id": episode_id,
                       **ref, **stamps, **query_metrics(q)}
                for kind, result in results.items():
                    row.update({f"{kind}_{key}": value for key, value in scalar_probe(result).items()})
                    columns[kind][:, 0] += result["_counts"]
                    columns[kind][:, 1] += result["_low"]
                    columns[kind][:, 2] += result["_high"]
                    columns[kind][:, 3] += result["_constant_changes"]
                row["full_learned_suffix_clip_count"] = int(results["full"]["_counts"][dim:].sum())
                rows.append(row)
                if episode_id == 0:
                    checks = frontend_checks(frontend, batch, cfg, probe)
                if (episode_id + 1) % 32 == 0:
                    print(f"{label}: {episode_id+1}/256", flush=True)
            if reference_digest is None:
                reference_digest = identity.hexdigest()
            elif identity.hexdigest() != reference_digest:
                raise AssertionError("Source values, targets, timestamps, refs or noise changed across modes")
            if len(rows) != 256 or state_digest(frontend) != frontend_digest:
                raise AssertionError("Incomplete validation or frontend weights mutated")
            for kind, values in columns.items():
                for column, counts in enumerate(values.tolist()):
                    column_rows.append({"model": label, "table": kind, "column": column, "feature": names[column],
                                        "query_clip_count": counts[0], "query_clip_low_count": counts[1],
                                        "query_clip_high_count": counts[2], "context_constant_query_changes_episodes": counts[3]})
            models[label] = {"mode": mode, "update": update, "trained": update > 0,
                             "initialization": "strict saved frontend state" if checkpoint is not None else "fresh torch.manual_seed(0); no 19D weight transfer",
                             "time_features": names[:dim], "metadata_columns": dim, "full_pfn_columns": len(names),
                             "frontend_state_sha256": frontend_digest, "episode_count": len(rows),
                             "identical_values_noise_refs_sha256": identity.hexdigest(), "query_metrics": distributions(rows),
                             "raw_time_calendar_prefix_exact_all_256": True,
                             "metadata_nonlearned_all_256": True,
                             "native_full_metadata_clip_counts_equal_metadata_only_all_256": True,
                             "timestamps_crop_and_frequency_verified_all_256": True,
                             "running_coordinates_exact_minus1_plus1_extrema_all_256": mode == "continuous_calendar14",
                             "metadata_query_clip_count": sum(row["metadata_clip_count"] for row in rows),
                             "full_query_clip_count": sum(row["full_clip_count"] for row in rows),
                             "learned_query_clip_count": sum(row["full_learned_suffix_clip_count"] for row in rows),
                             "metadata_query_values": sum(row["metadata_query_values"] for row in rows),
                             "full_query_values": sum(row["full_query_values"] for row in rows),
                             "checks": checks}
            all_rows.extend(rows)
            del frontend
    finally:
        probe.close()
    after_digest = state_digest(backbone)
    source_after = python_source_digest(backbone.manifest["source_root"])
    if before_digest != after_digest or source_before != source_after:
        raise AssertionError("Native weights or vendor Python source changed")
    if any(parameter.requires_grad or parameter.grad is not None for parameter in backbone.parameters()):
        raise AssertionError("Backbone must remain frozen with no parameter gradients")
    write_csv(out / "episodes.csv", all_rows)
    write_csv(out / "native_clip_columns.csv", column_rows)
    reference_ref = {"family": "correlated", "trajectory": 177, "start": 376, "noise_seed": 9029892965319856866}
    reference_rows = [row for row in all_rows if all(row[key] == value for key, value in reference_ref.items())]
    report = {"format": "pfn-ts-time14-conditioning-v1", "scope": "conditioning before/after only; trained 19D versus untrained 14D; no forecasting accuracy or causal claim",
              "episodes": 256, "manifest": files["manifest"], "checkpoints": {key: value for key, value in files.items() if key != "manifest"},
              "expected_best_update": args.expected_best_update, "new_config_source": str(Path(args.new_config).resolve()),
              "new_config_source_sha256": sha256_file(args.new_config),
              "original_corpus": str(old_bank.root.resolve()), "original_corpus_manifest_sha256": old_bank.digest,
              "calendar_start": legacy_cfg["data"]["calendar_start"], "time_step_hours": old_bank.step_hours,
              "query_metric_definition": {"sample": "actual cross_attention.q output before attention-head reshape, future rows only",
                  "center": "subtract mean over query time separately for each D column",
                  "temporal_rms": "sqrt(mean((Q-mean_time(Q))**2))", "total_rms": "sqrt(mean(Q**2))",
                  "ratio": "temporal_rms / total_rms; zero if total_rms=0",
                  "effective_rank_energy": "exp(-sum(p*log(p))), p=svdvals(centered_Q)^2/sum(s^2)",
                  "pc1": "largest squared singular value / sum(squared singular values)",
                  "effective_rank_singular": "additional explicit variant p=s/sum(s)",
                  "constant_Q_convention": "rank, PC1, s2/s1 and zero-denominator RMS ratio are zero"},
              "native_preprocessing": {**probe.flags, "identity": backbone.identity(),
                  "weights_before_sha256": before_digest, "weights_after_sha256": after_digest,
                  "vendor_source_before_sha256": source_before, "vendor_source_after_sha256": source_after,
                  "all_backbone_parameters_frozen": True, "backbone_gradients_none": True,
                  "pfn_transformer_forwards": 0, "native_x_preprocess_executed": True,
                  "input_columns_removed": 0, "internal_modifications": False},
              "models": models, "prior_reference_episode": reference_rows,
              "references": {"prior_reference_ref": reference_ref,
                  "prior_best1250_q_time_rms": .0113616241,
                  "prior_best1250_q_effective_rank_energy": 1.0076634056,
                  "prior_best1250_q_pc1_energy_fraction": .9991736234,
                  "prior_report": str(run_dir.parent / "diagnostics/calendar19_vs_legacy9_20261109_131205/conditioning_diagnosis.json"),
                  "native_source": str(Path(backbone.manifest["source_root"]) / "model/encoders.py"),
                  "diagnostic_source": str(Path(__file__).resolve())},
              "limitations": ["New14 is freshly initialized and has not been trained; no accuracy comparison is performed.",
                              "Gradient checks use a frontend-only proxy; actual native forecast-loss backward is a separate bounded GPU preflight.",
                              "Clipping counts use actual native x_preprocess with no PFN transformer forward; predictions and MSE are not measured.",
                              "No controlled ablation or causal attribution is attempted.",
                              "New14 running coordinates normalize the currently known context+query domain; changing H/order may change Q while calendar values stay aligned."],
              "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                  "cpu_affinity": sorted(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads(),
                  "gpu_operations": 0, "elapsed_seconds": time.monotonic() - started,
                  "project_python_source_sha256": python_source_digest(Path(__file__).resolve().parents[1] / "src/pfn_ts"),
                  "diagnostic_script_sha256": sha256_file(__file__)}}
    atomic_json(out / "diagnosis.json", report)
    print(str(out / "diagnosis.json"), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-run", required=True)
    parser.add_argument("--legacy-best", help="Explicit stable best1250 checkpoint if the active run has moved on")
    parser.add_argument("--new-config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-best-update", type=int, default=1250)
    parser.add_argument("--backbone-manifest")
    parser.add_argument("--cpu-core", type=int, default=7)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu_core})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args)


if __name__ == "__main__":
    main()
