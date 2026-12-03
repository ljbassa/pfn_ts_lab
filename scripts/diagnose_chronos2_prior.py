#!/usr/bin/env python3
"""Bounded CPU diagnostics of our independent Chronos-2-style reference prior.

This script generates synthetic data only. It loads no forecasting model, uses no
GPU, applies no sample filtering and makes no real-data performance claim.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time


THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
)
# Set before importing NumPy/matplotlib, including spawned shape workers.
for variable in THREAD_VARIABLES:
    os.environ[variable] = "1"

import numpy as np

from pfn_ts.synthetic.chronos2_style.bases import generate_base
from pfn_ts.synthetic.chronos2_style.config import BASES, BRANCHES, FAST_VERSION, VERSION
from pfn_ts.synthetic.chronos2_style.core import calibrate_driver, generate_raw, sample_system
from pfn_ts.synthetic.chronos2_style.couplings import _activation, _gru_step, apply_coupling
from pfn_ts.synthetic.chronos2_style.rng import component_rng, fingerprint, jsonable


MASTER_SEED = 20261203
SHAPES = ((192, 7), (608, 7), (1024, 40), (1024, 160), (2048, 32), (32, 1))


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def process_memory():
    """Linux process high-water/current RSS, with ru_maxrss retained separately."""
    status = Path("/proc/self/status").read_text(encoding="ascii")
    values = {}
    for line in status.splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, rest = line.split(":", 1)
            values[key] = int(rest.split()[0])
    return dict(current_rss_kib=values["VmRSS"], peak_rss_kib=values["VmHWM"],
                ru_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _correlation(first, second):
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first, second = first - first.mean(), second - second.mean()
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator <= 1e-20:
        return None
    return float(np.dot(first, second) / denominator)


def statistics(values, *, context_length=96):
    """Descriptive statistics; estimates use the displayed full synthetic sample."""
    values = np.asarray(values, dtype=np.float64)
    length, channels = values.shape
    context = values[:min(context_length, length)]
    std = context.std(axis=0, ddof=0)
    tolerance = 1e-6 * np.maximum(std, 1e-6)
    plateau = np.mean(np.abs(np.diff(context, axis=0)) <= tolerance, axis=0)
    acf = {}
    for lag in (1, 24, 168):
        acf[str(lag)] = [_correlation(values[:-lag, i], values[lag:, i])
                          if lag < length else None for i in range(channels)]
    centered = values - values.mean(axis=0)
    power = np.abs(np.fft.rfft(centered, axis=0)) ** 2 / length
    frequencies = np.fft.rfftfreq(length, d=1.0)
    power[0] = 0.0
    peak_indices = np.argmax(power, axis=0)
    total = power.sum(axis=0)
    dominant = []
    for i, index in enumerate(peak_indices):
        dominant.append(None if total[i] <= 1e-20 else dict(
            frequency_per_step=float(frequencies[index]),
            period_steps=float(1.0 / frequencies[index]),
            fraction_of_non_dc_power=float(power[index, i] / total[i])))
    lag_grid = list(range(-24, 25))
    lagged_pairs = []
    # All 21 pairs for the 7-channel diagnostic grid. Explicitly cap only the
    # descriptive pair statistic if this function is reused for larger tables.
    inspected = min(8, channels)
    for first in range(inspected):
        for second in range(first + 1, inspected):
            correlations = []
            for lag in lag_grid:
                if lag > 0:
                    a, b = values[:-lag, first], values[lag:, second]
                elif lag < 0:
                    a, b = values[-lag:, first], values[:lag, second]
                else:
                    a, b = values[:, first], values[:, second]
                correlations.append(_correlation(a, b))
            finite_indices = [i for i, value in enumerate(correlations) if value is not None]
            best = max(finite_indices, key=lambda i: abs(correlations[i])) \
                if finite_indices else None
            lagged_pairs.append(dict(first_channel=first, second_channel=second,
                correlations=correlations, peak_abs_lag=None if best is None else lag_grid[best],
                peak_correlation=None if best is None else correlations[best]))
    return dict(
        shape=list(values.shape), variance_per_channel=np.var(values, axis=0),
        absolute_first_difference_quantiles=dict(zip(
            ("0", "0.5", "0.9", "0.99", "1"),
            np.quantile(np.abs(np.diff(values, axis=0)), [0, .5, .9, .99, 1]).tolist())),
        autocorrelation=acf, periodogram_dominant=dominant,
        constant_fraction_full=float(np.mean(values.std(axis=0) <= 1e-6)),
        flat_context_fraction=float(np.mean(std <= 1e-3)),
        context_std_per_channel=std, context_plateau_fraction_per_channel=plateau,
        context_plateau_fraction=float(np.mean(plateau)),
        lagged_cross_correlation=dict(lags=lag_grid,
            positive_lag_meaning="first channel leads second by lag sample steps",
            inspected_channel_indices=list(range(inspected)), pairs=lagged_pairs),
    )


def replay_drivers(system, length):
    cfg, key = system["config"], system["lineage"]
    total, burn = length + cfg["burn_in"], cfg["burn_in"]
    columns = []
    for i, params in enumerate(system["bases"]):
        values, _ = generate_base(params, total, component_rng(key, f"base/{i}/noise"))
        calibrated, _ = calibrate_driver(values, burn, cfg["driver_calibration"])
        columns.append(calibrated)
    return np.stack(columns, axis=1)


def hidden_saturation(U, coupling, burn_in, context_length=96):
    """Count only hidden activations at returned context times after burn-in."""
    branch = coupling["branch"]
    counts = dict(tanh_saturated=0, tanh_count=0, sine_saturated=0, sine_count=0,
                  relu_inactive=0, relu_count=0)
    stop = burn_in + context_length
    if branch == "instantaneous_mlp":
        current = U
        for layer in coupling["layers"]:
            pre = current @ np.asarray(layer["weight"]).T + np.asarray(layer["bias"])
            current = _activation(pre, layer["activation"])
            selected = current[burn_in:stop]
            if layer["activation"] == "tanh":
                counts["tanh_saturated"] += int(np.sum(np.abs(selected) >= .99))
                counts["tanh_count"] += selected.size
            elif layer["activation"] == "sine":
                counts["sine_saturated"] += int(np.sum(np.abs(np.cos(pre[burn_in:stop])) <= .01))
                counts["sine_count"] += selected.size
            elif layer["activation"] == "relu":
                counts["relu_inactive"] += int(np.sum(selected == 0.0))
                counts["relu_count"] += selected.size
    elif branch == "sequential_rnn":
        layers = coupling["layers"]
        states = [np.zeros(layer["hidden_dim"]) for layer in layers]
        for t, row in enumerate(U[:stop]):
            current = row
            for i, layer in enumerate(layers):
                if layer["cell_type"] == "tanh_rnn":
                    states[i] = np.tanh(np.asarray(layer["W"]) @ current
                        + np.asarray(layer["R"]) @ states[i] + np.asarray(layer["b"]))
                else:
                    states[i] = _gru_step(current, states[i], layer["gates"])
                current = states[i]
                if t >= burn_in:
                    counts["tanh_saturated"] += int(np.sum(np.abs(current) >= .99))
                    counts["tanh_count"] += current.size
    return dict(
        available=branch in ("instantaneous_mlp", "sequential_rnn"), counts=counts,
        bounded_hidden_saturation_fraction=(counts["tanh_saturated"] + counts["sine_saturated"])
            / (counts["tanh_count"] + counts["sine_count"])
            if counts["tanh_count"] + counts["sine_count"] else None,
        relu_inactive_fraction=counts["relu_inactive"] / counts["relu_count"]
            if counts["relu_count"] else None,
    )


def _shape_worker(config, system_id, queue):
    """Isolated worker yields an actual per-case peak RSS and bounded runtime."""
    started = time.perf_counter()
    baseline_memory = process_memory()
    try:
        system = sample_system(config, master_seed=MASTER_SEED, split="val", system_id=system_id)
        sample_started = time.perf_counter()
        values, meta = generate_raw(system)
        result = dict(status="passed", config=config, shape=list(values.shape),
            dtype=str(values.dtype), finite=bool(np.isfinite(values).all()),
            actual_branch=meta["effective_branch"], driver_count=len(system["bases"]),
            family_counts=dict(Counter(p["family"] for p in system["bases"])),
            generation_seconds=time.perf_counter() - sample_started,
            total_seconds=time.perf_counter() - started,
            process_peak_rss_kib=process_memory()["peak_rss_kib"],
            baseline_memory=baseline_memory, completed_memory=process_memory(),
            lineage=system["lineage"], lineage_id=system["lineage_id"],
            config_hash=system["config_hash"], cpu_affinity=sorted(os.sched_getaffinity(0)),
            gp_jitter=[d.get("jitter") for d in meta["base_diagnostics"] if "jitter" in d])
    except Exception as error:
        result = dict(status="failed", config=config, exception_type=type(error).__name__,
            exception=str(error), total_seconds=time.perf_counter() - started,
            process_peak_rss_kib=process_memory()["peak_rss_kib"],
            baseline_memory=baseline_memory, completed_memory=process_memory())
    queue.put(result)


def shape_diagnostics(timeout_seconds):
    context = multiprocessing.get_context("spawn")
    jobs = []
    for i, (length, channels) in enumerate(SHAPES):
        cfg = dict(version=FAST_VERSION, length=length, channels=channels,
            base_weights=dict(ar=1, ets=1, tsi=1, kernel_synth_style=0),
            branch_weights=dict(sequential_tcm=1))
        jobs.append((f"fast_proxy_N{length}_C{channels}", 100 + i, cfg))
    for i, channels in enumerate((40, 160)):
        cfg = dict(version=VERSION, length=1024, channels=channels,
            branch_weights=dict(sequential_tcm=1))
        jobs.append((f"full_profile_N1024_C{channels}_TCM", 200 + i, cfg))
    results = []
    for label, system_id, config in jobs:
        queue = context.Queue()
        process = context.Process(target=_shape_worker, args=(config, system_id, queue))
        started = time.perf_counter()
        process.start()
        process.join(timeout_seconds)
        if process.is_alive():
            process.terminate()
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join()
            result = dict(status="timeout", timeout_seconds=timeout_seconds, config=config)
        else:
            try:
                result = queue.get(timeout=2)
            except Exception:
                result = dict(status="failed", exitcode=process.exitcode,
                              reason="worker returned no result", config=config)
        result.update(label=label, system_id=system_id,
                      elapsed_with_subprocess_seconds=time.perf_counter() - started)
        results.append(result)
        print(json.dumps(dict(shape_case=label, status=result["status"],
                              seconds=result["elapsed_with_subprocess_seconds"])), flush=True)
        queue.close()
    return results


def sample_grid(cases, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(4, 4, figsize=(19, 12), sharex=True)
    for case, axis in zip(cases, axes.flat):
        row, col = case["branch_index"], case["family_index"]
        if case["status"] != "passed":
            axis.text(.5, .5, case["status"], ha="center", va="center")
            continue
        arrays = np.load(output / case["arrays_file"])
        right = axis.twinx()
        axis.plot(arrays["driver0"], color="#2374ab", linewidth=1.1, alpha=.9)
        right.plot(arrays["values"][:, 0], color="#dc6b25", linewidth=1.05, alpha=.85)
        axis.axvspan(96, 191, color="#888888", alpha=.10)
        axis.axvline(96, color="#333333", linestyle="--", linewidth=.8)
        axis.set_xlim(0, 191)
        axis.tick_params(axis="y", labelcolor="#2374ab", labelsize=7)
        right.tick_params(axis="y", labelcolor="#dc6b25", labelsize=7)
        axis.tick_params(axis="x", labelsize=8)
        axis.grid(alpha=.15)
        if row == 0:
            axis.set_title(BASES[col], fontsize=11)
        if col == 0:
            axis.set_ylabel(BRANCHES[row] + "\ncalibrated driver 0", fontsize=9, color="#2374ab")
        if col == 3:
            right.set_ylabel("returned output 0", fontsize=9, color="#dc6b25")
        if row == 3:
            axis.set_xlabel("returned sample step; forecast starts at 96", fontsize=9)
    fig.legend(handles=[Line2D([], [], color="#2374ab", label="Calibrated driver 0 (left axis)"),
                        Line2D([], [], color="#dc6b25", label="Output channel 0 incl. measurement noise (right axis)"),
                        Line2D([], [], color="#333333", linestyle="--", label="Context / future boundary")],
               loc="lower center", ncol=3, fontsize=10)
    fig.suptitle("Chronos-2-style local reference: one fixed-seed system per base / branch\n"
                 "N=192, C=7, burn-in=256; no sample filtering; two independent y scales per panel",
                 fontsize=14)
    fig.tight_layout(rect=[0, .045, 1, .94])
    fig.savefig(output / "sample_grid.png", dpi=150)
    plt.close(fig)


def manifest():
    root = Path(__file__).resolve().parents[1]
    files = [root / "src/pfn_ts/synthetic/chronos2_style" / name
             for name in ("bases.py", "config.py", "core.py", "couplings.py", "rng.py")]
    files.append(Path(__file__).resolve())
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                         text=True, check=True).stdout.strip()
    return dict(master_seed=MASTER_SEED, split="val", python=sys.version,
        numpy=np.__version__, platform=platform.platform(),
        numpy_build_dependencies=np.__config__.CONFIG.get("Build Dependencies", {}),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        startup_memory=process_memory(),
        thread_environment={key: os.environ[key] for key in THREAD_VARIABLES},
        source_git_head=git,
        source_sha256={str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in files},
        prior_status="independent reimplementation of public mechanisms; local reference distributions",
        official_distribution_reproduction=False,
        selection="all 16 fixed cases, in branch-major/family-minor order, no rejection or retries",
        context_length=96, prediction_length=96, total_returned_length=192,
        definitions=dict(
            acf="Pearson correlation of separately centered overlap segments, no biased denominator correction",
            acf_168_limit="Only 24 overlapping points when N=192; descriptive and noisy",
            periodogram="Raw rectangular-window rFFT of full mean-centered sample; no zero-frequency term",
            variance="population variance over returned N sample points, for diagnostics only",
            flat_context="fraction of channels with first-96-step population std <= 1e-3",
            constant_full="fraction of channels with full-returned-trajectory std <= 1e-6",
            plateau_context="adjacent context differences <= 1e-6*max(context std,1e-6)",
            hidden_tanh_saturation="abs(hidden activation/state)>=0.99 in returned context only",
            hidden_sine_saturation="abs(cos(preactivation))<=0.01 in returned context only",
            relu_inactive="exact zero activation in returned context; reported separately from saturation",
            linear_tcm_saturation="null: output is not bounded, so no universal saturation threshold",
            replay="driver RNG keys, params and burn-in calibration replayed; entire noisy output verified byte equal",
            peak_rss="Linux /proc/self/status VmHWM KiB since exec; ru_maxrss retained separately; shape cases isolated in separate processes",
        ),
        limitations=["One case per family/branch is a diagnostic, not an estimate of corpus-wide prevalence.",
            "A forced-family diagnostic differs from the actual mixture distribution.",
            "High lagged correlation is not proof of directed causal influence.",
            "Fast proxy explicitly excludes GP and changes the distribution.",
            "All-160-GP profile is not run; full high-C tests use the specified mixed family weights.",
            "No real-data evaluation, forecasting model or GPU is used."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=58)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]
                        / "artifacts/chronos2_style_validation_20261203")
    parser.add_argument("--shape-timeout-seconds", type=float, default=120)
    args = parser.parse_args()
    if not 0 < args.shape_timeout_seconds <= 120:
        parser.error("shape timeout must be in (0,120] seconds")
    os.sched_setaffinity(0, {args.cpu})
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "cases").mkdir(exist_ok=True)
    dump_json(output / "manifest.json", manifest())
    cases = []
    started_all = time.perf_counter()
    for branch_index, branch in enumerate(BRANCHES):
        for family_index, family in enumerate(BASES):
            system_id = branch_index * len(BASES) + family_index
            config = dict(length=192, channels=7, master_seed=MASTER_SEED,
                base_weights={family: 1}, branch_weights={branch: 1})
            started = time.perf_counter()
            case = dict(system_id=system_id, branch=branch, family=family,
                        branch_index=branch_index, family_index=family_index)
            try:
                system = sample_system(config, split="val", system_id=system_id)
                sample_started = time.perf_counter()
                values, meta = generate_raw(system)
                generation_seconds = time.perf_counter() - sample_started
                drivers = replay_drivers(system, 192)
                coupled = apply_coupling(drivers, system["coupling"])
                measurement = component_rng(system["lineage"], "measurement").normal(
                    scale=system["config"]["measurement_noise_std"], size=coupled.shape)
                burn = system["config"]["burn_in"]
                expected = (coupled + measurement)[burn:].astype(np.float32)
                if not np.array_equal(expected, values):
                    raise AssertionError("driver replay did not reconstruct raw output exactly")
                arrays_file = f"cases/case_{system_id:02d}.npz"
                np.savez_compressed(output / arrays_file, values=values, driver0=drivers[burn:, 0])
                dump_json(output / f"cases/case_{system_id:02d}_metadata.json",
                          dict(system=system, generation_metadata=meta))
                case.update(status="passed", arrays_file=arrays_file,
                    metadata_file=f"cases/case_{system_id:02d}_metadata.json",
                    generation_seconds=generation_seconds,
                    replay_equal=True, driver_count=drivers.shape[1],
                    driver0_statistics=statistics(drivers[burn:, :1]),
                    output_statistics=statistics(values),
                    hidden_saturation=hidden_saturation(drivers, system["coupling"], burn),
                    config_hash=system["config_hash"], lineage_id=system["lineage_id"])
            except Exception as error:
                case.update(status="failed", exception_type=type(error).__name__, exception=str(error))
            case.update(total_seconds=time.perf_counter() - started,
                        process_peak_rss_kib_after=process_memory()["peak_rss_kib"],
                        process_memory_after=process_memory())
            cases.append(case)
            print(json.dumps(dict(case=system_id, branch=branch, family=family,
                                  status=case["status"], seconds=case["total_seconds"])), flush=True)
            dump_json(output / "diagnostics.json", dict(cases=cases,
                completed=len(cases), failures=sum(c["status"] != "passed" for c in cases)))
    sample_grid(cases, output)
    shapes = shape_diagnostics(args.shape_timeout_seconds)
    dump_json(output / "shapes.json", dict(cases=shapes,
        failures=sum(case["status"] != "passed" for case in shapes),
        full_all_160_gp_case="not run: intentionally bounded budget; no implicit backend substitution"))
    groups = {}
    for key in ("family", "branch"):
        groups[key] = {}
        for name in (BASES if key == "family" else BRANCHES):
            selected = [case for case in cases if case[key] == name]
            groups[key][name] = dict(count=len(selected),
                failures=sum(case["status"] != "passed" for case in selected),
                generation_seconds=sum(case.get("generation_seconds", 0) for case in selected),
                elapsed_including_diagnostics_seconds=sum(case["total_seconds"] for case in selected),
                process_peak_rss_kib_after_max=max(case["process_peak_rss_kib_after"] for case in selected))
    summary = dict(case_count=len(cases), failures=sum(c["status"] != "passed" for c in cases),
        shape_case_count=len(shapes), shape_failures=sum(c["status"] != "passed" for c in shapes),
        groups=groups, elapsed_seconds=time.perf_counter() - started_all,
        artifact_directory=str(output), sample_grid="sample_grid.png",
        no_model_or_gpu=True, no_quality_filter=True)
    dump_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return 1 if summary["failures"] or summary["shape_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
