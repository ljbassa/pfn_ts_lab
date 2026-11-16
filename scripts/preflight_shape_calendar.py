#!/usr/bin/env python3
"""Exercise all 16 mixed shapes with real frozen LimiX, without saving weights."""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from pfn_ts.engine.repro import atomic_json, seed_all, sha256_file, state_digest
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic import checkpoints
from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.lengths import LengthMixtureSampler, resolve_length_pairs
from pfn_ts.synthetic.parallel import TargetParallelExecutor
from pfn_ts.synthetic.runner import _banks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = load_config(args.config)
    parent = checkpoints.read_initialization(args.source)
    source_step = parent.get("global_update")
    assert type(source_step) is int and source_step >= 0
    assert cfg["module"] == parent["config"]["module"]
    assert cfg["training"]["grad_accum_steps"] == 4
    assert cfg["data"]["calendar_shift"]["enabled"]
    seed_all(cfg["run"]["seed"], cfg["run"]["deterministic"])
    work = args.out.parent / "preflight_validation"
    work.mkdir(parents=True, exist_ok=True)
    bank, _, fixed, identity = _banks(cfg, work)
    # Evaluate_validation iterates these groups individually; count manifest refs.
    groups = getattr(fixed, "groups", None)
    sampler = LengthMixtureSampler(bank, resolve_length_pairs(cfg["data"]), cfg["data"]["crop_stride"],
                cfg["run"]["seed"], cfg["data"].get("independent_first_updates"),
                channel_mix=cfg["data"]["channel_mix"], shape_schedule=cfg["data"]["shape_schedule"])
    device = torch.device(cfg["run"]["device"])
    model = TemporalPFN(cfg).to(device)
    checkpoints.restore_weights(model, parent, "both")
    assert all(torch.equal(model.feature_generator.state_dict()[k].cpu(), v) for k,v in parent["feature_state"].items())
    frozen_before = state_digest(model.backbone)
    assert not any(x.requires_grad for x in model.backbone.parameters())
    frontend_before = state_digest(model.feature_generator)
    optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=cfg["training"]["weight_decay"])
    model.train()
    records, updates = [], []
    start = time.perf_counter()
    with TargetParallelExecutor(model, cfg["run"]["target_devices"]) as executor:
        for update in range(4):
            optimizer.zero_grad(set_to_none=True)
            shapes = []
            for micro in range(4):
                batch = sampler.batch(cfg["training"]["batch_size"], update, noise=cfg["data"]["noise"]).to(device)
                b,l,c = batch.inputs.z_context.shape
                h = batch.target.shape[1]
                assert b == 1 and h == 96
                for tf in (batch.inputs.time_features_context, batch.inputs.time_features_query):
                    assert tf.shape[-1] == 14 and torch.isfinite(tf).all()
                    assert torch.all(tf[..., 2:].abs() <= 1+1e-6)
                torch.cuda.synchronize(device)
                tick = time.perf_counter()
                loss, report = executor.backward(batch, target_chunk_size=cfg["training"]["target_chunk_size"], loss_divisor=4)
                torch.cuda.synchronize(device)
                # C7 with chunk_size2 has only4tasks to distribute, even
                # when6GPUs are available. Match the executor's task partition.
                chunks = (b*c + cfg["training"]["target_chunk_size"] - 1) // cfg["training"]["target_chunk_size"]
                active = min(len(cfg["run"]["target_devices"]), chunks)
                assert report["active_devices"] == cfg["run"]["target_devices"][:active]
                assert torch.isfinite(torch.tensor(loss))
                record = dict(update=update+1, microbatch=micro+1, L=l, H=h, C=c,
                              feature_count=report["feature_count"], loss=loss,
                              seconds=time.perf_counter()-tick, active_devices=report["active_devices"],
                              primary_peak_bytes=int(torch.cuda.max_memory_allocated(device)),
                              workers=report["worker_memory"])
                records.append(record)
                shapes.append((l,c))
                print(record, flush=True)
            assert sorted(x[0] for x in shapes) == [96,192,336,512]
            assert sorted(x[1] for x in shapes) == [7,16,24,40]
            gradients = [x.grad for x in model.feature_generator.parameters() if x.requires_grad]
            assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.feature_generator.parameters(),1.0,error_if_nonfinite=True))
            optimizer.step()
            updates.append(dict(update=update+1, grad_norm=grad_norm))
    counts = Counter((r["L"],r["C"]) for r in records)
    assert len(counts)==16 and set(counts.values())=={1}
    assert {d for r in records for d in r["active_devices"]} == set(cfg["run"]["target_devices"])
    assert state_digest(model.backbone)==frozen_before
    assert state_digest(model.feature_generator)!=frontend_before
    result = dict(status="passed", timestamp=datetime.now().astimezone().isoformat(),
                  config_sha256=sha256_file(args.config), source_sha256=sha256_file(args.source),
                  resolved_config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
                  source_step=source_step, source_phase=parent.get("phase"),
                  source_selection=parent.get("selection"), config=str(args.config.resolve()),
                  source=str(args.source.resolve()), optimizer_updates=4, microbatches=16,
                  target_chunk_size=cfg["training"]["target_chunk_size"],
                  seconds=time.perf_counter()-start, records=records, updates=updates,
                  frozen_backbone_unchanged=True, frontend_gradient_all_finite=True,
                  frontend_weights_changed=True, all16_shapes_exactly_once=True,
                  every_accumulation_group_has_all4_lengths_and_channel_counts=True,
                  corpus_identity=identity,
                  diagnostic_only=True, weights_saved=False)
    atomic_json(args.out, result)
    print(f"PASS: {args.out}", flush=True)


if __name__ == "__main__":
    main()
