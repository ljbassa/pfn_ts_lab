#!/usr/bin/env python
"""One bounded native CUDA update on a real training-corpus episode."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import torch

from pfn_ts.data.continuous_calendar import assemble14
from pfn_ts.engine.repro import atomic_json, python_source_digest, seed_all, state_digest
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.corpus import CorpusBank
from pfn_ts.synthetic.optimization import profile_full_update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg['module'].get('time_feature_mode') != 'continuous_calendar14':
        parser.error('This verification requires continuous_calendar14')
    cfg['run']['device'] = args.device
    cfg['run']['target_devices'] = []
    if not str(args.device).startswith('cuda:'):
        parser.error('Actual CUDA LimiX verification requires an explicit CUDA device')
    seed_all(cfg['run']['seed'], cfg['run']['deterministic'])
    bank = CorpusBank(cfg['data']['train_corpus'],
                      calendar_start=cfg['data']['calendar_start'],
                      time_feature_mode='continuous_calendar14')
    if bank.manifest['purpose'] != 'train':
        raise ValueError('Gradient verification must use the training corpus')
    ref = dict(family='correlated', trajectory=177, start=376,
               noise_seed=20261109)
    length, horizon = cfg['data']['lookback'], cfg['data']['horizon']
    batch = bank.batch([ref], length, horizon, noise=cfg['data']['noise']).to(args.device)
    model = TemporalPFN(cfg).to(args.device).train()
    if any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise AssertionError('LimiX backbone is not frozen')
    source = model.backbone.manifest['source_root']
    source_before = python_source_digest(source)
    with torch.no_grad():
        table, _, _ = model.make_features(batch.inputs)
        actual = torch.cat([table.x_context[..., :14], table.x_query[..., :14]], 1)
        cached = torch.cat([batch.inputs.time_features_context,
                            batch.inputs.time_features_query], 1)
        expected = assemble14(cached[..., 2:], batch.inputs.t_context,
                              batch.inputs.t_query)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if not torch.isfinite(actual).all() or actual.abs().max() > 1:
            raise AssertionError('Raw time14 table is not bounded and finite')
        feature_count = table.x_context.shape[-1]
        if feature_count != 14 + cfg['data']['channels'] * cfg['module']['features_per_variable']:
            raise AssertionError('Incorrect native PFN table width')
        calendar_passthrough = torch.equal(actual[..., 2:], cached[..., 2:])
        del table, actual, cached, expected
    optimizer = torch.optim.AdamW(model.optimizer_groups(),
                                  weight_decay=cfg['training']['weight_decay'])
    report = profile_full_update(
        model, batch, target_chunk_size=cfg['training']['target_chunk_size'],
        optimizer=optimizer, grad_clip=cfg['training']['clip_grad_norm'],
        require_full_profile=False)
    if not all(entry['present'] and entry['finite']
               for entry in report['module_gradients'].values()):
        raise AssertionError('Missing or non-finite frontend gradient')
    if not report['feature_generator_state_changed'] or not report['frozen_state_unchanged']:
        raise AssertionError('Incorrect frontend/backbone update policy')
    source_after = python_source_digest(source)
    if source_before != source_after or source_after != model.backbone.manifest['source_sha256']:
        raise AssertionError('Native LimiX source changed')
    report.update(
        input_source='original training corpus; one diagnostic episode, never validation/test targets',
        episode=ref, train_corpus_manifest_sha256=bank.digest,
        time_feature_count=14, feature_count=feature_count,
        calendar12_bitwise_passthrough=calendar_passthrough,
        native_source_unchanged=True, native_source_sha256=source_after,
        final_backbone_state_digest=state_digest(model.backbone),
        official_training_run=False, diagnostic_optimizer_updates=1,
        frontend_checkpoint_saved=False)
    atomic_json(args.out, report)
    print(json.dumps({key: report[key] for key in (
        'status', 'loss', 'feature_count', 'input_grad_finite',
        'gradient_norm_before_clipping', 'frozen_state_unchanged',
        'feature_generator_state_changed', 'native_source_unchanged',
        'runtime_seconds', 'peak_gpu_allocated_bytes')}, indent=2))


if __name__ == '__main__':
    main()
