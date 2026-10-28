"""Independent fresh full160 commands; legacy continuation remains unchanged."""
from __future__ import annotations

import argparse
import json

from .config import load_config, validate_config

DEFAULT_CONFIG = 'configs/experiment/synthetic_full160.yaml'


def _configuration_arguments(parser):
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    parser.add_argument('--device')
    parser.add_argument('--target-devices', nargs=2, metavar=('PRIMARY', 'WORKER'),
                        help='Split frozen-PFN targets across two GPUs; preserves batch and chunk order')
    parser.add_argument('--backbone-manifest')


def build_parser():
    parser = argparse.ArgumentParser(description='Fresh full160 TimePFN-prior training with a frozen raw PFN')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train', help='Fresh initialization or same-run resume; no real checkpoint parent')
    _configuration_arguments(p)
    p.add_argument('--run', required=True)
    p.add_argument('--resume')
    p.add_argument('--train-corpus')
    p.add_argument('--validation-corpus')
    p.add_argument('--max-updates', '--updates', dest='max_updates', type=int,
                   help='Total optimizer-step budget; --updates is a compatibility alias')
    p.add_argument('--target-chunk-size', type=int)
    p.add_argument('--grad-accum-steps', type=int)
    p.add_argument('--val-every', type=int)
    p.add_argument('--save-last-every', type=int)
    p.add_argument('--validation-mode', choices=['synthetic', 'real', 'both', 'none'])
    p.add_argument('--selection-source', choices=['synthetic', 'real', 'none'])
    p.add_argument('--selection-metric', choices=['context_normalized_mse', 'target_train_standardized_mse'])
    p.add_argument('--allow-real-validation', action='store_true',
                   help='Explicit strict-synthetic opt-out for a target-informed protocol')
    p = sub.add_parser('profile', help='One full160 optimizer update; writes measured evidence')
    _configuration_arguments(p)
    p.add_argument('--out', required=True)
    p = sub.add_parser('validate', help='Recompute fixed synthetic validation after training')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--device')
    p.add_argument('--out', required=True)
    p = sub.add_parser('check-config')
    _configuration_arguments(p)
    p = sub.add_parser('evaluate', help='Separate ETTh evaluation; explicit test opt-in')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--datasets', nargs='+', choices=['ETTh1', 'ETTh2'], default=['ETTh1', 'ETTh2'])
    p.add_argument('--device')
    p.add_argument('--data-root', default='assets/data')
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--allow-test', action='store_true')
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--variants', nargs='+', choices=['B1', 'B2'], default=['B2'])
    p.add_argument('--initial-checkpoint')
    p.add_argument('--out', required=True)
    from .official import attach_subcommands
    attach_subcommands(sub)
    return parser


def _config_from_args(args):
    overrides = list(args.set)
    if getattr(args, 'allow_real_validation', False):
        overrides.append('strict_synthetic=false')
    for arg, group, key in [
        ('device', 'run', 'device'), ('backbone_manifest', 'backbone', 'manifest'),
        ('train_corpus', 'data', 'train_corpus'), ('validation_corpus', 'data', 'validation_corpus'),
        ('max_updates', 'training', 'max_updates'), ('target_chunk_size', 'training', 'target_chunk_size'),
        ('grad_accum_steps', 'training', 'grad_accum_steps'), ('val_every', 'training', 'val_every'),
        ('save_last_every', 'training', 'save_last_every'), ('validation_mode', 'validation', 'mode'),
        ('selection_source', 'validation', 'selection_source'),
    ]:
        value = getattr(args, arg, None)
        if value is not None:
            overrides.append(f'{group}.{key}={json.dumps(value)}')
    source = getattr(args, 'selection_source', None)
    if source in ['synthetic', 'real']:
        metric = 'context_normalized_mse' if source == 'synthetic' else 'target_train_standardized_mse'
        overrides.append(f'validation.metric={metric}')
    if getattr(args, 'selection_metric', None) is not None:
        overrides.append(f'validation.metric={args.selection_metric}')
    if getattr(args, 'target_devices', None):
        overrides.append(f'run.target_devices={json.dumps(args.target_devices)}')
        if args.device is None:
            overrides.append(f'run.device={json.dumps(args.target_devices[0])}')
    cfg = load_config(args.config, overrides)
    if getattr(args, 'allow_real_validation', False):
        cfg['strict_synthetic'] = False
        cfg['real_validation_opt_out'] = 'Explicit --allow-real-validation requested target-informed selection/monitoring'
    if getattr(args, 'run', None):
        cfg['run']['output_dir'] = args.run
    validate_config(cfg)
    return cfg


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command in ['train', 'profile', 'check-config']:
        config = _config_from_args(args)
        if args.command == 'check-config':
            result = config
        else:
            from . import runner
            result = (runner.train(config, args.run, resume=args.resume)
                      if args.command == 'train' else runner.profile(config, args.out, device=args.device))
    elif args.command == 'validate':
        from .runner import validate_checkpoint
        result = validate_checkpoint(args.checkpoint, args.out, device=args.device)
    elif args.command == 'evaluate':
        from .evaluator import evaluate
        result = evaluate(args.checkpoint, args.datasets, out=args.out, device=args.device,
                          data_root=args.data_root, split=args.split, allow_test=args.allow_test,
                          stride=args.stride, batch_size=args.batch_size, variants=args.variants,
                          initial_checkpoint=args.initial_checkpoint)
    else:
        from .official import run_command
        result = run_command(args)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return result


if __name__ == '__main__':
    main()
