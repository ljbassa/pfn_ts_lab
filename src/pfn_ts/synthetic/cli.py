"""Full-channel synthetic training, selective adaptation, and strict same-run resume."""
from __future__ import annotations

import argparse
import json

from .config import load_config, validate_config, normalize_config, apply_overrides

DEFAULT_CONFIG = 'configs/experiment/synthetic_full160.yaml'


def _length_pair(value):
    parts = value.split('-')
    try:
        pair = tuple(int(part) for part in parts)
    except ValueError:
        pair = ()
    if len(pair) != 2 or any(length < 1 for length in pair):
        raise argparse.ArgumentTypeError('Length pairs must be positive CONTEXT-HORIZON values, '
                                         'for example 96-96 or 672-192')
    return pair


def _configuration_arguments(parser):
    parser.add_argument('--config', help='YAML/JSON config; defaults to checkpoint config on resume/init-from, '
                        f'otherwise {DEFAULT_CONFIG}')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    parser.add_argument('--device')
    parser.add_argument('--target-devices', nargs=2, metavar=('PRIMARY', 'WORKER'),
                        help='Split frozen-PFN targets across two GPUs; preserves batch and chunk order')
    parser.add_argument('--backbone-manifest')
    parser.add_argument('--length-mode', choices=['fixed', 'short', 'long', 'both', 'custom'],
                        help='Training context/horizon mixture: fixed uses config lookback/horizon; '
                             'short=96-96,96-192,96-336; long=256-96,672-192; both combines them')
    parser.add_argument('--length-pairs', nargs='+', type=_length_pair, metavar='CONTEXT-HORIZON',
                        help='Explicit context/horizon pairs, e.g. 96-96 672-192; '
                             'selects custom mode unless --length-mode custom is provided')


def build_parser():
    parser = argparse.ArgumentParser(description='Full-channel TimePFN-prior training with selectable features/backbone adaptation')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train', help='Train from scratch, initialize selected checkpoint parts, or resume the same run')
    _configuration_arguments(p)
    p.add_argument('--run', required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--resume', help='Continue optimizer, sampler and update state in the same run')
    source.add_argument('--init-from', help='Initialize weights from a trusted run checkpoint; start a new run at update 0')
    p.add_argument('--load-parts', choices=['both', 'features', 'backbone'],
                   help='Weights to initialize with --init-from (default: both); use features when replacing the backbone')
    p.add_argument('--start-cosine-decay', action='store_true',
                   help='Explicitly switch a constant-LR resume to cosine decay, from the saved '
                        'update to --max-updates; preserve optimizer/sampler/selection state')
    p.add_argument('--cosine-min-lr', type=float,
                   help='Final LR for --start-cosine-decay (default: 1e-5)')
    p.add_argument('--retune-task-chunks', action='store_true',
                   help='Explicitly change only training/validation task chunk sizes on same-run '
                        'resume with frozen native LimiX and zero frontend dropout; archive prior state')
    p.add_argument('--train-corpus')
    p.add_argument('--validation-corpus')
    p.add_argument('--max-updates', '--updates', dest='max_updates', type=int,
                   help='Total optimizer-step budget; --updates is a compatibility alias')
    p.add_argument('--max-runtime-hours', type=float,
                   help='Wall-time budget for this invocation, including initialization; '
                        'finishes the current update and final validation before saving')
    p.add_argument('--target-chunk-size', type=int)
    p.add_argument('--grad-accum-steps', type=int)
    p.add_argument('--val-every', type=int)
    p.add_argument('--save-last-every', type=int)
    p.add_argument('--validation-mode', choices=['synthetic', 'real', 'both', 'none'])
    p.add_argument('--selection-source', choices=['synthetic', 'real', 'none'])
    p.add_argument('--selection-metric', choices=['context_normalized_mse', 'target_train_standardized_mse'])
    p.add_argument('--allow-real-validation', action='store_true',
                   help='Explicit strict-synthetic opt-out for a target-informed protocol')
    p = sub.add_parser('initialize', help='Transfer checkpoint weights and save update-zero checkpoints before any training')
    _configuration_arguments(p)
    p.add_argument('--run', required=True, help='New run directory; later continue with train --resume RUN/last.pt')
    p.add_argument('--init-from', required=True, help='Trusted source run checkpoint for weight transfer')
    p.add_argument('--load-parts', choices=['both', 'features', 'backbone'], default='features',
                   help='Weights to transfer (default: features); target config selects the new backbone and training policy')
    p = sub.add_parser('profile', help='One optimizer update with one microbatch at configured C; ignores accumulation')
    _configuration_arguments(p)
    p.add_argument('--out', required=True)
    p = sub.add_parser('validate', help='Recompute fixed synthetic validation after training')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--device')
    p.add_argument('--out', required=True)
    p = sub.add_parser('diagnose-channels',
                       help='Read-only paired full/subset synthetic validation, including this run\'s initial state')
    p.add_argument('--checkpoints', nargs='+', required=True,
                   help='This run\'s initial.pt and one or more trained checkpoints; copied before evaluation')
    p.add_argument('--out', required=True, help='New empty diagnostic directory')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--subset-channels', type=int, default=7)
    p.add_argument('--channel-seed', type=int, default=910007)
    p.add_argument('--task-chunk-size', type=int, default=1)
    p.add_argument('--max-episodes', type=int, default=0,
                   help='0 evaluates all fixed episodes; a positive limit is a stratified probe')
    p.add_argument('--cuda-memory-fraction', type=float, default=0.10,
                   help='PyTorch GPU allocator cap for this process; default 0.10, with 8 GiB free reserve')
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
    p.add_argument('--context-length', '--lookback', dest='context_length', type=int,
                   help='Observed rows per evaluation episode; defaults to the saved training lookback')
    p.add_argument('--prediction-length', '--horizon', dest='prediction_length', type=int,
                   help='Future rows per evaluation episode; defaults to the saved training horizon')
    p.add_argument('--task-chunk-size', type=int,
                   help='Evaluation-only PFN task batch size; defaults to the saved backbone setting')
    p.add_argument('--variants', nargs='+', choices=['B1', 'B2'], default=['B2'])
    p.add_argument('--initial-checkpoint')
    p.add_argument('--out', required=True)
    from .official import attach_subcommands
    attach_subcommands(sub)
    return parser


def _config_from_args(args):
    if getattr(args, 'load_parts', None) is not None and not getattr(args, 'init_from', None):
        raise ValueError('--load-parts requires --init-from')
    if getattr(args, 'start_cosine_decay', False) and not getattr(args, 'resume', None):
        raise ValueError('--start-cosine-decay requires --resume')
    if getattr(args, 'retune_task_chunks', False) and not getattr(args, 'resume', None):
        raise ValueError('--retune-task-chunks requires --resume')
    if (getattr(args, 'cosine_min_lr', None) is not None and
            not getattr(args, 'start_cosine_decay', False)):
        raise ValueError('--cosine-min-lr requires --start-cosine-decay')
    overrides = list(args.set)
    length_mode = getattr(args, 'length_mode', None)
    length_pairs = getattr(args, 'length_pairs', None)
    if length_pairs is not None:
        if length_mode not in (None, 'custom'):
            raise ValueError('--length-pairs requires --length-mode custom (or no --length-mode)')
        length_mode = 'custom'
        overrides.append(f'data.length_pairs={json.dumps(length_pairs)}')
    if length_mode is not None:
        overrides.append(f'data.length_mode={json.dumps(length_mode)}')
        if length_mode != 'custom':
            # An explicit preset replaces custom pairs inherited from a config
            # or initialization checkpoint, like other CLI configuration flags.
            overrides.append('data.length_pairs=[]')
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
    if getattr(args, 'resume', None) and args.config is None:
        from .checkpoints import read
        cfg = normalize_config(apply_overrides(normalize_config(read(args.resume)['config']), overrides))
    elif getattr(args, 'init_from', None) and args.config is None:
        from .checkpoints import read_initialization
        cfg = normalize_config(apply_overrides(normalize_config(read_initialization(args.init_from)['config']), overrides))
    else:
        cfg = load_config(args.config or DEFAULT_CONFIG, overrides)
    if getattr(args, 'allow_real_validation', False):
        cfg['strict_synthetic'] = False
        cfg['real_validation_opt_out'] = 'Explicit --allow-real-validation requested target-informed selection/monitoring'
    if getattr(args, 'run', None):
        cfg['run']['output_dir'] = args.run
    validate_config(cfg)
    return cfg


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command in ['train', 'initialize', 'profile', 'check-config']:
        config = _config_from_args(args)
        if args.command == 'check-config':
            result = config
        else:
            from . import runner
            if args.command == 'initialize':
                result = runner.train(config, args.run, init_from=args.init_from,
                                      load_parts=args.load_parts, initialize_only=True)
            elif args.command == 'train':
                execution = ({} if args.max_runtime_hours is None else
                             {'max_runtime_hours': args.max_runtime_hours})
                if args.start_cosine_decay:
                    execution.update(start_cosine_decay=True, cosine_min_lr=args.cosine_min_lr)
                if args.retune_task_chunks:
                    execution['retune_task_chunks'] = True
                if args.init_from:
                    execution.update(init_from=args.init_from, load_parts=args.load_parts or 'both')
                result = runner.train(config, args.run, resume=args.resume, **execution)
            else:
                result = runner.profile(config, args.out, device=args.device)
    elif args.command == 'validate':
        from .runner import validate_checkpoint
        result = validate_checkpoint(args.checkpoint, args.out, device=args.device)
    elif args.command == 'diagnose-channels':
        from .channel_diagnostic import evaluate_channels
        result = evaluate_channels(
            args.checkpoints, out=args.out, device=args.device,
            subset_channels=args.subset_channels, channel_seed=args.channel_seed,
            task_chunk_size=args.task_chunk_size, max_episodes=args.max_episodes,
            cuda_memory_fraction=args.cuda_memory_fraction)
    elif args.command == 'evaluate':
        from .evaluator import evaluate
        length_overrides = ({} if args.prediction_length is None else
                            {'prediction_length': args.prediction_length})
        result = evaluate(args.checkpoint, args.datasets, out=args.out, device=args.device,
                          data_root=args.data_root, split=args.split, allow_test=args.allow_test,
                          stride=args.stride, batch_size=args.batch_size, variants=args.variants,
                          initial_checkpoint=args.initial_checkpoint,
                          context_length=args.context_length, task_chunk_size=args.task_chunk_size,
                          **length_overrides)
    else:
        from .official import run_command
        result = run_command(args)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return result


if __name__ == '__main__':
    main()
