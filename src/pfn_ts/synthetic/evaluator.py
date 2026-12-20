"""Post-training ETTh evaluation without reusing a real-data training loader."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ..engine.repro import atomic_json, sha256_file, state_digest
from ..modules.time import time_feature_dim, time_feature_names
from ..modules.config import module_defaults
from . import checkpoints
from .lengths import resolve_length_pairs


def _check_initial(initial, selected):
    if initial.get('phase') != 'initial' or initial.get('global_update') != 0:
        raise ValueError('B1 requires this fresh run\'s phase=initial, update=0 checkpoint')
    for key in ['train_corpus_sha256', 'validation_corpus_sha256', 'fixed_validation_sha256',
                'real_validation_sha256', 'backbone_identity']:
        if initial.get(key) != selected.get(key):
            raise ValueError(f'Initial checkpoint belongs to a different fresh protocol: {key}')
    for key in ['module', 'policy']:
        initial_group = dict(initial['config'][key])
        selected_group = dict(selected['config'][key])
        if key == 'policy':
            # Historical initial.pt remains unchanged when a run is resumed.
            # New checkpoints persist this formerly implicit default.
            initial_group.setdefault('feature_mode', 'trainable')
            selected_group.setdefault('feature_mode', 'trainable')
        else:
            initial_group = module_defaults(initial_group)
            selected_group = module_defaults(selected_group)
        if initial_group != selected_group:
            raise ValueError(f'Initial checkpoint has a different {key} configuration')
    if initial['config']['run']['seed'] != selected['config']['run']['seed']:
        raise ValueError('Initial checkpoint belongs to a different initialization seed')


def evaluate(path, datasets=('ETTh1', 'ETTh2'), *, out, device=None,
             data_root='assets/data', split='test', allow_test=False, stride=1,
             batch_size=1, variants=('B2',), initial_checkpoint=None,
             context_length=None, task_chunk_size=None, prediction_length=None):
    """The benchmark train std reaches only metric calculation, never the model."""
    if split not in ['val', 'test']:
        raise ValueError('Evaluation split must be val or test')
    if split == 'test' and not allow_test:
        raise PermissionError('Test evaluation requires explicit --allow-test')
    if not datasets or len(set(datasets)) != len(datasets) or any(n not in ['ETTh1', 'ETTh2'] for n in datasets):
        raise ValueError('Choose ETTh1 and/or ETTh2 exactly once')
    if stride < 1 or batch_size < 1:
        raise ValueError('Stride and batch size must be positive')
    for key, value, minimum in [('context_length', context_length, 2),
                                ('prediction_length', prediction_length, 1),
                                ('task_chunk_size', task_chunk_size, 1)]:
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < minimum):
            raise ValueError(f'{key} must be an integer >= {minimum}')
    if not variants or len(set(variants)) != len(variants) or any(v not in ['B1', 'B2'] for v in variants):
        raise ValueError('Fresh evaluation supports B2 and this run\'s initial B1')
    # Importing the registry does not read CSVs. Validate override bounds before IO.
    from ..multidata.data import COLUMNS, SPECS, data_config, read_table
    if context_length is not None or prediction_length is not None:
        for name in datasets:
            data_config(name, data_root, lookback=2 if context_length is None else context_length,
                        horizon=1 if prediction_length is None else prediction_length)
    path, out = Path(path), Path(out)
    for name in datasets:
        for variant in variants:
            if (out / name / f'{variant}_{split}' / 'metrics.json').exists():
                raise FileExistsError(f'Completed evaluation already exists; choose a new --out: {out}')
    model, saved, cfg = checkpoints.load_model(path, device=device)
    eval_lookback = cfg['data']['lookback'] if context_length is None else context_length
    horizon = cfg['data']['horizon'] if prediction_length is None else prediction_length
    for name in datasets:
        data_config(name, data_root, lookback=eval_lookback, horizon=horizon)
    evaluation_overrides = dict(context_length=context_length, task_chunk_size=task_chunk_size)
    if prediction_length is not None:
        evaluation_overrides['prediction_length'] = prediction_length
    provenance = deepcopy(saved.get('provenance', {}))
    strict = bool(cfg.get('strict_synthetic', True))
    if strict and (provenance.get('real_gradient_exposure') or provenance.get('real_selection_exposure')):
        raise ValueError('A strict checkpoint contains real gradient or selection exposure')
    loaded = {'B2': (model, saved, cfg, path)}
    if 'B1' in variants:
        initial_path = Path(initial_checkpoint) if initial_checkpoint else path.parent / 'initial.pt'
        if initial_path.resolve().parent != path.resolve().parent:
            raise ValueError('B1 initial.pt must belong to the same run directory')
        initial_model, initial_saved, initial_cfg = checkpoints.load_model(initial_path, device=device)
        _check_initial(initial_saved, saved)
        loaded['B1'] = (initial_model, initial_saved, initial_cfg, initial_path)

    from ..engine.evaluator import evaluate as evaluate_table

    effective_chunks = {variant: current.chunk if task_chunk_size is None else task_chunk_size
                        for variant, (current, _, _, _) in loaded.items()}
    for variant in variants:
        current = loaded[variant][0]
        check_task_batch = getattr(current.backbone, 'check_task_batch', None)
        if check_task_batch is not None:
            check_task_batch(min(batch_size * 7, effective_chunks[variant]), eval_lookback)
    results = []
    source_hashes = {}
    selected_before = state_digest(model)
    for name in datasets:
        table = read_table(name, data_root, lookback=eval_lookback, horizon=horizon,
                           time_feature_mode=cfg['module'].get('time_feature_mode','relative'),
                           calendar_timezone=cfg['data'].get('calendar_timezone'))
        if table.columns != COLUMNS or table.values.shape[-1] != 7:
            raise ValueError('ETTh evaluation uses the original seven channels, without padding')
        source_hashes[name] = table.file_sha256
        for variant in variants:
            current, state, original_cfg, checkpoint = loaded[variant]
            before = state_digest(current)
            eval_cfg = deepcopy(original_cfg)
            # Real schema is local to evaluation; saved synthetic schema stays intact.
            eval_cfg['data'] = deepcopy(table.cfg)
            eval_cfg['evaluation'].update(stride=stride, batch_size=batch_size,
                                          save_predictions=True, allow_test=allow_test,
                                          log_every_seconds=30)
            eval_cfg['backbone']['task_chunk_size'] = effective_chunks[variant]
            selected_update = state['global_update']
            selection = state.get('selection', {})
            training_provenance = deepcopy(state.get('provenance', {}))
            if original_cfg['validation']['mode'] == 'none':
                qualification = 'Synthetic gradients; checkpoint selection disabled. This is an optimization state, not validation-best.'
            elif strict:
                qualification = ('Strict synthetic gradient and synthetic selection for this run; '
                                 'architecture search and raw PFN pretraining remain separately disclosed.')
            else:
                qualification = ('Strict profile explicitly disabled; real gradient, selection and monitoring '
                                 'exposures and the selected metric are recorded separately.')
            metadata = dict(
                dataset=name, station=SPECS[name].station, variant=variant,
                phase=state['phase'], selected_step=selected_update,
                seed=original_cfg['run']['seed'], train_channels=original_cfg['data']['channels'],
                train_lookback=original_cfg['data']['lookback'], eval_lookback=eval_lookback,
                train_horizon=original_cfg['data']['horizon'], eval_horizon=horizon,
                batch_size=batch_size, task_chunk_size=effective_chunks[variant],
                evaluation_overrides=deepcopy(evaluation_overrides),
                train_length_mode=original_cfg['data'].get('length_mode', 'fixed'),
                train_length_pairs=[list(pair) for pair in resolve_length_pairs(original_cfg['data'])],
                train_channel_mix=original_cfg['data'].get('channel_mix', []),
                eval_channels=7, input_feature_count=(time_feature_dim(original_cfg['module']) +
                                                      7*original_cfg['module']['features_per_variable']),
                time_feature_mode=original_cfg['module'].get('time_feature_mode','relative'),
                time_feature_dim=time_feature_dim(original_cfg['module']),
                time_feature_names=list(time_feature_names(original_cfg['module'])),
                checkpoint_sha256=sha256_file(checkpoint), checkpoint=str(checkpoint),
                target_file_sha256=table.file_sha256,
                backbone=current.backbone.identity(), debug_only=current.backbone.debug_only,
                training_protocol=state.get('fresh_suite'), strict_synthetic=strict,
                training_provenance=training_provenance, selection_provenance=selection,
                train_corpus_sha256=state.get('train_corpus_sha256'),
                validation_corpus_sha256=state.get('validation_corpus_sha256'),
                fixed_validation_sha256=state.get('fixed_validation_sha256'),
                real_validation_sha256=state.get('real_validation_sha256'),
                real_validation_manifest=deepcopy(state.get('real_validation_manifest', {})),
                real_gradient_exposure=training_provenance.get('real_gradient_exposure', []),
                real_selection_exposure=training_provenance.get('real_selection_exposure', []),
                real_monitoring_exposure=training_provenance.get('real_monitoring_exposure', []),
                module_parameter_update_during_evaluation=False,
                fresh_initialization=variant == 'B1',
                model_input_normalization='per-episode observed context only',
                target_train_statistics_used_for_metrics_only=True,
                direct_forecast=True, autoregressive_rollout=False,
                qualification=qualification,
            )
            original_chunk = current.chunk
            try:
                current.chunk = effective_chunks[variant]
                results.append(evaluate_table(current, table, split, eval_cfg,
                                              outdir=out / name / f'{variant}_{split}', metadata=metadata))
            finally:
                current.chunk = original_chunk
            if state_digest(current) != before:
                raise RuntimeError('Evaluation modified model parameters or buffers')
    if state_digest(model) != selected_before:
        raise RuntimeError('Evaluation modified the selected model')
    atomic_json(out / 'evaluation_protocol.json', dict(
        checkpoint=str(path), checkpoint_sha256=sha256_file(path), datasets=list(datasets),
        split=split, allow_test=allow_test, stride=stride, lookback=eval_lookback, horizon=horizon,
        train_lookback=cfg['data']['lookback'], eval_lookback=eval_lookback,
        train_horizon=cfg['data']['horizon'], eval_horizon=horizon,
        batch_size=batch_size, task_chunk_size=effective_chunks['B2'],
        task_chunk_size_by_variant={variant: effective_chunks[variant] for variant in variants},
        evaluation_overrides=deepcopy(evaluation_overrides),
        train_length_mode=cfg['data'].get('length_mode', 'fixed'),
        train_length_pairs=[list(pair) for pair in resolve_length_pairs(cfg['data'])],
        train_channels=cfg['data']['channels'], eval_channels=7, variants=list(variants),
        train_channel_mix=cfg['data'].get('channel_mix', []),
        input_feature_count=time_feature_dim(cfg['module']) + 7*cfg['module']['features_per_variable'],
        time_feature_mode=cfg['module'].get('time_feature_mode','relative'),
        time_feature_dim=time_feature_dim(cfg['module']),
        time_feature_names=list(time_feature_names(cfg['module'])),
        model_state_unchanged=True, training_provenance=provenance,
        selection_provenance=deepcopy(saved.get('selection', {})),
        real_validation_sha256=saved.get('real_validation_sha256'),
        real_validation_manifest=deepcopy(saved.get('real_validation_manifest', {})),
        source_hashes=source_hashes,
        target_train_statistics_used_for_metrics_only=True,
        test_results_used_for_training_or_checkpoint_selection=False,
    ))
    return results
