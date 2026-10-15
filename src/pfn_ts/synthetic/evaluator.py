"""Post-training ETTh evaluation without reusing a real-data training loader."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ..engine.repro import atomic_json, sha256_file, state_digest
from . import checkpoints


def _check_initial(initial, selected):
    if initial.get('phase') != 'initial' or initial.get('global_update') != 0:
        raise ValueError('B1 requires this fresh run\'s phase=initial, update=0 checkpoint')
    for key in ['train_corpus_sha256', 'validation_corpus_sha256', 'fixed_validation_sha256',
                'real_validation_sha256', 'backbone_identity']:
        if initial.get(key) != selected.get(key):
            raise ValueError(f'Initial checkpoint belongs to a different fresh protocol: {key}')
    for key in ['module', 'policy']:
        if initial['config'][key] != selected['config'][key]:
            raise ValueError(f'Initial checkpoint has a different {key} configuration')
    if initial['config']['run']['seed'] != selected['config']['run']['seed']:
        raise ValueError('Initial checkpoint belongs to a different initialization seed')


def evaluate(path, datasets=('ETTh1', 'ETTh2'), *, out, device=None,
             data_root='assets/data', split='test', allow_test=False, stride=1,
             batch_size=1, variants=('B2',), initial_checkpoint=None):
    """The benchmark train std reaches only metric calculation, never the model."""
    if split not in ['val', 'test']:
        raise ValueError('Evaluation split must be val or test')
    if split == 'test' and not allow_test:
        raise PermissionError('Test evaluation requires explicit --allow-test')
    if not datasets or len(set(datasets)) != len(datasets) or any(n not in ['ETTh1', 'ETTh2'] for n in datasets):
        raise ValueError('Choose ETTh1 and/or ETTh2 exactly once')
    if stride < 1 or batch_size < 1:
        raise ValueError('Stride and batch size must be positive')
    if not variants or len(set(variants)) != len(variants) or any(v not in ['B1', 'B2'] for v in variants):
        raise ValueError('Fresh evaluation supports B2 and this run\'s initial B1')
    path, out = Path(path), Path(out)
    for name in datasets:
        for variant in variants:
            if (out / name / f'{variant}_{split}' / 'metrics.json').exists():
                raise FileExistsError(f'Completed evaluation already exists; choose a new --out: {out}')
    model, saved, cfg = checkpoints.load_model(path, device=device)
    if cfg['data']['lookback'] != 96 or cfg['data']['horizon'] != 96:
        raise ValueError('Final ETTh profile requires L=96 and H=96')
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

    # Real CSV code is imported only in this explicit, separate evaluator process.
    from ..multidata.data import COLUMNS, SPECS, read_table
    from ..engine.evaluator import evaluate as evaluate_table

    results = []
    source_hashes = {}
    selected_before = state_digest(model)
    for name in datasets:
        table = read_table(name, data_root, lookback=96, horizon=96)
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
                                          save_predictions=True, allow_test=allow_test)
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
                eval_channels=7, input_feature_count=(1 + 2*len(original_cfg['module']['periods_hours']) +
                                                      7*original_cfg['module']['features_per_variable']),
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
            results.append(evaluate_table(current, table, split, eval_cfg,
                                          outdir=out / name / f'{variant}_{split}', metadata=metadata))
            if state_digest(current) != before:
                raise RuntimeError('Evaluation modified model parameters or buffers')
    if state_digest(model) != selected_before:
        raise RuntimeError('Evaluation modified the selected model')
    atomic_json(out / 'evaluation_protocol.json', dict(
        checkpoint=str(path), checkpoint_sha256=sha256_file(path), datasets=list(datasets),
        split=split, allow_test=allow_test, stride=stride, lookback=96, horizon=96,
        train_channels=cfg['data']['channels'], eval_channels=7, variants=list(variants),
        model_state_unchanged=True, training_provenance=provenance,
        selection_provenance=deepcopy(saved.get('selection', {})),
        real_validation_sha256=saved.get('real_validation_sha256'),
        real_validation_manifest=deepcopy(saved.get('real_validation_manifest', {})),
        source_hashes=source_hashes,
        target_train_statistics_used_for_metrics_only=True,
        test_results_used_for_training_or_checkpoint_selection=False,
    ))
    return results
