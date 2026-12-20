"""Fixed validation, RNG isolation, and independent best/early-stop decisions."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import numpy as np
import torch

from ..engine.checkpoints import capture_rng, restore_rng


@contextmanager
def validation_context(model, cuda_device=None):
    state = capture_rng(cuda_device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)
        restore_rng(state, cuda_device)


def context_normalized_mse(pred, batch, eps=1e-3):
    scale = batch.inputs.z_context.double().std(1, correction=0).float().clamp_min(eps)[:, None]
    return ((pred - batch.target) / scale).square().mean()


def _channel_diagnostics(pred, batch, eps, flat_tolerance=1e-6):
    """Per-channel errors and retrospective flat-outcome labels.

    Channel MSE/MAE are averaged across the forecast horizon before aggregation,
    so each channel-episode contributes once even with mixed forecast lengths.
    """
    context = batch.inputs.z_context
    target = batch.target
    scale = context.double().std(1, correction=0).float().clamp_min(eps)[:, None]
    center = context.mean(1, keepdim=True)
    z_hat, z_true = (pred - center) / scale, (target - center) / scale
    error = pred - target
    asinh_error = torch.asinh(z_hat) - torch.asinh(z_true)
    flat = (context.amax(1) - context.amin(1)) <= flat_tolerance
    persistent = (target - context[:, -1:, :]).abs().amax(1) <= flat_tolerance
    # (batch, channel, metric); one transfer avoids synchronizing once per metric.
    values = torch.stack((error.square().mean(1), error.abs().mean(1),
                          ((error / scale).square()).mean(1),
                          asinh_error.square().mean(1), 0.5 * asinh_error.abs().mean(1),
                          flat.float(), persistent.float()), dim=-1)
    return values.detach().cpu().numpy().reshape(-1, values.shape[-1])


def _summarize_diagnostics(rows):
    names = ('raw_mse', 'raw_mae', 'context_normalized_mse', 'asinh_mse', 'asinh_pinball_0_5')
    output = {}
    for category in ('all', 'flat_release', 'flat_persistent', 'not_flat'):
        selected = [row for row in rows if category == 'all' or
                    (category == 'flat_release' and row[5] and not row[6]) or
                    (category == 'flat_persistent' and row[5] and row[6]) or
                    (category == 'not_flat' and not row[5])]
        if selected:
            values = np.asarray(selected)
            output[category] = {'channel_episodes': len(selected),
                                **{name: float(values[:, i].mean()) for i, name in enumerate(names)}}
        else:
            output[category] = {'channel_episodes': 0}
    return output


def synthetic_metrics(model, fixed, device):
    scores = []
    families = {}
    channel_scores = {}
    length_scores = {}
    group_scores = {}
    calendar_groups = {}
    event_scores = {}
    event_subgroups = {}
    event_exposure = {}
    diagnostics = []
    diagnostics_by_event = {}
    asinh_groups = {}
    asinh_events = {}
    entries = fixed.manifest['episodes']
    conditional_diagnostics = None
    narrow_diagnostics = None
    episode_prior = fixed.manifest.get('format') == 'pfn-ts-episode-prior-validation-v1'
    if getattr(getattr(fixed, 'bank', None), 'narrow_shift', {}).get('enabled'):
        from .narrow_shift_validation import NarrowShiftDiagnostics
        narrow_diagnostics = NarrowShiftDiagnostics()
    if fixed.manifest.get('format') == 'pfn-ts-conditional-validation-v1':
        from .conditional_validation import ConditionalDiagnostics
        conditional_diagnostics = ConditionalDiagnostics()
    if episode_prior or fixed.manifest.get('format') == 'pfn-ts-conditional-validation-v2':
        from .conditional_v2_validation import ConditionalV2Diagnostics
        conditional_diagnostics = ConditionalV2Diagnostics()
    # Variable shapes use equal length/channel group weights, so additional
    # forecast elements in a long horizon cannot dominate model selection.
    with validation_context(model, device if episode_prior else None):
        for i, raw in enumerate(fixed.batches(batch_size=1)):
            batch = raw.to(device)
            pred = model(batch.inputs)
            if pred.shape != batch.target.shape or not torch.isfinite(pred).all():
                raise FloatingPointError('Nonfinite/incorrect synthetic validation prediction')
            score = float(context_normalized_mse(pred, batch, model.cfg['module']['context_std_eps']))
            if not math.isfinite(score):
                raise FloatingPointError('Nonfinite synthetic validation loss')
            family = entries[i]['family']
            if conditional_diagnostics is not None and entries[i].get('evaluation_pool') != 'raw':
                conditional_diagnostics.add(pred, batch, entries[i], model.cfg['module']['context_std_eps'])
            if narrow_diagnostics is not None:
                narrow_diagnostics.add(pred, batch, entries[i], model.cfg['module']['context_std_eps'])
            scores.append(score)
            families.setdefault(family, []).append(score)
            channels = int(batch.target.shape[-1])
            pair = (int(batch.inputs.z_context.shape[1]), int(batch.target.shape[1]))
            channel_scores.setdefault(channels, []).append(score)
            length_scores.setdefault(pair, []).append(score)
            group_scores.setdefault((*pair, channels), []).append(score)
            stratum = entries[i].get('calendar_stratum')
            if stratum is not None:
                calendar_groups.setdefault(stratum, {}).setdefault((*pair, channels), []).append(score)
            event_family = entries[i].get('event_family')
            rows = _channel_diagnostics(pred, batch, model.cfg['module']['context_std_eps']).tolist()
            diagnostics.extend(rows)
            asinh_score = float(np.mean([row[3] for row in rows]))
            asinh_groups.setdefault((*pair, channels), []).append(asinh_score)
            if event_family is not None:
                diagnostics_by_event.setdefault(event_family, []).extend(rows)
                asinh_events.setdefault(event_family, {}).setdefault((*pair, channels), []).append(asinh_score)
            if event_family is not None:
                event_scores.setdefault(event_family, {}).setdefault((*pair, channels), []).append(score)
                event = entries[i].get('event_stats') or {}
                counts = event_exposure.setdefault(event_family, {'episodes': 0})
                counts['episodes'] += 1
                for key in ('no_affected_values', 'context_affected', 'active_at_context_end',
                            'release_in_horizon', 'persists_to_horizon_end', 'future_only_onset'):
                    counts[key] = counts.get(key, 0) + int(bool(event.get(key, False)))
                subgroup = 'release_in_horizon' if event.get('release_in_horizon') else 'no_release_in_horizon'
                event_subgroups.setdefault(event_family, {}).setdefault(subgroup, []).append(score)
    if not scores:
        raise ValueError('Synthetic validation needs at least one fixed episode')
    mixed = bool(fixed.manifest.get('channel_mix'))
    variable_lengths = bool(fixed.manifest.get('length_pairs'))
    overall = (float(np.mean([np.mean(values) for values in group_scores.values()]))
               if variable_lengths else float(np.mean([np.mean(values) for values in channel_scores.values()]))
               if mixed else float(np.mean(scores)))
    event_result = None
    if event_scores:
        from .event_validation import WEIGHTS
        weights = fixed.manifest['event_weights'] if conditional_diagnostics is not None else WEIGHTS
        if set(event_scores) != set(weights):
            raise ValueError('Fixed event panel does not cover all weighted strata')
        event_result = {family: float(np.mean([np.mean(values) for values in groups.values()]))
                        for family, groups in event_scores.items()}
        overall = sum(weights[name] * event_result[name] for name in weights)
    result = dict(overall=overall,
                families={k: float(np.mean(v)) for k, v in families.items()},
                family_counts={k: len(v) for k, v in families.items()},
                weighting=('equal length/channel groups; equal episodes within each group' if variable_lengths else
                           'equal channel-count groups; equal episodes within each group' if mixed else
                           'uniform forecast elements; equal C,H and uniform episodes'),
                episodes=len(scores), fixed_manifest_sha256=fixed.digest)
    if asinh_events:
        from .event_validation import WEIGHTS
        weights = fixed.manifest['event_weights'] if conditional_diagnostics is not None else WEIGHTS
        asinh_event_scores = {family: float(np.mean([np.mean(values) for values in groups.values()]))
                              for family, groups in asinh_events.items()}
        asinh_overall = sum(weights[name] * asinh_event_scores[name] for name in weights)
    else:
        asinh_event_scores = {}
        if variable_lengths:
            asinh_overall = float(np.mean([np.mean(values) for values in asinh_groups.values()]))
        elif mixed:
            channels = sorted({channel for (_, _, channel) in asinh_groups})
            asinh_overall = float(np.mean([
                np.mean([value for (_, _, c), values in asinh_groups.items() if c == channel for value in values])
                for channel in channels]))
        else:
            asinh_overall = float(np.mean([value for values in asinh_groups.values() for value in values]))
    result['loss_study_diagnostics'] = {
        'description': 'Diagnostic scores are channel-episode macro means (horizon averaged per channel). '
                       'Future target supplies validation errors and retrospective flat outcome labels; '
                       'flat outcome labels are not used for checkpoint selection. '
                       'selection_asinh_mse follows the existing overall group/family weighting.',
        'flat_tolerance_raw_units': 1e-6,
        'flat_definition': 'context max - min <= tolerance',
        'persistent_definition': 'all future targets within tolerance of last context value',
        'selection_asinh_mse': asinh_overall,
        'selection_asinh_mse_event_families': asinh_event_scores,
        'all_families': _summarize_diagnostics(diagnostics),
        'event_families': {family: _summarize_diagnostics(rows)
                           for family, rows in diagnostics_by_event.items()},
    }
    if event_result is not None:
        result.update(event_families=event_result, event_weights=dict(weights),
                      event_exposure_counts=event_exposure,
                      event_release_subgroups={family: {name: {'mean_mse': float(np.mean(values)),
                                                                  'episodes': len(values)}
                                                         for name, values in groups.items()}
                                               for family, groups in event_subgroups.items()},
                      weighting='fixed event-family weights; equal length/channel groups within each family; '
                                'equal episodes within each group; challenge mixture, not test distribution')
        if episode_prior:
            result['selection_strata'] = {
                'quiet' if name == 'clean' else name: score for name, score in event_result.items()}
    if conditional_diagnostics is not None:
        result['conditional_event_diagnostics'] = conditional_diagnostics.result()
    if narrow_diagnostics is not None:
        result['narrow_shift_diagnostics'] = narrow_diagnostics.result()
    if calendar_groups:
        if set(calendar_groups) != {'original', 'augmented'}:
            raise ValueError('Calendar-coherent validation must contain original and augmented strata')
        original, augmented = calendar_groups['original'], calendar_groups['augmented']
        if (set(original) != set(augmented)
                or any(len(original[key]) != len(augmented[key]) for key in original)):
            raise ValueError('Calendar-coherent strata must have paired length/channel counts')
        result['calendar_strata'] = {
            name: dict(overall=float(np.mean([np.mean(values) for values in groups.values()])),
                       episodes=sum(map(len, groups.values())),
                       length_channels={f'{L}-{H}-C{C}': float(np.mean(values))
                                        for (L, H, C), values in groups.items()})
            for name, groups in calendar_groups.items()}
    if mixed:
        result['channels'] = {
            str(c): (float(np.mean([np.mean(v) for (_, _, channel), v in group_scores.items() if channel == c]))
                     if variable_lengths else float(np.mean(values)))
            for c, values in channel_scores.items()}
        result['channel_episode_counts'] = {str(c): len(values) for c, values in channel_scores.items()}
    if variable_lengths:
        result['lengths'] = {
            f'{L}-{H}': float(np.mean([np.mean(v) for (l, h, _), v in group_scores.items()
                                      if (l, h) == (L, H)])) for L, H in length_scores}
        result['length_episode_counts'] = {f'{L}-{H}': len(values) for (L, H), values in length_scores.items()}
        if mixed:
            result['length_channels'] = {
                f'{L}-{H}': {str(c): float(np.mean(values)) for (l, h, c), values in group_scores.items()
                             if (l, h) == (L, H)} for L, H in length_scores}
            result['length_channel_episode_counts'] = {
                f'{L}-{H}': {str(c): len(values) for (l, h, c), values in group_scores.items()
                             if (l, h) == (L, H)} for L, H in length_scores}
    return result


def real_metrics(model, cfg):
    if cfg['strict_synthetic']:
        raise PermissionError('strict_synthetic prohibits opening real validation CSVs')
    # This import and all real-table construction are exclusive to explicit opt-out.
    from ..multidata.data import read_table
    from ..multidata.runner import evaluate
    opts = cfg['validation']
    scores = {}
    with validation_context(model):
        for name in opts['real_datasets']:
            table = read_table(name, opts['real_data_root'], cfg['data']['lookback'], cfg['data']['horizon'],
                               time_feature_mode=cfg['module'].get('time_feature_mode','relative'),
                           calendar_timezone=cfg['data'].get('calendar_timezone'))
            expected = getattr(model, '_fresh_real_validation_manifest', None)
            if expected is not None and _real_table_identity(table, cfg) != expected[name]:
                raise ValueError(f'Real validation data/metric/origins changed: {name}')
            eval_cfg = deepcopy(cfg)
            eval_cfg['data'] = deepcopy(table.cfg)
            scores[name] = evaluate(model, table, name, eval_cfg, split='val',
                                    stride=opts.get('real_stride', 1),
                                    max_origins=opts.get('real_max_origins', 240))['mse']
    if not scores:
        raise ValueError('Real validation requires explicitly named datasets')
    return dict(overall=float(np.mean(list(scores.values()))), datasets=scores,
                weighting='macro average of separately standardized real datasets')


def _real_table_identity(table, cfg):
    from ..data.episodes import EpisodeDataset
    from ..multidata.data import stratified_origins
    opts = cfg['validation']
    ds = stratified_origins(EpisodeDataset(table, 'val', stride=opts.get('real_stride', 1)),
                           opts.get('real_max_origins', 240))
    return dict(data_manifest=table.manifest(), origins=list(ds.origins),
                lookback=ds.L, horizon=ds.H, stride=opts.get('real_stride', 1),
                max_origins=opts.get('real_max_origins', 240), metric='target_train_standardized_mse')


def real_validation_identity(cfg):
    if cfg['strict_synthetic']:
        raise PermissionError('Strict synthetic process cannot construct real validation identity')
    from ..multidata.data import read_table
    identities = {}
    for name in cfg['validation']['real_datasets']:
        table = read_table(name, cfg['validation']['real_data_root'],
                           cfg['data']['lookback'], cfg['data']['horizon'],
                           time_feature_mode=cfg['module'].get('time_feature_mode','relative'),
                           calendar_timezone=cfg['data'].get('calendar_timezone'))
        identities[name] = _real_table_identity(table, cfg)
    digest = hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
    return identities, digest


def evaluate_validation(model, cfg, fixed=None):
    opts = cfg['validation']
    mode = opts['mode']
    if cfg['strict_synthetic'] and mode in ('real', 'both'):
        raise PermissionError('real/both validation requires explicit strict_synthetic=false')
    result = {}
    if mode in ('synthetic', 'both'):
        if fixed is None:
            raise ValueError('An independent fixed synthetic validation manifest is required')
        result['synthetic'] = synthetic_metrics(model, fixed, cfg['run']['device'])
    if mode in ('real', 'both'):
        result['real'] = real_metrics(model, cfg)
    source = opts.get('selection_source')
    result['selection_source'] = source if mode != 'none' else None
    result['selection_metric'] = result[source]['overall'] if mode != 'none' else None
    selection = opts.get('metric')
    if selection == 'asinh_mse':
        if source != 'synthetic' or mode not in ('synthetic', 'both'):
            raise ValueError('validation.metric=asinh_mse requires synthetic validation selection')
        result['selection_metric'] = result['synthetic']['loss_study_diagnostics']['selection_asinh_mse']
        result['selection_metric_name'] = 'asinh_mse'
    return result


class SelectionController:
    """Actual finite minimum for best; separate min_delta anchor for patience."""
    def __init__(self, early_stopping, enabled_selection=True, state=None):
        self.early = deepcopy(early_stopping)
        self.enabled_selection = enabled_selection
        self.state = dict(best_metric=None, best_update=None, best_phase=None,
                          validation_count=0, last_validation_update=None,
                          early_stopping_anchor=None, early_stopping_bad_count=0)
        if state is not None:
            self.state.update(deepcopy(state))

    def observe(self, metric, update):
        if not self.enabled_selection:
            raise ValueError('Selection is disabled in validation.mode=none')
        if self.state['last_validation_update'] == update:
            raise ValueError('Duplicate validation for the same global update')
        if metric is None or not math.isfinite(float(metric)):
            raise FloatingPointError('Selection metric must be finite; NaN is a fatal failure')
        metric = float(metric)
        s = self.state
        improved = s['best_metric'] is None or metric < s['best_metric']
        if improved:
            s.update(best_metric=metric, best_update=int(update),
                     best_phase='initial' if update == 0 else 'trained')
        anchor = s['early_stopping_anchor']
        significant = anchor is None or metric < anchor - self.early['min_delta']
        if significant:
            s['early_stopping_anchor'] = metric
            s['early_stopping_bad_count'] = 0
        else:
            s['early_stopping_bad_count'] += 1
        s['validation_count'] += 1
        s['last_validation_update'] = int(update)
        stopped = bool(self.early['enabled'] and
                       s['early_stopping_bad_count'] >= self.early['patience_validations'])
        return improved, stopped
