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
def validation_context(model):
    state = capture_rng()
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)
        restore_rng(state)


def context_normalized_mse(pred, batch, eps=1e-3):
    scale = batch.inputs.z_context.double().std(1, correction=0).float().clamp_min(eps)[:, None]
    return ((pred - batch.target) / scale).square().mean()


def synthetic_metrics(model, fixed, device):
    scores = []
    families = {}
    channel_scores = {}
    length_scores = {}
    group_scores = {}
    entries = fixed.manifest['episodes']
    # Variable shapes use equal length/channel group weights, so additional
    # forecast elements in a long horizon cannot dominate model selection.
    with validation_context(model):
        for i, raw in enumerate(fixed.batches(batch_size=1)):
            batch = raw.to(device)
            pred = model(batch.inputs)
            if pred.shape != batch.target.shape or not torch.isfinite(pred).all():
                raise FloatingPointError('Nonfinite/incorrect synthetic validation prediction')
            score = float(context_normalized_mse(pred, batch, model.cfg['module']['context_std_eps']))
            if not math.isfinite(score):
                raise FloatingPointError('Nonfinite synthetic validation loss')
            family = entries[i]['family']
            scores.append(score)
            families.setdefault(family, []).append(score)
            channels = int(batch.target.shape[-1])
            pair = (int(batch.inputs.z_context.shape[1]), int(batch.target.shape[1]))
            channel_scores.setdefault(channels, []).append(score)
            length_scores.setdefault(pair, []).append(score)
            group_scores.setdefault((*pair, channels), []).append(score)
    if not scores:
        raise ValueError('Synthetic validation needs at least one fixed episode')
    mixed = bool(fixed.manifest.get('channel_mix'))
    variable_lengths = bool(fixed.manifest.get('length_pairs'))
    overall = (float(np.mean([np.mean(values) for values in group_scores.values()]))
               if variable_lengths else float(np.mean([np.mean(values) for values in channel_scores.values()]))
               if mixed else float(np.mean(scores)))
    result = dict(overall=overall,
                families={k: float(np.mean(v)) for k, v in families.items()},
                family_counts={k: len(v) for k, v in families.items()},
                weighting=('equal length/channel groups; equal episodes within each group' if variable_lengths else
                           'equal channel-count groups; equal episodes within each group' if mixed else
                           'uniform forecast elements; equal C,H and uniform episodes'),
                episodes=len(scores), fixed_manifest_sha256=fixed.digest)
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
