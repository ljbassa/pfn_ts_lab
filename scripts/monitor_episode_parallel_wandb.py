#!/usr/bin/env python
"""Mirror a running episode-parallel experiment to W&B without importing training code."""
import argparse
from collections import deque
import fcntl
import json
import math
import netrc
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import time
from urllib.parse import urlparse

import requests
import wandb

ARM_NAMES = {
    'a': 'A · Frozen LimiX',
    'b': 'B · Scheduled LimiX unfreeze',
    'attention': 'LiMiX · Feature + sample attention',
    'sample_attention': 'LiMiX · Sample attention only',
    'lora': 'LiMiX · LoRA feature r4 + sample r8',
    'sample_lora': 'LiMiX · LoRA sample only r8 α16',
}


def replace_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


class JsonlTail:
    def __init__(self, path, lineage=False):
        self.path, self.lineage, self.offset = path, lineage, 0

    def read(self):
        if not self.path.is_file():
            return
        with self.path.open('rb') as stream:
            if stream.seek(0, os.SEEK_END) < self.offset:
                self.offset = 0
            stream.seek(self.offset)
            while line := stream.readline():
                if not line.endswith(b'\n'):
                    break
                self.offset = stream.tell()
                if not line.startswith(b'{'):
                    continue
                if self.lineage:
                    # Only the scalar prefix is published. Skip per-episode lineage.
                    prefix, separator, _ = line.partition(b',"microbatches":')
                    if separator:
                        line = prefix + b'}'
                yield json.loads(line)


def training_metrics(row, clip, prefix):
    norm, loss = row['grad_norm'], row['loss']
    scale = min(1., clip / (norm + 1e-6))
    return {
        f'{prefix}/normalized_mse': loss,
        f'{prefix}/log10_normalized_mse': math.log10(max(loss, 1e-30)),
        f'{prefix}/grad_norm_preclip': norm,
        f'{prefix}/grad_norm_postclip': norm * scale,
        f'{prefix}/clip_scale': scale,
        f'{prefix}/frontend_lr': row['lr']['new_modules'],
        f'{prefix}/limix_lr': row['lr'].get('backbone', 0.),
        f'{prefix}/limix_trainable': int(row['phase'] == 'joint' and row.get('joint_policy') != 'lora'),
    }


def sample_mix_metrics(row):
    """Reduce local lineage to fixed, numeric charts. Never publish individual records."""
    batches = row['microbatches']
    tasks = [pair[0][0]['task'] for pair in batches]
    episodes = [ep for pair in batches for rank in pair for ep in rank]
    active = [ep for ep in episodes if ep['kind'] == 'active']
    families = ('transient_shock', 'permanent_shift', 'amplitude_suppression',
                'observed_hold', 'global_observed_hold')
    return {
        **{f'sampling/{suite}_microbatches': sum(task['suite'] == suite for task in tasks)
           for suite in ('time', 'gift', 'fev')},
        **{f'sampling/{kind}_episodes': row['quota'][kind] for kind in ('raw', 'natural', 'active')},
        **{f'sampling/active_{name}': sum(ep['family'] == name for ep in active) for name in families},
        'sampling/natural_visible_events': sum(ep['visible_active'] for ep in episodes if ep['kind'] == 'natural'),
        'sampling/context96_fraction': sum(t['L'] == 96 for t in tasks) / len(tasks),
        'sampling/max_horizon': max(t['H'] for t in tasks),
        'sampling/max_channels': max(t['C'] for t in tasks),
        'sampling/long_bank_episodes': sum(ep['bank_length'] == 2048 for ep in episodes),
    }


def validation_metrics(record):
    synth = record['synthetic']
    natural = synth['conditional_event_diagnostics']['natural_pool']
    return {
        'validation/weighted_normalized_mse': record['selection_metric'],
        'validation/best_weighted_normalized_mse': record['selection']['best_metric'],
        'validation/best_update': record['selection']['best_update'],
        'validation/natural_normalized_mse': natural['normalized_mse'],
        'validation/episodes': synth['episodes'],
        **{f'validation_strata/{key}': value for key, value in synth['selection_strata'].items()},
    }


def gpu_metrics(devices):
    fields = 'index,utilization.gpu,memory.used,memory.total'
    try:
        result = subprocess.run(
            ['nvidia-smi', '-i', devices, '--query-gpu=' + fields, '--format=csv,noheader,nounits'],
            check=True, capture_output=True, text=True, timeout=5)
        metrics = {}
        for line in result.stdout.splitlines():
            index, utilization, used, total = (int(x.strip()) for x in line.split(','))
            metrics[f'gpu/{index}_utilization_pct'] = utilization
            metrics[f'gpu/{index}_memory_used_gib'] = used / 1024
            metrics[f'gpu/{index}_memory_pct'] = 100 * used / total
        return metrics
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def api_key(host):
    if value := os.environ.get('WANDB_API_KEY'):
        return value
    try:
        auth = netrc.netrc(os.environ.get('NETRC')).authenticators(host)
    except (OSError, netrc.NetrcParseError):
        return None
    return auth[2] if auth else None


def private_destination(base_url, key, entity, project):
    def graph(query, variables=None):
        response = requests.post(
            base_url.rstrip('/') + '/graphql', auth=('api', key),
            json={'query': query, 'variables': variables or {}}, timeout=15)
        body = response.json()
        if body.get('errors'):
            raise RuntimeError(body['errors'][0]['message'])
        response.raise_for_status()
        return body['data']

    lookup = """query($name:String!, $entity:String!) {
        project(name:$name, entityName:$entity) { access }
    }"""
    target = graph(lookup, {'name': project, 'entity': entity})['project']
    if target is None:
        create = 'mutation($input:UpsertModelInput!) { upsertModel(input:$input) { project { access } } }'
        settings = {'name': project, 'entityName': entity, 'access': 'PRIVATE'}
        target = graph(create, {'input': settings})['upsertModel']['project']
    if not target or str(target['access']).upper() not in {'PRIVATE', 'RESTRICTED'}:
        raise ValueError('The requested W&B project must be private or restricted')
    return entity


class Publisher:
    def __init__(self, args, storage, mode, entity=None, key=None):
        self.directory = args.root / args.arm
        self.log_path = args.root / f'{args.arm}.log'
        self.track_mix = args.arm == 'sample_lora'
        self.lineage = JsonlTail(self.directory / 'episode_lineage.jsonl', lineage=not self.track_mix)
        self.logs = JsonlTail(self.log_path)
        self.cfg = json.loads((self.directory / 'config.json').read_text())
        tr = self.cfg['training']
        self.clip = tr['clip_grad_norm']
        self.episodes = 2 * tr['batch_size'] * tr['grad_accum_steps']
        self.window = deque(maxlen=50)
        options = self.cfg['episode_parallel']
        self.started = (self.directory / 'config.json').stat().st_mtime
        launch = json.loads((args.root / 'launch.json').read_text())[args.arm]
        self.start_update = launch.get('fork_update', 0)
        self.lora = self.cfg['backbone'].get('lora')
        self.last_sample = None
        self.lineage_update = self.live_update = 0
        self.training_status = 'training'
        name = ARM_NAMES[args.arm]
        self.target_cap = 8 if options.get('benchmark_input') else None
        additional_config = {}
        if self.target_cap:
            additional_config.update(joint_policy=options['joint_policy'],
                                     target_cap=self.target_cap, synthetic_only=True,
                                     task_suites=['TIME', 'GIFT', 'fev'])
        if self.track_mix:
            if 'feature_attention' in self.lora:
                raise ValueError('sample_lora requires sample-only attention adapters')
            additional_config.update(attention_scope='sample_only', temporal_frontend_trainable=True,
                                     prior_per_rank=['raw', 'raw', 'natural', 'active'],
                                     context96_fraction=.9, short_contexts=[8, 16, 32, 64],
                                     task_counts=dict(time=98, gift=97, fev=100))
        if self.lora:
            additional_config.update(lora=self.lora, original_weights_frozen=True,
                                     fork_update=self.start_update, ranks=2,
                                     lora_parameters=launch.get('lora_parameters'),
                                     lr_schedules=options['lr_schedules'])
        run_id = f'{args.root.name.replace("episode_parallel_", "epdp-")}-{args.arm}'
        self.run = wandb.init(
            entity=entity, project=args.project, group=args.root.name, name=name,
            id=run_id if mode == 'online' else run_id + '-local',
            dir=storage, mode=mode, resume='allow' if mode == 'online' else None,
            reinit='create_new', save_code=False,
            settings=wandb.Settings(base_url=args.base_url, api_key=key, console='off',
                                    disable_git=True, disable_code=True, disable_job_creation=True,
                                    x_disable_meta=True, x_disable_stats=True, x_disable_machine_info=True,
                                    init_timeout=30, quiet=True),
            config=dict(arm=args.arm.upper(), gpu_count=len(launch.get('gpus', [0, 1])), effective_episode_batch=self.episodes,
                        target_chunk_size=tr['target_chunk_size'], max_updates=tr['max_updates'],
                        val_every=tr['val_every'], gradient_clip=self.clip,
                        limix_unfreeze_after=options['unfreeze_after'], precision=tr['precision'],
                        **additional_config))
        if mode == 'online' and (self.run.entity, self.run.project) != (entity, args.project):
            self.run.finish(exit_code=1)
            raise ValueError('W&B returned a destination other than the requested workspace and project')
        self.lineage_cursor = int(self.run.summary.get('monitor/dense_update', 0) or 0)
        self.live_cursor = int(self.run.summary.get('monitor/live_update', 0) or 0)
        self.validation_cursor = int(self.run.summary.get('monitor/validation_update', 0) or 0)
        self.run.define_metric('progress/update')
        self.run.define_metric('runtime/elapsed_hours')
        for prefix in ('train', 'live', 'validation', 'validation_strata', 'monitor', 'sampling'):
            self.run.define_metric(prefix + '/*', step_metric='progress/update', step_sync=False)
        for prefix in ('gpu', 'throughput', 'health'):
            self.run.define_metric(prefix + '/*', step_metric='runtime/elapsed_hours', step_sync=False)
        self.latest_median = self.run.summary.get('train/mse_median_50')
        self.latest_validation = self.run.summary.get('validation/weighted_normalized_mse')

    def dense_history(self):
        for row in self.lineage.read():
            update = row['global_update']
            if update <= self.lineage_update:
                continue
            self.lineage_update = update
            self.window.append((row['loss'], row['grad_norm'] > self.clip))
            values = sorted(item[0] for item in self.window)
            self.latest_median = median(values)
            if update <= self.lineage_cursor:
                continue
            metrics = training_metrics(row, self.clip, 'train')
            if self.track_mix:
                metrics.update(sample_mix_metrics(row))
            if self.lora:
                metrics['train/lora_trainable'] = int(row['phase'] == 'joint')
                metrics['train/lora_lr'] = metrics['train/limix_lr']
            cap = self.target_cap or (8 if 'natural' in row.get('quota', {}) else None)
            targets = [min(c, cap) if cap else c for _, _, c in row['shapes']]
            metrics.update({
                'train/mse_median_50': self.latest_median,
                'train/mse_p90_50': values[math.ceil(.9 * len(values)) - 1],
                'train/clipped_update_fraction_50': sum(item[1] for item in self.window) / len(values),
                'train/target_tasks_per_update': self.episodes * sum(targets) // len(targets),
                'monitor/dense_update': update,
            })
            self.run.log({'progress/update': update, **metrics})

    def live_history(self):
        latest = None
        for row in self.logs.read():
            status = row.get('status')
            if status == 'optimizer_update_completed':
                update = row['global_update']
                if update > self.live_update:
                    latest = update
                    self.live_update = update
                    if update > self.live_cursor:
                        metrics = training_metrics(row, self.clip, 'live')
                        self.run.log({'progress/update': update, 'monitor/live_update': update, **metrics})
                self.training_status = 'training'
            elif status in ('validation_started', 'validation_completed', 'completed', 'training_ready'):
                self.training_status = {'validation_started': 'validation',
                                        'completed': 'completed'}.get(status, 'training')
        if latest is not None:
            latest_time = self.log_path.stat().st_mtime
            seconds = latest_time - self.started
            if seconds > 0:
                metrics = {'runtime/elapsed_hours': seconds / 3600,
                           'throughput/effective_updates_per_hour': max(0, latest - self.start_update) * 3600 / seconds}
                if self.last_sample:
                    old_update, old_time = self.last_sample
                    if latest > old_update and latest_time > old_time:
                        seconds_per_update = (latest_time - old_time) / (latest - old_update)
                        metrics['throughput/recent_seconds_per_update'] = seconds_per_update
                        metrics['throughput/recent_episodes_per_second'] = self.episodes / seconds_per_update
                self.run.log(metrics)
                self.last_sample = latest, latest_time

    def validations(self):
        for path in sorted((self.directory / 'validation').glob('update_*.json')):
            update = int(path.stem.removeprefix('update_'))
            if update <= self.validation_cursor:
                continue
            metrics = validation_metrics(json.loads(path.read_text()))
            self.latest_validation = metrics['validation/weighted_normalized_mse']
            self.run.log({'progress/update': update, 'monitor/validation_update': update, **metrics})
            self.validation_cursor = update

    def sync(self, devices):
        self.dense_history()
        self.live_history()
        self.validations()
        status = json.loads((self.directory / 'status.json').read_text())
        now = time.time()
        checkpoint = self.directory / 'last.pt'
        self.run.log({
            'runtime/elapsed_hours': (now - self.started) / 3600,
            'health/training_process_alive': self.process_alive(status.get('pid')),
            'health/validation_in_progress': int(self.training_status == 'validation'),
            'health/minutes_since_training_log': (now - self.log_path.stat().st_mtime) / 60,
            'health/minutes_since_checkpoint': (now - checkpoint.stat().st_mtime) / 60,
            **gpu_metrics(devices),
        })
        return status

    @staticmethod
    def process_alive(pid):
        if pid:
            try:
                return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z')
            except FileNotFoundError:
                pass
        return 0


def monitor(args, storage):
    launch = json.loads((args.root / 'launch.json').read_text())[args.arm]
    devices = (','.join(map(str, launch['gpus'])) if 'gpus' in launch
               else launch['env']['CUDA_VISIBLE_DEVICES'])
    host = urlparse(args.base_url).hostname
    mode, next_attempt, online_error = 'offline', 0., None
    publisher = Publisher(args, storage, mode)
    try:
        while True:
            if mode == 'offline' and time.monotonic() >= next_attempt and (key := api_key(host)):
                next_attempt = time.monotonic() + 120
                try:
                    with (storage / 'destination.lock').open('a') as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        entity = private_destination(args.base_url, key, args.entity, args.project)
                    online = Publisher(args, storage, 'online', entity, key)
                    publisher.run.finish()
                    publisher = online
                    mode, online_error = 'online', None
                except (ValueError, RuntimeError, requests.RequestException, wandb.Error) as exc:
                    # Keep recording locally if login, network, or project access needs attention.
                    message = str(exc).replace(key, '[redacted]').splitlines()
                    online_error = message[0][:240] if message else type(exc).__name__
                    print(f'W&B connection pending: {online_error}', flush=True)
            status = publisher.sync(devices)
            record = dict(
                pid=os.getpid(), mode=mode, run_id=publisher.run.id, base_url=args.base_url,
                url=publisher.run.url if mode == 'online' else None,
                entity=args.entity,
                online_error=online_error,
                local_wandb_dir=str(Path(publisher.run.dir).parent),
                dense_update=publisher.lineage_update, live_update=publisher.live_update,
                validation_update=publisher.validation_cursor, loss_median_50=publisher.latest_median,
                selection_metric=publisher.latest_validation,
                training_status=status['status'] if status['status'] != 'training' else publisher.training_status)
            replace_json(storage / f'{args.arm}.json', record)
            if status['status'] == 'completed' and mode == 'online':
                break
            time.sleep(args.poll_seconds)
    finally:
        publisher.run.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--arm', choices=tuple(ARM_NAMES), required=True)
    parser.add_argument('--entity', required=True, help='Exact W&B workspace to receive this run')
    parser.add_argument('--project', default=os.environ.get('WANDB_PROJECT', 'pfn-ts-lab'))
    parser.add_argument('--base-url', default=os.environ.get('WANDB_BASE_URL') or 'https://api.wandb.ai')
    parser.add_argument('--poll-seconds', type=int, default=60)
    args = parser.parse_args()
    if args.poll_seconds < 1:
        parser.error('--poll-seconds must be positive')
    args.root = args.root.resolve()
    storage = args.root / 'wandb-monitor'
    storage.mkdir(exist_ok=True)

    def stop(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    with (storage / f'{args.arm}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(args, storage)
