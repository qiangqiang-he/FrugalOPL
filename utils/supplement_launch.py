"""Validate and launch one numbered, serial eight-GPU supplement experiment."""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from engine.actor import load_merged_config
from engine.controller import apply_controller_environment, _load_evaluation_datasets
from engine.scheduling import resolve_scheduling
from utils.algorithm_runtime import resolve_algorithm_runtime_config
from utils.eval import load_dataset_records
from utils.solution_ablation import SolutionAblationSelector

ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / 'configs/training/supplement_abalations'
ADAPTER_ROOT = Path('/dev/shm/heqiangqiang_Supplement_Abalations')
MODEL_SHAPES = {'Qwen3-1.7B': ('qwen3', 2048, 28), 'Qwen3-4B': ('qwen3', 2560, 36),
                'Qwen3-8B': ('qwen3', 4096, 32), 'Olmo-3-7B-Instruct': ('olmo3', 4096, 32)}


def resolve_config(value):
    if value.isdigit() and 1 <= int(value) <= 26:
        matches = sorted(CONFIG_ROOT.glob(f'{int(value):02d}_*.yaml'))
        if len(matches) == 1:
            return matches[0].resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if path.parent != CONFIG_ROOT.resolve() or not path.is_file():
        raise ValueError('Select an experiment number01-26 or a YAML in configs/training/supplement_abalations/.')
    return path


def validate_config(config):
    cfg = copy.deepcopy(config)
    run, actor, learner, algorithm = (cfg[k] for k in ('run', 'actor', 'learner', 'algorithm'))
    index = run['supplement_id']
    if type(index) is not int or index not in range(1, 27):
        raise ValueError('Invalid supplement experiment number.')
    plan = resolve_scheduling(cfg)
    if plan.mode != 'shared_serial' or plan.actor_gpu_ids != tuple(range(8)) or plan.learner_gpu_ids != tuple(range(8)):
        raise ValueError('Supplement experiments require GPUs0-7 and one serial shared batch.')
    if cfg['controller']['train_prompt_batch_size'] != 32 or algorithm['training_sampling']['n'] != 8:
        raise ValueError('Each supplement batch must contain32 questions times8 replies.')
    if cfg['controller']['max_steps'] != 100 or cfg['controller']['data']['max_response_length'] != 8192:
        raise ValueError('Supplement training uses100 updates and at most8192 reply tokens.')
    if algorithm['training_sampling']['max_tokens'] != 8192 or algorithm['enable_thinking'] is not False:
        raise ValueError('Supplement training requires8192 reply tokens and No thinking.')
    if (algorithm['training_sampling']['temperature'], algorithm['training_sampling']['top_p']) != (1., 1.):
        raise ValueError('Training temperature and top_p must both be1.')
    if (run['swanlab']['enabled'], run['swanlab']['mode'], run['swanlab']['project'],
            run['swanlab']['workspace'], run['group']) != (True, 'online', 'TRA_v2', 'qhe', 'Supplement_Abalations'):
        raise ValueError('Online TRA_v2/Supplement_Abalations logging is required.')
    if actor['engine']['enforce_eager'] is not False or algorithm['teacher_sync_interval'] != -1:
        raise ValueError('CUDA Graph and the frozen initial privileged Teacher are required.')
    if cfg['save_ckpt_interval'] != 0 or learner['checkpoint']['save_initial'] or learner['checkpoint']['save_training_state']:
        raise ValueError('Supplement experiments do not retain training checkpoints.')
    evaluation = actor['evaluation']
    enabled = index > 10
    if evaluation['enabled'] != enabled or evaluation['before_training'] != enabled or cfg['eval_interval'] != (10 if enabled else 0):
        raise ValueError('Experiments01-10 are train-only;11-26 evaluate at0 and every10 updates.')
    if evaluation['save_adapter_snapshots'] or evaluation['generation']['max_response_length'] != 32768:
        raise ValueError('Evaluation uses32768 reply tokens and transient adapters.')
    if enabled:
        names = [d['name'] for d in cfg['controller']['data']['eval']]
        if names != ['amc23', 'aime24'] or (evaluation['rollouts_per_prompt'], evaluation['rollouts_per_batch']) != (16, 64):
            raise ValueError('Evaluation must use AMC23/AIME24 Avg@16, with at most64 replies per call.')
    elif cfg['controller']['data']['eval']:
        raise ValueError('Train-only configurations must have no evaluation datasets.')
    expected_gain = 20 if index <= 10 else (1, 5, 10, 20)[(index - 11) % 4]
    if algorithm['tra_v2_gain'] != expected_gain:
        raise ValueError('Gain does not match the numbered experiment matrix.')
    adapter = Path(run['storage']['lora_adapter_root']).resolve()
    if adapter.parent != ADAPTER_ROOT.resolve() or adapter.name != run['name']:
        raise ValueError('Temporary LoRA publications must be isolated in the supplement RAM directory.')
    resolve_algorithm_runtime_config(cfg)
    return cfg


def prepare(value):
    path = resolve_config(value)
    model_dir = os.environ.get('FRUGALOPL_MODEL_PATH', '')
    if not model_dir:
        raise ValueError('Export FRUGALOPL_MODEL_PATH with this experiment\'s existing local model directory.')
    cfg = validate_config(apply_controller_environment(load_merged_config(path)))
    folder = Path(model_dir).expanduser().resolve()
    metadata = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    expected = MODEL_SHAPES[cfg['run']['supplement_model']]
    if (metadata.get('model_type'), metadata.get('hidden_size'), metadata.get('num_hidden_layers')) != expected:
        raise ValueError('The exported model architecture/size does not match the selected experiment.')
    if not any(folder.glob('*.safetensors')) and not any(folder.glob('pytorch_model*.bin')):
        raise ValueError('The local model directory has no pretrained weight shards.')
    if not any((folder / name).is_file() for name in ('tokenizer.json', 'tokenizer.model', 'vocab.json')):
        raise ValueError('The local model directory has no tokenizer vocabulary.')
    load_dataset_records(cfg['controller']['data']['train'])
    settings = cfg['algorithm'].get('solution_ablation')
    if settings is not None:
        SolutionAblationSelector(settings, seed=cfg['run']['seed'])
    if cfg['actor']['evaluation']['enabled']:
        _load_evaluation_datasets(cfg['controller']['data']['eval'])
    credential = os.environ.get('FRUGALOPL_SWANLAB_ENV_FILE')
    if credential:
        private = Path(credential).expanduser()
        if not private.is_file() or not os.access(private, os.R_OK):
            raise ValueError('The private SwanLab environment file is unreadable.')
        if private.stat().st_mode & 0o077:
            raise ValueError('Set the private SwanLab environment file permissions to600.')
    elif not os.environ.get('SWANLAB_API_KEY'):
        raise ValueError('Provide FRUGALOPL_SWANLAB_ENV_FILE or an existing SWANLAB_API_KEY environment variable.')
    return path, cfg


def require_idle_gpus():
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                    '--format=csv,noheader,nounits'], text=True)
    busy = set(subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid',
                                       '--format=csv,noheader,nounits'], text=True).splitlines())
    available = set()
    for line in rows.splitlines():
        index, uuid, memory = (x.strip() for x in line.split(','))
        if int(index) in range(8) and uuid not in busy and int(memory) < 1024:
            available.add(int(index))
    if available != set(range(8)):
        raise RuntimeError('GPUs0-7 must all have no GPU process and less than1GiB allocated.')


def owned_gpu_processes(run):
    pids = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'], text=True).split()
    owned = []
    for raw in set(pids):
        try:
            env = dict(x.split(b'=', 1) for x in Path('/proc', raw, 'environ').read_bytes().split(b'\0') if b'=' in x)
        except (FileNotFoundError, PermissionError):
            continue
        if env.get(b'GPU_OWNER') == b'heqiangqiang' and env.get(b'GPU_RUN', b'').decode() == run:
            owned.append(int(raw))
    return owned


def release_owned_gpu_processes(run):
    for attempt in range(30):
        remaining = owned_gpu_processes(run)
        if not remaining:
            print('Own GPU processes remaining:0.', flush=True)
            return
        if attempt in (0, 10):
            for pid in remaining:
                try:
                    os.kill(pid, signal.SIGTERM if attempt == 0 else signal.SIGKILL)
                except ProcessLookupError:
                    pass
        time.sleep(1)
    raise RuntimeError('The current run still has owned GPU processes after cleanup; inspect the registered log.')


def launch(path, cfg):
    raw_hours = os.environ.get('GPU_HOURS', '')
    try:
        hours = float(raw_hours)
    except ValueError:
        hours = 0
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError('Export GPU_HOURS as a positive estimate based on your server\'s measured speed.')
    adapter = Path(cfg['run']['storage']['lora_adapter_root']).resolve()
    if adapter.exists():
        raise RuntimeError('The temporary adapter directory already exists; verify the earlier run before reusing it.')
    output = Path(cfg['run']['storage']['output_root']).expanduser()
    if not output.is_absolute():
        output = ROOT / output
    if (output / cfg['run']['name']).exists():
        raise RuntimeError('The run output already exists. Choose a fresh run name and Redis prefix for a new repetition.')
    import redis
    client = redis.Redis.from_url(cfg['run']['redis']['url'], socket_connect_timeout=3, socket_timeout=3)
    try:
        client.ping()
    finally:
        client.close()
    require_idle_gpus()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    log = Path(os.environ.get('GPU_LOG', str(ROOT / 'outputs/.logs' / f'{cfg["run"]["name"]}_{stamp}.log')))
    if not log.is_absolute():
        raise ValueError('GPU_LOG must be an absolute host path.')
    env = dict(os.environ, GPU_OWNER='heqiangqiang', GPU_TASK='logic RL', GPU_HOURS=raw_hours,
               GPU_KIND='train', GPU_RUN=cfg['run']['name'] + '_' + stamp, GPU_LOG=str(log),
               CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7', PYTHONUNBUFFERED='1')
    for stale in ('SWANLAB_RUN_ID', 'FRUGALOPL_RESUME_STEP', 'FRUGALOPL_TEACHER_MODEL_PATH'):
        env.pop(stale, None)
    child = subprocess.Popen(['bash', 'scripts/start_train.sh', '--no-tmux', str(path)],
                             cwd=ROOT, env=env, start_new_session=True)
    def forward(signum, frame):
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass
    previous = {signum: signal.signal(signum, forward) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        return child.wait()
    finally:
        # The process group belongs to this Popen-created session only.
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            release_owned_gpu_processes(env['GPU_RUN'])
        finally:
            if adapter.exists():
                assert adapter.parent == ADAPTER_ROOT.resolve() and adapter.name == cfg['run']['name']
                shutil.rmtree(adapter)
            for signum, handler in previous.items():
                signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', nargs='?', help='Number01-26 or the configuration path')
    parser.add_argument('--list', action='store_true', help='List the26 configurations without starting anything')
    parser.add_argument('--check-only', action='store_true', help='Validate config, model files and data on CPU only')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.list:
        for path in sorted(CONFIG_ROOT.glob('*.yaml')):
            print(path.name)
        return 0
    if not args.experiment:
        parser.error('Provide an experiment number01-26 or --list.')
    # These experiments always use the initial Student as Teacher.
    os.environ.pop('FRUGALOPL_TEACHER_MODEL_PATH', None)
    path, cfg = prepare(args.experiment)
    print(f'Experiment {cfg["run"]["supplement_id"]:02d}: {cfg["run"]["name"]}; '
          f'8 GPUs, batch32x8, shared serial, gain={cfg["algorithm"]["tra_v2_gain"]}.', flush=True)
    if args.check_only:
        print('CPU preflight passed; no model loaded, no GPU task started, no SwanLab run created.')
        return 0
    return launch(path, cfg)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError) as error:
        print(f'Supplement launch failed: {error}', file=sys.stderr)
        sys.exit(2)
