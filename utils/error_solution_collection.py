"""Resumable question-only sampling of completed, demonstrably wrong answers."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import time

from utils.answer_verifier import extract_final_answer, verify_response_answer


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def candidate_status(text, truncated, length, answer, cap):
    if truncated or length > cap:
        return 'truncated'
    if length <= 0:
        return 'invalid_format'
    _, valid = extract_final_answer(text)
    if not valid:
        return 'invalid_format'
    # Internal symbolic comparison failures are not evidence of a wrong answer.
    class VerificationErrors(logging.Handler):
        failed = False
        def emit(self, record):
            self.failed = True
    errors = VerificationErrors(level=logging.ERROR)
    logger = logging.getLogger('math_verify')
    logger.addHandler(errors)
    try:
        correct = verify_response_answer(text, answer)
    except Exception:
        return 'unverifiable'
    finally:
        logger.removeHandler(errors)
    if errors.failed:
        return 'unverifiable'
    return 'correct' if correct else 'wrong'


def samples_per_question(remaining, config, total_questions=None):
    if config.get('fixed_rollouts_per_question') is not None:
        return int(config['fixed_rollouts_per_question'])
    if remaining < int(config['tail_threshold']):
        return int(config['tail_rollouts_per_question'])
    threshold = config.get('escalate_after_collected')
    if threshold is not None:
        if total_questions is None:
            raise ValueError('Collected-question scheduling requires the total question count.')
        if total_questions - remaining >= int(threshold):
            return int(config['escalated_rollouts_per_question'])
    return int(config['rollouts_per_question'])


def trial_budget(config, store):
    """Persist a bounded trial's starting point across process restarts."""
    count = config.get('trial_batches')
    if count is None:
        return config.get('max_batches'), 'validation_stop.json'
    if type(count) is not int or count < 1 or config.get('max_batches') is not None:
        raise ValueError('trial_batches must be positive and cannot combine with max_batches.')
    name = config.get('trial_id', 'temperature_trial')
    if not isinstance(name,str) or not name or not all(c.isalnum() or c in '_-' for c in name):
        raise ValueError('trial_id must be a simple label.')
    path = store.directory / f'trial_{name}.json'
    temperature = store.manifest['sampling'].get('temperature',1.0)
    if path.exists():
        baseline = json.loads(path.read_text())
        if baseline['requested_batches'] != count or baseline['temperature'] != temperature:
            raise ValueError('Trial settings changed; use a new trial_id.')
    else:
        baseline = dict(requested_batches=count, temperature=temperature, before=store.progress())
        atomic_json(path, baseline)
    return baseline['before']['completed_batches'] + count, f'trial_{name}_stop.json'


def _grading_worker(connection):
    """Keep symbolic grading outside the collection controller process."""
    connection.send('ready')
    try:
        while True:
            request = connection.recv()
            if request is None:
                break
            connection.send(candidate_status(*request))
    except EOFError:
        pass
    finally:
        connection.close()


class CandidateGrader:
    """Kill and replace a hung verifier; never label its timeout as wrong."""
    def __init__(self, timeout_seconds=5.0, *, _worker_target=_grading_worker):
        self.timeout = float(timeout_seconds)
        if not 0 < self.timeout < float('inf'):
            raise ValueError('Verification timeout must be positive and finite.')
        self.context = mp.get_context('spawn')
        self.target = _worker_target
        self.worker = None
        self.connection = None

    def _start(self):
        self.connection, child = self.context.Pipe()
        self.worker = self.context.Process(target=self.target, args=(child,), daemon=True)
        self.worker.start()
        child.close()
        if not self.connection.poll(30) or self.connection.recv() != 'ready':
            self.close()
            raise RuntimeError('Isolated answer verifier did not initialize.')

    def __call__(self, *request):
        if self.worker is None:
            self._start()
        try:
            self.connection.send(request)
            if self.connection.poll(self.timeout):
                return self.connection.recv()
        except (EOFError, BrokenPipeError, ConnectionError):
            pass
        # SIGALRM can fire in a GC callback and be ignored by Python. An
        # external process deadline remains enforceable in that case.
        self.close()
        return 'unverifiable'

    def close(self):
        if self.worker is not None:
            if self.worker.is_alive():
                self.worker.kill()
            self.worker.join(timeout=5)
            self.worker.close()
            self.worker = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None


class CollectionStore:
    def __init__(self, directory, records, manifest, *, allow_temperature_change=False,
                 allow_protocol_change=False, target_collected_questions=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records = records
        self.manifest = manifest
        self.target_count = len(records) if target_collected_questions is None else target_collected_questions
        if type(self.target_count) is not int or not 1 <= self.target_count <= len(records):
            raise ValueError('Collection target must be an integer within the input question count.')
        path = self.directory / 'manifest.json'
        previous = json.loads(path.read_text()) if path.exists() else manifest
        if previous != manifest:
            legacy = copy.deepcopy(manifest)
            added = ('escalate_after_collected', 'escalated_rollouts_per_question')
            if (all(key in legacy.get('protocol', {}) for key in added)
                    and not any(key in previous.get('protocol', {}) for key in added)):
                for key in added:
                    legacy['protocol'].pop(key)
            if allow_temperature_change:
                legacy['sampling']['temperature'] = previous['sampling']['temperature']
            if allow_protocol_change:
                legacy['protocol'] = previous.get('protocol', {})
            if previous != legacy:
                raise ValueError('Collection input/model/sampling changed; use a new output directory.')
        self.db = sqlite3.connect(self.directory / 'state.sqlite3')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS questions(
              id INTEGER PRIMARY KEY, last_round INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0,
              solution TEXT, accepted_round INTEGER, sample INTEGER, tokens INTEGER, seed INTEGER, gpu INTEGER);
            CREATE TABLE IF NOT EXISTS batches(
              id INTEGER PRIMARY KEY, round INTEGER, generated INTEGER, accepted INTEGER,
              correct INTEGER, truncated INTEGER, invalid_format INTEGER, wrong INTEGER, unverifiable INTEGER);
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value INTEGER);
        ''')
        with self.db:
            for table in ('questions', 'batches'):
                columns = {row[1] for row in self.db.execute(f'PRAGMA table_info({table})')}
                if 'temperature' not in columns:
                    self.db.execute(f'ALTER TABLE {table} ADD COLUMN temperature REAL')
                # Fill legacy provenance before publishing a changed manifest,
                # so interrupted upgrades cannot relabel older accepted rows.
                self.db.execute(f'UPDATE {table} SET temperature=? WHERE temperature IS NULL',
                                (previous['sampling'].get('temperature', 1.0),))
            self.db.executemany('INSERT OR IGNORE INTO questions(id) VALUES (?)', [(i,) for i in range(len(records))])
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('round',1)")
        if self.db.execute('SELECT COUNT(*) FROM questions').fetchone()[0] != len(records):
            raise ValueError('Collection question count changed.')
        if previous != manifest:
            upgrade = dict(previous=previous.get('protocol'), current=manifest.get('protocol'),
                           previous_sampling=previous['sampling'], current_sampling=manifest['sampling'],
                           time_unix=time.time())
            temperature_changed = previous['sampling'].get('temperature') != manifest['sampling'].get('temperature')
            name = 'sampling_upgrade.json' if temperature_changed else 'protocol_upgrade.json'
            atomic_json(self.directory/name, upgrade)
            with (self.directory/'upgrades.jsonl').open('a') as stream:
                stream.write(json.dumps(upgrade)+'\n')
        atomic_json(path, manifest)

    @property
    def round(self):
        return self.db.execute("SELECT value FROM metadata WHERE key='round'").fetchone()[0]

    def remaining(self):
        return self.db.execute('SELECT COUNT(*) FROM questions WHERE solution IS NULL').fetchone()[0]

    def target_remaining(self):
        return max(0, self.target_count - (len(self.records) - self.remaining()))

    def available(self, busy):
        return [r[0] for r in self.db.execute('SELECT id FROM questions WHERE solution IS NULL AND last_round<? ORDER BY id',
                (self.round,)) if r[0] not in busy]

    def complete_batch(self, task, trajectory, gpu, *, grader=candidate_status):
        responses = trajectory['responses']
        lengths = [len(ids) for ids in trajectory['response_ids']]
        truncated = list(map(bool, trajectory['response_truncated']))
        indices = list(map(int, trajectory['prompt_indices']))
        pairs = task['reply_plan']['pairs']
        if not (len(responses) == len(lengths) == len(truncated) == len(indices) == len(pairs)):
            raise ValueError('Collection trajectories are incomplete.')
        counts = dict(correct=0, truncated=0, invalid_format=0, wrong=0, unverifiable=0)
        accepted = {}
        capacity = self.target_remaining()
        verdicts = {}
        self.verification_cache_hits = 0
        self.verification_cache_unverifiable_hits = 0
        cap = self.manifest['sampling']['max_response_length']
        from engine.evaluation_replies import reply_seed
        for text, length, cut, q, pair in zip(responses, lengths, truncated, indices, pairs):
            if q != pair[0]:
                raise ValueError('Collection reply IDs are misaligned.')
            identity = task['ids'][q]
            answer = str(self.records[identity]['answer'])
            prediction, valid = extract_final_answer(text)
            # The verifier compares the final boxed payload with the gold.
            # Never reuse a verdict for a truncated/empty/malformed response.
            key = (prediction, answer) if not cut and 0 < length <= cap and valid else None
            if key is not None and key in verdicts:
                status = verdicts[key]
                self.verification_cache_hits += 1
                self.verification_cache_unverifiable_hits += status == 'unverifiable'
            else:
                status = grader(text, cut, length, answer, cap)
                if key is not None:
                    # Uncertain comparisons stay uncertain, including timeouts.
                    # The cache is discarded before the next batch/retry.
                    verdicts[key] = status
            counts[status] += 1
            if status == 'wrong' and identity not in accepted and len(accepted) < capacity:
                accepted[identity] = (text, task['round'], pair[1], length,
                    reply_seed(self.manifest['sampling']['seed'], task['reply_plan']['identity'], identity, pair[1]), gpu)
        with self.db:
            for identity in task['ids']:
                self.db.execute('UPDATE questions SET last_round=?, attempts=attempts+? WHERE id=? AND solution IS NULL',
                                (task['round'], task['n'], identity))
                if identity in accepted:
                    self.db.execute('UPDATE questions SET solution=?,accepted_round=?,sample=?,tokens=?,seed=?,gpu=?,temperature=? WHERE id=? AND solution IS NULL',
                                    (*accepted[identity], self.manifest['sampling'].get('temperature',1.0), identity))
            self.db.execute('INSERT INTO batches VALUES (?,?,?,?,?,?,?,?,?,?)',
                (task['task_id'], task['round'], len(responses), len(accepted), counts['correct'],
                 counts['truncated'], counts['invalid_format'], counts['wrong'], counts['unverifiable'],
                 self.manifest['sampling'].get('temperature',1.0)))
        return counts, len(accepted)

    def progress(self):
        total = len(self.records)
        remaining = self.remaining()
        totals = self.db.execute('SELECT COUNT(*),COALESCE(SUM(generated),0),COALESCE(SUM(correct),0),'
             'COALESCE(SUM(truncated),0),COALESCE(SUM(invalid_format),0),COALESCE(SUM(wrong),0),'
             'COALESCE(SUM(unverifiable),0) FROM batches').fetchone()
        result = dict(total_questions=total, collected_questions=total-remaining, remaining_questions=remaining,
             target_collected_questions=self.target_count, target_remaining_questions=self.target_remaining(),
             target_reached=self.target_remaining() == 0,
             round=self.round, completed_batches=totals[0], generated_rollouts=totals[1], correct_discarded=totals[2],
             truncated_discarded=totals[3], invalid_format_discarded=totals[4], wrong_candidates=totals[5],
             unverifiable_discarded=totals[6],
             all_questions_collected=remaining == 0,
             complete=remaining == 0 and (self.directory / 'complete.json').exists())
        marker = self.directory / 'target_complete.json'
        result['target_complete'] = (result['target_reached'] and marker.exists()
            and json.loads(marker.read_text()).get('target_collected_questions') == self.target_count)
        atomic_json(self.directory / 'progress.json', result)
        return result

    def next_round(self):
        if self.available(set()):
            raise RuntimeError('Cannot finish a round with unprocessed questions.')
        with self.db:
            self.db.execute("UPDATE metadata SET value=value+1 WHERE key='round'")

    def export(self, destination):
        selected = dict(self.db.execute('SELECT id,solution FROM questions WHERE solution IS NOT NULL'))
        records = [{**record, 'error_solution': selected.get(i)} for i, record in enumerate(self.records)]
        atomic_json(destination, records)
        atomic_json(self.directory / 'export_status.json', dict(collected=len(selected), total=len(records), complete=len(selected)==len(records)))

    def export_ready(self, destination):
        if self.target_remaining():
            raise RuntimeError('Cannot publish the ready subset before reaching the collection target.')
        selected = dict(self.db.execute('SELECT id,solution FROM questions WHERE solution IS NOT NULL'))
        atomic_json(destination, [{**record, 'error_solution': selected[i]}
                                  for i,record in enumerate(self.records) if i in selected])


def _zero_adapter(path, model_path):
    from safetensors import safe_open
    import torch
    path = Path(path).resolve()
    config = json.loads((path / 'adapter_config.json').read_text())
    if config['r'] != 64 or config['lora_alpha'] != 128:
        raise ValueError('Collection must use the configured rank64/alpha128 initial adapter.')
    if Path(config['base_model_name_or_path']).resolve() != Path(model_path).resolve():
        raise ValueError('Collection LoRA base does not match the sampler model.')
    with safe_open(path / 'adapter_model.safetensors', framework='pt', device='cpu') as f:
        b = [k for k in f.keys() if 'lora_B' in k]
        if len(b) != 196 or not all(torch.count_nonzero(f.get_tensor(k)) == 0 for k in b):
            raise ValueError('Collection requires an untrained zero-delta adapter.')
    return hashlib.sha256((path / 'adapter_model.safetensors').read_bytes()).hexdigest()


def run_error_solution_collection(config, *, config_path=None):
    from utils.eval import _evaluation_worker, _worker_message_or_raise, _stop_workers, _WORKER_READY
    from utils.swanlab_privacy import format_run_error, init_public_run, private_project_options
    import string
    from utils import prompts
    cfg = dict(config['collection'])
    if config['algorithm']['enable_thinking'] is not False:
        raise ValueError('Error solution sampling must use No thinking.')
    if config['actor']['engine'].get('enforce_eager') is not False:
        raise ValueError('Collection requires CUDA Graphs.')
    batch_cap = int(config['actor']['evaluation']['rollouts_per_batch'])
    if batch_cap != 256:
        raise ValueError('Collection Actor requests must use the requested 256-rollout cap.')
    prefetch = cfg.get('prefetch_batches_per_worker',1)
    if type(prefetch) is not int or prefetch not in (1,2):
        raise ValueError('Collection prefetch must be one or two batches per worker.')
    if cfg['rollouts_per_question'] != 1 or cfg['tail_rollouts_per_question'] != 8 or cfg['tail_threshold'] != 1000:
        # Small thresholds for protocol validation remain explicit test configuration only.
        if '/tests/configs/' not in str(config_path).replace('\\','/'):
            raise ValueError('Formal collection requires 1/8 replies and the 1000-question threshold.')
    escalation = ('escalate_after_collected', 'escalated_rollouts_per_question')
    fixed_replies = cfg.get('fixed_rollouts_per_question')
    if fixed_replies is not None and (type(fixed_replies) is not int or fixed_replies < 1
                                      or batch_cap % fixed_replies):
        raise ValueError('Fixed reply count must be positive and divide the per-GPU rollout cap.')
    if any(key in cfg for key in escalation):
        if not all(type(cfg.get(key)) is int and cfg[key] > 0 for key in escalation):
            raise ValueError('Reply-count escalation requires a positive collected threshold and reply count.')
        if batch_cap % cfg['escalated_rollouts_per_question']:
            raise ValueError('Escalated reply count must divide the per-GPU rollout cap.')
    source = Path(cfg['input_path']).resolve()
    source_bytes = source.read_bytes()
    records = json.loads(source_bytes)
    if not isinstance(records, list) or not records:
        raise ValueError('Collection input must contain records.')
    if any(not isinstance(r, dict) or not str(r.get('question','')).strip()
           or r.get('answer') is None or not str(r['answer']).strip() for r in records):
        raise ValueError('Clean missing questions/answers before collecting solutions.')
    if len({r['question'] for r in records}) != len(records):
        raise ValueError('Collection requires unique questions.')
    alias = config['run']['prompts']['evaluation']
    template = getattr(prompts, alias)
    if not isinstance(template, str) or {field for _,field,_,_ in string.Formatter().parse(template) if field} != {'question'}:
        raise ValueError('Sampler prompts must contain questions only, never gold answers/solutions.')
    generation = dict(config['actor']['evaluation']['generation'])
    if generation['max_response_length'] != 2048:
        raise ValueError('Collection reply budget must be 2048.')
    limit = cfg.get('max_batches')
    if limit is not None and '/tests/configs/' not in str(config_path).replace('\\','/'):
        raise ValueError('max_batches is a test-only collection limit.')
    adapter = config['actor']['lora']['path']
    adapter_sha = _zero_adapter(adapter, config['run']['policy']['model_name_or_path'])
    manifest = dict(protocol_version=2, source_sha256=hashlib.sha256(source_bytes).hexdigest(), records=len(records),
        model=config['run']['policy']['model_name_or_path'], adapter_sha256=adapter_sha,
        sampling=generation, prompt_template=template, enable_thinking=False,
        protocol={key:cfg[key] for key in ('rollouts_per_question','tail_threshold','tail_rollouts_per_question')})
    manifest['protocol'].update({key:cfg[key] for key in escalation if key in cfg})
    if fixed_replies is not None:
        manifest['protocol']['fixed_rollouts_per_question'] = fixed_replies
    directory = Path(config['run']['output_dir']).resolve()
    store = CollectionStore(directory, records, manifest,
                            allow_temperature_change=cfg.get('allow_temperature_change_on_resume',False),
                            allow_protocol_change=cfg.get('allow_protocol_change_on_resume',False),
                            target_collected_questions=cfg.get('target_collected_questions'))
    destination = Path(cfg['output_path']).resolve()
    if destination == source:
        raise ValueError('Write augmented results separately from the immutable sampling input.')
    ready_destination = Path(cfg['completed_output_path']).resolve() if cfg.get('completed_output_path') else None
    if ready_destination in (source, destination):
        raise ValueError('The ready subset must have a separate output path.')
    store.export(destination)
    limit, stop_filename = trial_budget(cfg,store)
    if limit is not None and store.progress()['completed_batches'] >= int(limit):
        progress = store.progress()
        atomic_json(directory/stop_filename,progress)
        print('COLLECTION_LIMIT_STOP '+json.dumps(progress),flush=True)
        store.db.close()
        return progress
    context = mp.get_context('spawn')
    tasks, results = context.Queue(), context.Queue()
    workers = [context.Process(target=_evaluation_worker, args=(gpu,copy.deepcopy(config),tasks,results),
               name=f'ErrorSolution-Actor-{gpu}') for gpu in config['actor']['gpu_ids'] if store.target_remaining()]
    cloud = None
    if config['run'].get('swanlab',{}).get('enabled',False):
        import swanlab
        settings = private_project_options(config['run']['swanlab'])
        identity_path = directory / 'swanlab_run.json'
        resume = {}
        if identity_path.exists():
            identity = json.loads(identity_path.read_text())
            if identity['project'] != settings['project'] or identity['workspace'] != settings.get('workspace'):
                raise ValueError('Collection SwanLab destination changed on resume.')
            resume = dict(id=identity['run_id'], resume='must')
        cloud = init_public_run(swanlab, config=config, project=settings['project'],
                    workspace=settings.get('workspace'), name=config['run']['name'], group=config['run']['group'], **resume)
        atomic_json(identity_path, dict(run_id=cloud.id, project=settings['project'], workspace=settings.get('workspace')))
    for worker in workers:
        worker.start()
    forced = True
    grader = CandidateGrader(cfg.get('verification_timeout_seconds', 5))
    busy, inflight = set(), {}
    next_id = store.db.execute('SELECT COALESCE(MAX(id),0)+1 FROM batches').fetchone()[0]
    last_export = time.monotonic()
    started = time.monotonic()
    try:
        ready = set()
        while len(ready) < len(workers):
            message = _worker_message_or_raise(results, workers)
            if message['kind'] != _WORKER_READY:
                raise RuntimeError('Unexpected collection Actor startup reply.')
            ready.add(message['gpu_id'])
        print('Collection Actors ready; initial LoRA B tensors are all zero.', flush=True)
        while store.target_remaining():
            while len(inflight) < len(workers)*prefetch:
                if limit is not None and store.progress()['completed_batches'] + len(inflight) >= int(limit):
                    break
                available = store.available(busy)
                if not available:
                    break
                n = samples_per_question(store.remaining(), cfg, len(records))
                ids = available[:batch_cap // n]
                task = dict(task_id=next_id, ids=ids, round=store.round, n=n,
                    records=[{'question':records[i]['question'], 'answer':''} for i in ids], prompt_alias='evaluation',
                    reply_plan=dict(pairs=[(q,s) for q in range(len(ids)) for s in range(n)],
                                    record_indices=ids, replies=n, identity=f'error_solution:{manifest["source_sha256"]}:{store.round}'))
                next_id += 1
                inflight[task['task_id']] = task
                busy.update(ids)
                tasks.put(task)
            if not inflight:
                progress = store.progress()
                with (directory / 'rounds.jsonl').open('a') as stream:
                    stream.write(json.dumps(progress)+'\n')
                store.export(destination)
                print('ROUND_COMPLETE '+json.dumps(progress), flush=True)
                store.next_round()
                continue
            message = _worker_message_or_raise(results, workers)
            task = inflight.pop(message['task_id'])
            verification_started = time.monotonic()
            counts, accepted = store.complete_batch(task, message['actor_result']['traj'], message['gpu_id'], grader=grader)
            verification_seconds = time.monotonic()-verification_started
            busy.difference_update(task['ids'])
            progress = store.progress()
            progress['elapsed_seconds'] = round(time.monotonic()-started,1)
            progress['newly_collected'] = accepted
            progress['samples_per_question'] = task['n']
            progress['sampling_temperature'] = generation['temperature']
            progress['verification_seconds'] = round(verification_seconds,3)
            progress['verification_cache_hits'] = store.verification_cache_hits
            progress['verification_cache_unverifiable_hits'] = store.verification_cache_unverifiable_hits
            progress['inflight_batches'] = len(inflight)
            progress['task_id'] = task['task_id']
            progress['actor_gpu'] = message['gpu_id']
            print('COLLECTION_PROGRESS '+json.dumps(progress), flush=True)
            if cloud is not None:
                swanlab.log({'collection/'+key:value for key,value in progress.items()
                           if isinstance(value,(int,float))}, step=progress['completed_batches'])
            if time.monotonic()-last_export >= float(cfg.get('export_interval_seconds',600)):
                store.export(destination)
                last_export = time.monotonic()
            if limit is not None and progress['completed_batches'] >= int(limit) and not inflight:
                atomic_json(directory/stop_filename, progress)
                print('COLLECTION_LIMIT_STOP '+json.dumps(progress),flush=True)
                forced = False
                if cloud is not None:
                    cloud.finish()
                return progress
        # Discard prefetched results without grading or committing them.  Drain
        # their IPC payloads before asking Actors to close their EngineCores;
        # terminating the Actor can orphan vLLM's separate GPU process.
        while inflight:
            message = _worker_message_or_raise(results, workers)
            inflight.pop(message['task_id'])
            print(f'COLLECTION_PREFETCH_DISCARDED task={message["task_id"]}',flush=True)
        _stop_workers(workers, tasks, force=False)
        workers = []
        store.export(destination)
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest['source_sha256']:
            raise RuntimeError('Input dataset changed during collection.')
        audited_total = len(records) - store.remaining()
        for count,(i,text,tokens) in enumerate(store.db.execute('SELECT id,solution,tokens FROM questions WHERE solution IS NOT NULL ORDER BY id'),1):
            if grader(text,False,tokens,
                                str(records[i]['answer']),2048) != 'wrong':
                raise RuntimeError(f'Final error_solution audit failed at record {i}.')
            if count % 1000 == 0:
                print('AUDIT_PROGRESS '+json.dumps({'checked':count,'total':audited_total}),flush=True)
        if ready_destination is not None:
            store.export_ready(ready_destination)
        progress = store.progress()
        progress['target_complete'] = True
        progress['audit_verified_questions'] = audited_total
        if ready_destination is not None:
            progress['completed_output_path'] = str(ready_destination)
        atomic_json(directory/'target_complete.json', progress)
        if not store.remaining():
            progress['complete'] = True
            atomic_json(directory/'complete.json', progress)
        print(('COLLECTION_COMPLETE ' if not store.remaining() else 'COLLECTION_TARGET_COMPLETE ')+json.dumps(progress),flush=True)
        forced = False
        if cloud is not None:
            swanlab.log({'collection/'+key:value for key,value in progress.items()
                         if isinstance(value,(int,float))},step=progress['completed_batches']+1)
            cloud.finish()
        return progress
    except BaseException as error:
        if cloud is not None:
            cloud.finish(state='crashed', error=format_run_error(error))
        raise
    finally:
        grader.close()
        _stop_workers(workers, tasks, force=forced)
        store.progress()
        store.export(destination)
        store.db.close()
