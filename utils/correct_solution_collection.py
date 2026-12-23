"""Bounded two-sample-per-question rounds for verified GSM8K solutions."""
from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sqlite3
import time

from utils.answer_verifier import extract_final_answer
from utils.error_solution_collection import CandidateGrader, _zero_adapter, atomic_json


class CorrectSolutionStore:
    def __init__(self, directory, records, manifest):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records, self.manifest = records, manifest
        path = self.directory / 'manifest.json'
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError('Correct-solution collection manifest changed.')
        atomic_json(path, manifest)
        self.db = sqlite3.connect(self.directory / 'state.sqlite3')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS questions(
            id INTEGER PRIMARY KEY, attempts INTEGER NOT NULL DEFAULT 0,
            solution TEXT, tokens INTEGER, accepted_round INTEGER, sample INTEGER,
            gpu INTEGER, audit_status TEXT);
          CREATE TABLE IF NOT EXISTS batches(
            id INTEGER PRIMARY KEY, round INTEGER, generated INTEGER,
            newly_collected INTEGER, counts TEXT);
          CREATE TABLE IF NOT EXISTS candidates(
            task_id INTEGER, ordinal INTEGER, question_id INTEGER, round INTEGER,
            sample INTEGER, status TEXT, tokens INTEGER, truncated INTEGER,
            prediction TEXT, response TEXT, PRIMARY KEY(task_id,ordinal));
          CREATE UNIQUE INDEX IF NOT EXISTS one_sample_per_round
            ON candidates(question_id,round,sample);
        ''')
        with self.db:
            self.db.executemany('INSERT OR IGNORE INTO questions(id) VALUES (?)', ((index,) for index in range(len(records))))
        if self.db.execute('SELECT COUNT(*) FROM questions').fetchone()[0] != len(records):
            raise ValueError('Correct-solution collection input count changed.')
        self.verdict_cache = {}

    def done(self, task_id):
        return self.db.execute('SELECT 1 FROM batches WHERE id=?', (task_id,)).fetchone() is not None

    def complete(self, task, trajectory, gpu, grader, *, token_counter=None):
        if task['round'] not in (1, 2, 3) or len(set(task['ids'])) != len(task['ids']):
            raise ValueError('Only three rounds and distinct questions per batch are permitted.')
        if self.done(task['task_id']):
            raise ValueError('A sampling batch may only be committed once.')
        responses = trajectory['responses']
        indices = list(map(int, trajectory['prompt_indices']))
        lengths = [len(ids) for ids in trajectory['response_ids']]
        cuts = list(map(bool, trajectory['response_truncated']))
        pairs = task['reply_plan']['pairs']
        if sorted(map(tuple, pairs)) != [(question, sample) for question in range(len(task['ids'])) for sample in (0, 1)]:
            raise ValueError('Each question must have exactly sample 0 and sample 1.')
        expected = len(task['ids']) * 2
        if not all(len(value) == expected for value in (responses, indices, lengths, cuts, pairs)):
            raise ValueError('Correct-solution batch does not contain exactly two replies per question.')
        counts = dict(correct=0, wrong=0, truncated=0, invalid_format=0, unverifiable=0)
        accepted, candidates = {}, []
        for ordinal, (text, local_id, length, cut, pair) in enumerate(zip(responses, indices, lengths, cuts, pairs)):
            if local_id != pair[0] or pair[1] not in (0, 1):
                raise ValueError('Reply-plan/sample alignment changed.')
            identity = task['ids'][local_id]
            answer = str(self.records[identity]['answer'])
            prediction, valid = extract_final_answer(text)
            key = (prediction, answer) if valid and not cut and 0 < length <= 2048 else None
            if key is not None and key in self.verdict_cache:
                status = self.verdict_cache[key]
            else:
                status = grader(text, cut, length, answer, 2048)
                if key is not None and status in ('correct', 'wrong'):
                    self.verdict_cache[key] = status
            if status == 'correct' and token_counter is not None:
                length = token_counter(text)
                if length > 2048:
                    status = 'truncated'
            counts[status] += 1
            if status == 'correct' and identity not in accepted:
                accepted[identity] = (text, length, task['round'], pair[1], gpu)
            candidates.append((task['task_id'], ordinal, identity, task['round'], pair[1],
                               status, length, int(cut), prediction if valid else None, text))
        newly_collected = 0
        with self.db:
            for identity in task['ids']:
                self.db.execute('UPDATE questions SET attempts=attempts+2 WHERE id=?', (identity,))
                if identity in accepted:
                    cursor = self.db.execute('UPDATE questions SET solution=?,tokens=?,accepted_round=?,sample=?,gpu=? '
                                             'WHERE id=? AND solution IS NULL', (*accepted[identity], identity))
                    newly_collected += cursor.rowcount
            self.db.executemany('INSERT INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?)', candidates)
            self.db.execute('INSERT INTO batches VALUES (?,?,?,?,?)',
                            (task['task_id'], task['round'], expected, newly_collected, json.dumps(counts)))
        return counts, newly_collected

    def progress(self):
        collected = self.db.execute('SELECT COUNT(*) FROM questions WHERE solution IS NOT NULL').fetchone()[0]
        batches = self.db.execute('SELECT COUNT(*),COALESCE(SUM(generated),0),COALESCE(MAX(round),0) FROM batches').fetchone()
        counts = dict(correct=0, wrong=0, truncated=0, invalid_format=0, unverifiable=0)
        for (payload,) in self.db.execute('SELECT counts FROM batches'):
            for key, value in json.loads(payload).items():
                counts[key] += value
        return dict(total_questions=len(self.records), collected_questions=collected,
                    remaining_questions=len(self.records)-collected, completed_batches=batches[0],
                    generated_rollouts=batches[1], current_round=batches[2], **counts)

    def finalize(self, destination, grader):
        rounds, minimum, maximum = self.db.execute(
            'SELECT (SELECT COALESCE(MAX(round),0) FROM batches),MIN(attempts),MAX(attempts) FROM questions').fetchone()
        if minimum != maximum or maximum != rounds * 2 or not 1 <= rounds <= 3:
            raise ValueError('Finalization requires completed full-dataset rounds, with exactly two samples per question per round.')
        retained, rejected = [], []
        selected = self.db.execute('SELECT id,solution,tokens FROM questions WHERE solution IS NOT NULL ORDER BY id').fetchall()
        for checked, (identity, text, tokens) in enumerate(selected, 1):
            status = grader(text, False, tokens, str(self.records[identity]['answer']), 2048)
            for _ in range(2):
                if status != 'unverifiable':
                    break
                grader.close()
                status = grader(text, False, tokens, str(self.records[identity]['answer']), 2048)
            self.db.execute('UPDATE questions SET audit_status=? WHERE id=?', (status, identity))
            if status == 'correct':
                retained.append({**self.records[identity], 'solution': text})
            else:
                rejected.append(dict(source_row=identity, status=status))
            if checked % 1000 == 0 or checked == len(selected):
                print('CORRECT_SOLUTION_AUDIT ' + json.dumps(dict(checked=checked, total=len(selected), retained=len(retained))), flush=True)
        self.db.commit()
        if not retained:
            raise RuntimeError('No verified correct solutions; refusing to replace the input with an empty dataset.')
        atomic_json(destination, retained)
        payload = Path(destination).read_bytes()
        report = dict(complete=True, input_questions=len(self.records), collected_before_audit=len(selected),
                      retained_questions=len(retained), removed_questions=len(self.records)-len(retained),
                      audit_rejected=rejected, output_path=str(destination), output_bytes=len(payload),
                      output_sha256=hashlib.sha256(payload).hexdigest(), max_rounds=3, replies_per_round=2,
                      completed_rounds=rounds, attempts_per_question=maximum,
                      generated_rollouts=self.progress()['generated_rollouts'],
                      all_solutions_nonempty=all(isinstance(row['solution'], str) and row['solution'].strip() for row in retained))
        atomic_json(self.directory / 'complete.json', report)
        return report


def run_correct_solution_collection(config, *, config_path=None):
    from utils.eval import _evaluation_worker, _worker_message_or_raise, _stop_workers, _WORKER_READY
    from utils.swanlab_privacy import format_run_error, init_public_run, private_project_options
    from utils import prompts
    from transformers import AutoTokenizer

    options = config['collection']
    assert config['algorithm']['enable_thinking'] is False
    assert config['actor']['engine']['enforce_eager'] is False
    assert config['actor']['evaluation']['rollouts_per_batch'] == 256
    assert options['rounds'] == 3 and options['replies_per_question'] == 2
    generation = config['actor']['evaluation']['generation']
    assert generation['max_response_length'] == 2048
    directory = Path(config['run']['output_dir']).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source = Path(options['input_path']).resolve()
    destination = Path(options['output_path']).resolve()
    complete = directory / 'complete.json'
    if complete.exists():
        report = json.loads(complete.read_text())
        if hashlib.sha256(destination.read_bytes()).hexdigest() != report['output_sha256']:
            raise ValueError('The completed GSM8K output fingerprint changed.')
        print('CORRECT_SOLUTION_ALREADY_COMPLETE ' + json.dumps(report), flush=True)
        return report
    snapshot = directory / 'input.json'
    if not snapshot.exists():
        snapshot.write_bytes(source.read_bytes())
    source_bytes = snapshot.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_sha:
        raise ValueError('The live GSM8K input differs from the immutable sampling snapshot.')
    records = json.loads(source_bytes)
    if not records or any(not isinstance(row.get('solution'), str) or row['solution'] != ''
                          or not str(row.get('question', '')).strip() or row.get('answer') is None
                          or not str(row['answer']).strip() for row in records):
        raise ValueError('GSM8K input must contain question, answer and empty-string solution fields.')
    adapter = Path(config['actor']['lora']['path']).resolve()
    if not adapter.exists():
        original = Path(options['initial_adapter_source']).resolve()
        _zero_adapter(original, config['run']['policy']['model_name_or_path'])
        shutil.copytree(original, adapter)
    adapter_sha = _zero_adapter(adapter, config['run']['policy']['model_name_or_path'])
    template = getattr(prompts, config['run']['prompts']['evaluation'])
    manifest = dict(version=1, source_sha256=source_sha, records=len(records),
                    model=config['run']['policy']['model_name_or_path'], adapter_sha256=adapter_sha,
                    sampling=generation, prompt_template=template, rounds=3, replies_per_question=2,
                    resample_all_questions_each_round=True, enable_thinking=False)
    store = CorrectSolutionStore(directory, records, manifest)
    tokenizer = AutoTokenizer.from_pretrained(config['run']['policy']['model_name_or_path'], local_files_only=True)
    cloud = None
    if config['run'].get('swanlab', {}).get('enabled'):
        import swanlab
        settings = private_project_options(config['run']['swanlab'])
        identity_path = directory / 'swanlab_run.json'
        resume = {}
        if identity_path.exists():
            identity = json.loads(identity_path.read_text())
            if identity['project'] != settings['project'] or identity['workspace'] != settings['workspace']:
                raise ValueError('Collection SwanLab destination changed on resume.')
            resume = dict(id=identity['run_id'], resume='must')
        cloud = init_public_run(swanlab, config=config, project=settings['project'], workspace=settings.get('workspace'),
                                name=config['run']['name'], group=config['run']['group'], **resume)
        atomic_json(identity_path, dict(run_id=cloud.id, project=settings['project'], workspace=settings.get('workspace')))
    context = mp.get_context('spawn')
    tasks, results = context.Queue(), context.Queue()
    workers = [context.Process(target=_evaluation_worker, args=(gpu, copy.deepcopy(config), tasks, results),
                               name=f'CorrectSolution-Actor-{gpu}') for gpu in config['actor']['gpu_ids']]
    for worker in workers:
        worker.start()
    grader = CandidateGrader(options.get('verification_timeout_seconds', 5))
    forced = True
    started = time.monotonic()
    try:
        ready = set()
        while len(ready) < len(workers):
            message = _worker_message_or_raise(results, workers)
            assert message['kind'] == _WORKER_READY
            ready.add(message['gpu_id'])
        per_batch = 128
        batch_count = (len(records) + per_batch - 1) // per_batch
        for round_number in range(1, 4):
            pending = []
            for batch, start in enumerate(range(0, len(records), per_batch)):
                task_id = (round_number-1) * batch_count + batch + 1
                if store.done(task_id):
                    continue
                ids = list(range(start, min(start+per_batch, len(records))))
                pending.append(dict(task_id=task_id, ids=ids, round=round_number,
                    records=[dict(question=records[index]['question'], answer='') for index in ids], prompt_alias='evaluation',
                    reply_plan=dict(pairs=[(q, sample) for q in range(len(ids)) for sample in (0, 1)],
                                    record_indices=ids, replies=2, identity=f'gsm8k_correct:{source_sha}:{round_number}')))
            inflight = {}
            cursor = 0
            while cursor < len(pending) or inflight:
                while cursor < len(pending) and len(inflight) < len(workers) * 2:
                    task = pending[cursor]
                    cursor += 1
                    inflight[task['task_id']] = task
                    tasks.put(task)
                message = _worker_message_or_raise(results, workers)
                task = inflight.pop(message['task_id'])
                counts, new = store.complete(task, message['actor_result']['traj'], message['gpu_id'], grader,
                    token_counter=lambda text: len(tokenizer.encode(text, add_special_tokens=False)))
                progress = dict(store.progress(), round=round_number, newly_collected=new,
                                task_id=task['task_id'], actor_gpu=message['gpu_id'], elapsed_seconds=time.monotonic()-started)
                atomic_json(directory / 'progress.json', progress)
                print('GSM8K_PROGRESS ' + json.dumps(progress), flush=True)
                if cloud is not None:
                    swanlab.log({'collection/'+key: value for key, value in progress.items() if isinstance(value, (int, float))},
                                step=progress['completed_batches'])
            progress = dict(store.progress(), completed_round=round_number)
            with (directory / 'rounds.jsonl').open('a') as stream:
                stream.write(json.dumps(progress) + '\n')
            print('GSM8K_ROUND_COMPLETE ' + json.dumps(progress), flush=True)
            if progress['remaining_questions'] == 0:
                break
        _stop_workers(workers, tasks, force=False)
        workers = []
        forced = False
        if hashlib.sha256(source.read_bytes()).hexdigest() != source_sha:
            raise RuntimeError('GSM8K input changed during collection; refusing to overwrite it.')
        report = store.finalize(destination, grader)
        if cloud is not None:
            swanlab.log({'collection/complete': 1, 'collection/retained_questions': report['retained_questions'],
                         'collection/removed_questions': report['removed_questions']},
                        step=store.progress()['completed_batches']+1)
            cloud.finish()
        print('GSM8K_COMPLETE ' + json.dumps(report), flush=True)
        return report
    except BaseException as error:
        if cloud is not None:
            cloud.finish(state='crashed', error=format_run_error(error))
        raise
    finally:
        if workers:
            _stop_workers(workers, tasks, force=forced)
        grader.close()
        store.db.close()
