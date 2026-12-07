"""Controller-owned, reproducible selection of privileged reference material."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random
import re

import yaml


MODES = ('wrong', 'unrelated', 'fixed', 'meaningless', 'shuffle', 'simple')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def split_solution(text):
    """Keep math/braces intact while splitting prose at fine phrase boundaries."""
    fragments, start, index, depth = [], 0, 0, 0
    while index < len(text):
        closing = None
        if text.startswith('$$', index):
            closing, offset = '$$', 2
        elif text[index] == '$' and (index == 0 or text[index - 1] != '\\'):
            closing, offset = '$', 1
        elif text.startswith('\\(', index):
            closing, offset = '\\)', 2
        elif text.startswith('\\[', index):
            closing, offset = '\\]', 2
        elif text.startswith('\\begin{', index):
            match = re.match(r'\\begin\{([^}]+)\}', text[index:])
            if match:
                closing, offset = '\\end{' + match[1] + '}', match.end()
        if closing:
            stop = text.find(closing, index + offset)
            if stop >= 0:
                index = stop + len(closing)
                continue
        char = text[index]
        if char == '\\' and index + 1 < len(text):
            index += 2
            continue
        if char == '{':
            depth += 1
        elif char == '}':
            depth = max(0, depth - 1)
        decimal = char == '.' and index > 0 and index + 1 < len(text) and text[index - 1].isdigit() and text[index + 1].isdigit()
        if not depth and char in '\n.!?,;。！？；，' and not decimal:
            stop = index + 1
            while stop < len(text) and text[stop].isspace():
                stop += 1
            part = text[start:stop]
            if part.strip():
                fragments.append(part)
                start = stop
            index = stop
            continue
        index += 1
    if start < len(text):
        if text[start:].strip() or not fragments:
            fragments.append(text[start:])
        else:
            fragments[-1] += text[start:]
    assert ''.join(fragments) == text
    return fragments


class SolutionAblationSelector:
    def __init__(self, settings, *, seed=0):
        self.settings = copy.deepcopy(dict(settings))
        unknown = set(self.settings) - {'mode', 'train_pool_path', 'error_solution_path', 'simple_pool_path', 'cases_path'}
        if unknown:
            raise ValueError(f'Unknown solution_ablation options: {sorted(unknown)}')
        self.mode = self.settings.get('mode')
        if self.mode not in MODES:
            raise ValueError(f'solution_ablation.mode must be one of {MODES}.')
        self.seed = int(seed)
        self.pool, self.errors, self.case = [], {}, None
        sources = {}

        def read(option, *, as_yaml=False):
            value = self.settings.get(option)
            if not isinstance(value, str) or not value:
                raise ValueError(f'solution_ablation.{option} is required for {self.mode}.')
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[1] / path
            payload = path.read_bytes()
            sources[option] = hashlib.sha256(payload).hexdigest()
            return yaml.safe_load(payload) if as_yaml else json.loads(payload)

        if self.mode in ('wrong', 'unrelated'):
            rows = read('train_pool_path')
            for row in rows:
                assert isinstance(row['idx'], str) and re.fullmatch('[0-9]{5}', row['idx'])
                assert isinstance(row['question'], str) and row['question'].strip()
                assert isinstance(row['solution'], str) and row['solution'].strip()
                self.pool.append(dict(idx=row['idx'], question=row['question'], solution=row['solution']))
            if len({row['idx'] for row in self.pool}) != len(self.pool):
                raise ValueError('Training demonstration pool contains duplicate idx.')
            if self.mode == 'wrong':
                for row in read('error_solution_path'):
                    if row['idx'] in self.errors or not isinstance(row['error_solution'], str) or not row['error_solution'].strip():
                        raise ValueError('Invalid or duplicate error solution.')
                    self.errors[row['idx']] = row['error_solution']
                if set(self.errors) != {row['idx'] for row in self.pool}:
                    raise ValueError('Wrong-solution idx set differs from the primary dataset.')
            elif len(self.pool) < 2:
                raise ValueError('Unrelated demonstrations require at least two records.')
        elif self.mode == 'simple':
            for index, row in enumerate(read('simple_pool_path')):
                solution = row.get('solution')
                if isinstance(solution, str) and solution.strip():
                    self.pool.append(dict(idx=f'gsm8k:{index:05d}', question=row['question'], solution=solution))
            if not self.pool:
                raise ValueError('GSM8K has no non-empty solutions yet; run the correct-solution collection first.')
        elif self.mode in ('fixed', 'meaningless'):
            self.case = read('cases_path', as_yaml=True)[self.mode]
            if not all(isinstance(self.case.get(key), str) and self.case[key].strip() for key in ('question', 'solution')):
                raise ValueError('A fixed demonstration requires question and solution strings.')
        self.signature = digest(dict(version=1, mode=self.mode, seed=self.seed, sources=sources))

    def apply(self, records, *, batch_id):
        selected, audit = [], []
        for position, record in enumerate(records):
            identity = record.get('idx', digest(record['question']))
            rng = random.Random(int(digest([self.seed, self.mode, batch_id, position, identity]), 16))
            reference_question, solution, source_idx = record['question'], record['solution'], identity
            extra = {}
            if self.mode == 'wrong':
                solution = self.errors[identity]
            elif self.mode == 'unrelated':
                eligible = None
                for _ in range(64):
                    candidate = rng.choice(self.pool)
                    if candidate['idx'] != identity and candidate['question'] != record['question'] and candidate['solution'] != record['solution']:
                        eligible = candidate
                        break
                if eligible is None:
                    eligible = next((row for row in self.pool if row['idx'] != identity and row['question'] != record['question']
                                     and row['solution'] != record['solution']), None)
                if eligible is None:
                    raise ValueError('No distinct unrelated solution is available.')
                reference_question, solution, source_idx = eligible['question'], eligible['solution'], eligible['idx']
            elif self.mode == 'simple':
                candidate = rng.choice(self.pool)
                reference_question, solution, source_idx = candidate['question'], candidate['solution'], candidate['idx']
            elif self.case is not None:
                reference_question, solution, source_idx = self.case['question'], self.case['solution'], self.mode
            elif self.mode == 'shuffle':
                pieces = split_solution(solution)
                order = list(range(len(pieces)))
                rng.shuffle(order)
                if len(order) > 1 and order == list(range(len(pieces))):
                    order = order[1:] + order[:1]
                solution = ''.join(pieces[index] for index in order)
                extra = dict(fragment_count=len(pieces), changed_order=solution != record['solution'])
            prepared = {**record, 'solution': solution, '_solution_example_question': reference_question}
            assert prepared['question'] == record['question'] and prepared['answer'] == record['answer']
            selected.append(prepared)
            audit.append(dict(current_idx=identity, source_idx=source_idx, mode=self.mode,
                              current_question_sha256=digest(record['question']),
                              example_question_sha256=digest(reference_question),
                              solution_sha256=digest(solution), **extra))
        return selected, dict(batch_id=batch_id, selector_signature=self.signature, records=audit)

    @staticmethod
    def write_audit(output_dir, audit):
        path = Path(output_dir) / 'solution_ablation' / (audit['batch_id'] + '.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.json.partial')
        temporary.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(path)
