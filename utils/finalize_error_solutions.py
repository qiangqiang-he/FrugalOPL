"""Audit collected wrong answers and export the requested four-field dataset."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

from utils.error_solution_collection import CandidateGrader, atomic_json


FIELDS = ['question', 'solution', 'error_solution', 'answer']


def finalize(input_path, run_dir, output_path, *, grader=None):
    source, directory, destination = map(lambda p: Path(p).resolve(), (input_path, run_dir, output_path))
    if destination == source:
        raise ValueError('Final export must not overwrite the immutable collection input.')
    manifest = json.loads((directory/'manifest.json').read_text())
    source_bytes = source.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != manifest['source_sha256']:
        raise ValueError('Collection input fingerprint changed.')
    records = json.loads(source_bytes)
    if len(records) != manifest['records']:
        raise ValueError('Collection input count changed.')
    database = sqlite3.connect('file:' + str(directory/'state.sqlite3') + '?mode=ro', uri=True)
    try:
        database.execute('BEGIN')
        selected = database.execute('SELECT id,solution,tokens FROM questions WHERE solution IS NOT NULL ORDER BY id').fetchall()
    finally:
        database.close()
    if not selected:
        raise ValueError('No collected solutions are available.')
    owned = grader is None
    grader = CandidateGrader(5) if owned else grader
    result, rejected = [], []
    lengths = []
    try:
        for checked, (identity, text, tokens) in enumerate(selected, 1):
            row = records[identity]
            if not str(row.get('question', '')).strip() or row.get('answer') is None or not str(row['answer']).strip():
                raise ValueError(f'Invalid original question/answer at record {identity}.')
            if 'solution' not in row:
                raise ValueError(f'Missing original solution at record {identity}.')
            status = grader(text, False, tokens, str(row['answer']), manifest['sampling']['max_response_length'])
            # A fresh isolated process can retry transient symbolic timeouts;
            # uncertainty after these retries is never exported as a wrong answer.
            if owned:
                for _ in range(2):
                    if status != 'unverifiable':
                        break
                    grader.close()
                    status = grader(text, False, tokens, str(row['answer']), manifest['sampling']['max_response_length'])
            if status == 'wrong':
                result.append(dict(question=row['question'], solution=row['solution'],
                                   error_solution=text, answer=row['answer']))
                lengths.append(tokens)
            else:
                rejected.append(dict(record_index=identity, reason=status))
            if checked % 1000 == 0 or checked == len(selected):
                print('FINALIZE_PROGRESS ' + json.dumps(dict(checked=checked,total=len(selected),
                      retained=len(result),rejected=len(rejected))),flush=True)
    finally:
        if owned:
            grader.close()
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest['source_sha256']:
        raise RuntimeError('Collection input changed during finalization.')
    if not result or len({r['question'] for r in result}) != len(result):
        raise RuntimeError('The final dataset is empty or contains duplicate questions.')
    atomic_json(destination, result)
    report = dict(input_questions=len(records),collected_questions=len(selected),
        removed_uncollected=len(records)-len(selected),audit_rejected=len(rejected),
        rejected_reasons=dict(Counter(r['reason'] for r in rejected)),retained_questions=len(result),
        fields=FIELDS,mean_error_solution_tokens=sum(lengths)/len(lengths),max_error_solution_tokens=max(lengths),
        source_sha256=manifest['source_sha256'],output_path=str(destination),
        output_bytes=destination.stat().st_size,output_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    atomic_json(directory/'finalization_rejected.json',rejected)
    atomic_json(directory/'finalized_dataset.json',report)
    print('FINALIZED_DATASET ' + json.dumps(report),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    finalize(args.input,args.run_dir,args.output)


if __name__=='__main__':
    main()
