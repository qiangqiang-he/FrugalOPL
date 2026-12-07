"""Filter wrong-solution texts by tokenizer length, then export an indexed pair."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


BASE_NAME = 'openthoughts_math_27K.json'
ERROR_NAME = 'openthoughts_math_error_solutions_27K.json'
FILE_SIZE_LIMIT = 100_000_000


def split_dataset(source, output_dir, tokenizer, *, max_tokens=2048,
                  batch_size=256, expected_source_sha256=None):
    source, output_dir = Path(source).resolve(), Path(output_dir).resolve()
    destinations = [output_dir / BASE_NAME, output_dir / ERROR_NAME]
    if any(path.exists() for path in destinations):
        raise FileExistsError('Split destinations already exist; refusing to overwrite them.')
    if max_tokens < 1 or batch_size < 1:
        raise ValueError('Token limit and tokenizer batch size must be positive.')
    original = source.read_bytes()
    source_hash = hashlib.sha256(original).hexdigest()
    if expected_source_sha256 and source_hash != expected_source_sha256:
        raise ValueError('Input fingerprint differs from the expected desktop dataset.')
    records = json.loads(original)
    if not isinstance(records, list) or not records:
        raise ValueError('Input must be a non-empty JSON array.')
    for position, row in enumerate(records, 1):
        if not isinstance(row, dict) or not {'question', 'solution', 'error_solution', 'answer'} <= row.keys():
            raise ValueError(f'Missing required fields at input row {position}.')
        if not all(isinstance(row[key], str) and row[key].strip()
                   for key in ('question', 'error_solution')):
            raise ValueError(f'Empty question/error_solution at input row {position}.')
        if row['answer'] is None or not str(row['answer']).strip():
            raise ValueError(f'Empty answer at input row {position}.')
    if len({row['question'] for row in records}) != len(records):
        raise ValueError('Input questions must be unique.')

    retained, rejected, all_lengths, kept_lengths = [], [], [], []
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        encoded = tokenizer([row['error_solution'] for row in chunk],
                            add_special_tokens=False, truncation=False, padding=False,
                            return_attention_mask=False)
        token_ids = encoded['input_ids']
        if len(token_ids) != len(chunk):
            raise ValueError('Tokenizer returned an unexpected batch size.')
        for position, (row, ids) in enumerate(zip(chunk, token_ids), start + 1):
            length = len(ids)
            all_lengths.append(length)
            if length > max_tokens:
                rejected.append({'source_row': position, 'tokens': length})
            else:
                retained.append(row)
                kept_lengths.append(length)
        if (start // batch_size) % 8 == 0 or start + len(chunk) == len(records):
            print('SPLIT_PROGRESS ' + json.dumps(dict(checked=start + len(chunk),
                  total=len(records), retained=len(retained), removed=len(rejected))), flush=True)
    if not retained or len(retained) > 99999:
        raise ValueError('Retained count must fit nonzero five-digit indices.')
    base, errors = [], []
    for number, row in enumerate(retained, 1):
        identity = f'{number:05d}'
        base.append(dict(idx=identity, question=row['question'],
                         solution=row['solution'], answer=row['answer']))
        errors.append(dict(idx=identity, error_solution=row['error_solution']))
    serialized = [(json.dumps(rows, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
                  for rows in (base, errors)]
    if any(len(payload) >= FILE_SIZE_LIMIT for payload in serialized):
        raise ValueError('An output is not smaller than 100 MB; no outputs have been written.')
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError('Source changed during tokenization.')
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for path, payload in zip(destinations, serialized):
        temporary = path.with_suffix('.json.partial')
        temporary.write_bytes(payload)
        temporary.replace(path)
        outputs.append(dict(file=path.name, bytes=len(payload),
                            sha256=hashlib.sha256(payload).hexdigest()))
    report = dict(source_sha256=source_hash, input_records=len(records),
                  removed_overlong=len(rejected), retained_records=len(retained),
                  tokenizer=getattr(tokenizer, 'name_or_path', type(tokenizer).__name__),
                  add_special_tokens=False, max_error_solution_tokens=max_tokens,
                  max_tokens_before=max(all_lengths), max_tokens_after=max(kept_lengths),
                  mean_tokens_after=sum(kept_lengths) / len(kept_lengths),
                  exactly_at_limit=sum(length == max_tokens for length in kept_lengths),
                  first_idx='00001', last_idx=base[-1]['idx'], outputs=outputs,
                  rejected_source_rows=rejected)
    (output_dir / 'split_dataset_summary.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('SPLIT_COMPLETE ' + json.dumps({k: v for k, v in report.items()
                                       if k != 'rejected_source_rows'}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--expected-source-sha256')
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    split_dataset(args.input, args.output_dir, tokenizer, max_tokens=args.max_tokens,
                  expected_source_sha256=args.expected_source_sha256)


if __name__ == '__main__':
    main()
