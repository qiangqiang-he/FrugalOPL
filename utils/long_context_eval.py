"""Continuous TP evaluation of the OPTS bundle, without a training Actor."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

from utils import eval as evaluation
from utils.answer_verifier import verify_dataset_response_answer
from utils.evaluation_logging import EvaluationLogger
from utils.prompts import MATH_PROMPT, render_prompt_from_record


def replica_groups(actor):
    ids = actor["gpu_ids"]
    tp = actor["engine"]["tensor_parallel_size"]
    if (not ids or any(type(i) is not int or i < 0 for i in ids)
            or len(set(ids)) != len(ids) or type(tp) is not int or tp != 2 or len(ids) % tp):
        raise ValueError("Expected distinct GPU pairs for TP=2")
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.split(",") != list(map(str, ids)):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the same ordered IDs as actor.gpu_ids")
    if actor["engine"]["enforce_eager"] is not False:
        raise ValueError("This evaluation requires CUDA Graphs")
    return [ids[i:i + tp] for i in range(0, len(ids), tp)]


def prepare_rows(options, raw):
    data = json.loads(raw)
    names = options["datasets"]
    limit = options.get("max_examples")
    if not names or len(set(names)) != len(names) or set(names) != set(data):
        raise ValueError("Configured datasets must cover every OPTS_test key exactly once")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("max_examples must be a positive integer or null")
    profiles = options["profiles"]
    if not profiles:
        raise ValueError("No reasoning profile selected")
    sizes = options.get("dataset_sizes")
    if sizes is not None and {name: len(data[name]) for name in names} != sizes:
        raise ValueError("Incomplete OPTS_test bundle. Check dataset sizes before launching.")
    rows = []
    for name in names:
        if not data[name]:
            raise ValueError(f"Empty dataset {name}")
        for index, record in enumerate(data[name][:limit]):
            if not record["question"].strip() or record["answer"] is None or not str(record["answer"]).strip():
                raise ValueError(f"Missing question or answer at {name}[{index}]")
            for level in profiles:
                label = name if len(profiles) == 1 else f"{name}_{level}"
                rows.append((label, name, index, level, record["question"], str(record["answer"])))
    return rows


def encode_prompts(tokenizer, rows, options, context):
    profiles = options["profiles"]
    for level, flags in profiles.items():
        expected = ({"enable_thinking": False} if level == "off"
                    else {"enable_thinking": True, "reasoning_effort": level})
        if level not in {"off", "low", "medium", "xhigh"} or flags != expected:
            raise ValueError(f"Invalid Qwen3.8 reasoning profile {level}")
    prompts = []
    for _, name, idx, level, question, _ in rows:
        text = render_prompt_from_record(MATH_PROMPT, {"question": question})
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, return_dict=False,
            add_generation_prompt=True, preserve_thinking=True, **profiles[level])
        if not isinstance(ids, list) or not ids or not isinstance(ids[0], int):
            raise TypeError("Expected native chat template token IDs")
        if len(ids) + options["generation"]["max_response_length"] > context:
            raise ValueError(f"Insufficient context at {name}[{idx}], {level}, prompt={len(ids)}")
        prompts.append(ids)
    return prompts


def _generate(config, group, prompts, jobs, events):
    os.environ.update(CUDA_VISIBLE_DEVICES=",".join(map(str, group)), HF_HUB_OFFLINE="1",
                      VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="1")
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    run = config["run"]
    actor = config["actor"]
    model = run["policy"]["model_name_or_path"]
    opts = actor["evaluation"]
    g = opts["generation"]
    budget, n, _ = evaluation.evaluation_batch_limits(opts)
    stop = json.loads((Path(model) / "generation_config.json").read_bytes())["eos_token_id"]
    llm = LLM(model=model, dtype=run["policy"]["dtype"], seed=g["seed"],
              disable_log_stats=False, **actor["engine"])
    engine = llm.llm_engine
    try:
        actual = engine.vllm_config
        mode = actual.compilation_config.cudagraph_mode
        if (actual.model_config.enforce_eager is not False or not mode.has_full_cudagraphs()
                or actual.parallel_config.tensor_parallel_size != len(group)
                or actual.model_config.max_model_len != actor["engine"]["max_model_len"]):
            raise RuntimeError(f"Unexpected TP, context or CUDA Graph settings on GPUs {group}: {mode}")
        print(f"Ready GPUs={group} TP={actual.parallel_config.tensor_parallel_size} "
              f"enforce_eager=False graph={mode} context={actual.model_config.max_model_len} "
              f"max_tokens={g['max_response_length']} profiles={list(opts['profiles'])}", flush=True)
        events.put(dict(kind="ready"))
        pending = set()
        exhausted = False
        steps = tokens = last_tokens = 0
        last_elapsed = 0.0
        start = time.monotonic()
        # Keep a bounded request window. A single very long tail must not hold
        # the next 64 replies behind a generate() batch barrier.
        while pending or not exhausted:
            while not exhausted and len(pending) < budget:
                job = jobs.get()
                if job is None:
                    exhausted = True
                    break
                params = SamplingParams(
                    temperature=g["temperature"], top_p=g["top_p"], top_k=g["top_k"],
                    seed=g["seed"] + job, max_tokens=g["max_response_length"],
                    stop_token_ids=stop if isinstance(stop, list) else [stop],
                    detokenize=False, output_kind=RequestOutputKind.FINAL_ONLY)
                prompt = llm._preprocess_cmpl_one({"prompt_token_ids": prompts[job // n]})
                engine.add_request(str(job), prompt, params)
                pending.add(job)
            if not pending:
                break
            for result in engine.step():
                if not result.finished:
                    continue
                output, = result.outputs
                job = int(result.request_id)
                pending.remove(job)
                if not output.token_ids or output.finish_reason not in {"stop", "length"}:
                    raise RuntimeError(f"Invalid generation for {job}: {output.finish_reason}")
                count = len(output.token_ids)
                tokens += count
                truncated = output.finish_reason == "length"
                text = "" if truncated else llm.get_tokenizer().decode(
                    output.token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                events.put(dict(kind="reply", job=job, length=count, truncated=truncated, text=text))
            steps += 1
            if steps % 512 == 0 or not pending:
                elapsed = time.monotonic() - start
                # V1 updates these CPU counters even with FINAL_ONLY outputs.
                # Include unfinished generations without a per-step GPU sync.
                live = sum(state.stats.num_generation_tokens
                           for state in engine.output_processor.request_states.values())
                generated = tokens + live
                rate = (generated - last_tokens) / (elapsed - last_elapsed)
                last_tokens, last_elapsed = generated, elapsed
                left = len(pending) * g["max_response_length"] - live
                tail = ""
                if exhausted and rate > 0:
                    tail = f" ETA_at_length_cap={left / rate:.1f}s"
                print(f"GPUs={group} steps={steps} active_or_queued={len(pending)} "
                      f"tokens={generated} recent_tok/s={rate:.1f} elapsed={elapsed:.1f}s "
                      f"steps/s={steps / elapsed:.2f}{tail}", flush=True)
        engine.do_log_stats()
    finally:
        engine.engine_core.shutdown()


def _worker(config, group, prompts, jobs, events, release):
    try:
        _generate(config, group, prompts, jobs, events)
        events.put(dict(kind="done"))
        release.wait()
    except Exception as exc:
        events.put(dict(kind="error", gpu_id=group, error=str(exc), traceback=traceback.format_exc()))


def _evaluate(config, groups, prompts, rows, scores, journal):
    ctx = mp.get_context("spawn")
    jobs, events, release = ctx.Queue(), ctx.Queue(), ctx.Event()
    n = config["actor"]["evaluation"]["rollouts_per_prompt"]
    total = len(rows) * n
    initial = len(scores)
    if initial == total:
        return
    workers = [ctx.Process(target=_worker, args=(config, group, prompts, jobs, events, release),
                           name=f"TP-{group[0]}") for group in groups[:total - initial]]
    try:
        for worker in workers:
            worker.start()
        for _ in workers:
            if evaluation._worker_message_or_raise(events, workers)["kind"] != "ready":
                raise RuntimeError("Missing TP replica readiness")
        start = last_report = time.monotonic()
        for job in range(total):
            if job not in scores:
                jobs.put(job)
        for _ in workers:
            jobs.put(None)
        finished = 0
        while finished < len(workers):
            msg = evaluation._worker_message_or_raise(events, workers)
            if msg["kind"] == "done":
                finished += 1
                continue
            job = msg["job"]
            if not 0 <= job < total or job in scores:
                raise ValueError(f"Duplicate or unknown reply {job}")
            _, name, _, _, _, answer = rows[job // n]
            correct = not msg["truncated"] and bool(verify_dataset_response_answer(msg["text"], answer, name))
            score = dict(rollout_index=job % n, response_token_length=msg["length"],
                         response_truncated=msg["truncated"], score=float(correct), correct=correct)
            scores[job] = score
            journal.write(json.dumps([job, score]) + "\n")
            journal.flush()
            count = len(scores)
            elapsed = time.monotonic() - start
            rate = (count - initial) / elapsed
            eta = (total - count) / rate
            if count <= initial + 8 or count % 16 == 0 or count == total or time.monotonic() - last_report >= 30:
                last_report = time.monotonic()
                print(f"Eval: {count}/{total} elapsed={elapsed:.1f}s {rate:.3f} replies/s "
                      f"ETA_by_replies={eta:.1f}s", flush=True)
                print("GPU_PROGRESS", json.dumps(dict(phase="eval", step=count, total=total,
                      remaining_seconds=round(eta, 1), updated_at=int(time.time()))), flush=True)
        if len(scores) != total:
            raise RuntimeError(f"Incomplete evaluation: {len(scores)} of {total}")
    finally:
        release.set()
        jobs.cancel_join_thread()
        for worker in workers:
            if worker.pid is not None:
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=10)


def summarize(rows, scores, n):
    datasets = {}
    all_questions = []
    for i, (label, _, _, _, _, _) in enumerate(rows):
        question = {"rollouts": [scores[i * n + j] for j in range(n)]}
        datasets.setdefault(label, []).append(question)
        all_questions.append(question)
    summary = {"overall": evaluation.compute_metrics(all_questions, rollouts_per_prompt=n), "datasets": {}}
    for label, questions in datasets.items():
        metrics = evaluation.compute_metrics(questions, rollouts_per_prompt=n)
        evaluation._print_metrics(label, metrics)
        summary["datasets"][label] = dict(metrics=metrics)
    return summary


def run_long_context(config):
    from transformers import AutoTokenizer

    actor, run = config["actor"], config["run"]
    opts = actor["evaluation"]
    groups = replica_groups(actor)
    _, n, _ = evaluation.evaluation_batch_limits(opts)
    if actor.get("lora", {}).get("path") or actor.get("lora", {}).get("enabled"):
        raise ValueError("Long-context evaluation requires the unmodified base model")
    model = Path(run["policy"]["model_name_or_path"]).expanduser().resolve(strict=True)
    run["policy"]["model_name_or_path"] = str(model)
    raw = Path(opts["dataset_path"]).read_bytes()
    rows = prepare_rows(opts, raw)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompts = encode_prompts(tokenizer, rows, opts, actor["engine"]["max_model_len"])
    if len(opts["profiles"]) == 1:
        # EvaluationLogger uses this field for the thinking-mode label.
        opts["enable_thinking"] = next(iter(opts["profiles"].values()))["enable_thinking"]
    elif run.get("swanlab", {}).get("enabled"):
        raise ValueError("Use one reasoning profile per SwanLab run")
    for level in opts["profiles"]:
        # A tokenizer can silently ignore unknown template arguments. Check
        # native control text before allocating any GPU for this run.
        i = next(i for i, row in enumerate(rows) if row[3] == level)
        text = tokenizer.decode(prompts[i], skip_special_tokens=False)
        suffix = "<think>\n\n</think>\n\n" if level == "off" else "<think>\n"
        instruction = text.split("<|im_start|>user", 1)[0]
        if (not text.endswith(suffix)
                or (level in {"low", "xhigh"} and f"Reasoning effort is set to {level}." not in instruction)
                or (level in {"off", "medium"} and "Reasoning effort is set to" in instruction)):
            raise ValueError(f"The loaded chat template did not apply profile {level!r}")
    print(f"TP replicas={groups} questions={len(rows)} replies={len(rows)*n} "
          f"longest_prompt={max(map(len, prompts))} max_tokens={opts['generation']['max_response_length']}",
          flush=True)
    root = evaluation._output_directory(config, config_path=None)
    root.mkdir(parents=True, exist_ok=True)
    run["evaluation_dataset_sha256"] = hashlib.sha256(raw).hexdigest()
    signature = hashlib.sha256(json.dumps([config, prompts], sort_keys=True).encode()).hexdigest()
    path = root / "scores.jsonl"
    identity = root / "identity.json"
    if identity.exists() or path.exists():
        if not identity.exists() or json.loads(identity.read_bytes())["signature"] != signature:
            raise ValueError("Run configuration, data or prompts changed. Use a new output directory.")
    else:
        evaluation.write_json(identity, dict(signature=signature, config=config))
    scores = {}
    if path.exists():
        for line in path.read_bytes().splitlines():
            job, score = json.loads(line)
            if job in scores or not 0 <= job < len(rows) * n or score["rollout_index"] != job % n:
                raise ValueError("Invalid or duplicate saved reply")
            scores[job] = score
        print(f"Recovered {len(scores)}/{len(rows) * n} scores", flush=True)
    policy = dict(mode="base", base_model_name_or_path=str(model))
    logger = EvaluationLogger(config, root, policy)
    try:
        logger.start()
        with path.open("a", encoding="utf-8") as journal:
            _evaluate(config, groups, prompts, rows, scores, journal)
        summary = summarize(rows, scores, n)
        summary.update(run_name=run["name"], swanlab=logger.identity)
        evaluation.write_json(root / "summary.json", summary)
        logger.log_summary(summary)
    except BaseException as error:
        logger.finish(error=error)
        raise
    logger.finish()
