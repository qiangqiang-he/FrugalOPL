"""Sequential logits and parameter sweeps with FrugalOPL's evaluation prompt and grader."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import random
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from utils import answer_verifier
from utils.eval import build_question_results, compute_metrics, evaluation_batch_limits, write_json
from utils.prompts import MATH_PROMPT, render_prompt_from_record


def read_json(path):
    return json.loads(Path(path).read_bytes())


def check_vocab(left, right, family, allow_reserved):
    a, b = left.get_vocab(), right.get_vocab()
    if a == b:
        return None
    left_only = {(f"<|extra_id_{i+1}|>", 100266+i) for i in range(10)}
    right_only = {(f"<|extra_id_{i+1}|>", 100270+i) for i in range(6)}
    right_only.update((s, 100266+i) for i, s in enumerate(
        ("<functions>", "</functions>", "<function_calls>", "</function_calls>")))
    if (family == "olmo3" and allow_reserved and a.items() - b.items() == left_only
            and b.items() - a.items() == right_only):
        return (100266, 100276)
    raise ValueError("Incompatible token ID mappings")


def fusion_options(config):
    modes = [key for key in ("parameter_fusion", "logits_fusion")
             if config.get(key, {}).get("enabled", False)]
    if len(modes) != 1:
        raise ValueError("Enable exactly one fusion method")
    return config[modes[0]], modes[0] == "parameter_fusion"


def prepare_prompts(paths, records, engine, generation, fusion, *, parameters=False):
    from transformers import AutoTokenizer

    configs = [read_json(p / "config.json") for p in paths]
    family = configs[0]["model_type"]
    for cfg in configs:
        cfg.pop("transformers_version", None)
        cfg["dtype"] = cfg.pop("torch_dtype", cfg.get("dtype"))
    if configs[0] != configs[1] or family not in ("qwen3", "olmo3"):
        raise ValueError("Expected matching Qwen3 or OLMo3 architectures")
    tokenizers = [AutoTokenizer.from_pretrained(p, local_files_only=True) for p in paths]
    excluded = check_vocab(*tokenizers, family, parameters or fusion.get("exclude_olmo_reserved", False))
    stops = [read_json(p / "generation_config.json")["eos_token_id"] for p in paths]
    if stops[0] != stops[1] or tokenizers[0].eos_token_id != tokenizers[1].eos_token_id:
        raise ValueError("EOS token IDs differ")
    prompts = []
    if parameters:
        if fusion.get("template") != "student" or paths[0] == paths[1]:
            raise ValueError("Use two distinct checkpoints and the fixed student template")
        # Validate the teacher's vocabulary but never render or decode with it.
        tokenizers = tokenizers[:1]
    for side, tokenizer in zip(("a", "b"), tokenizers):
        rows = []
        flags = fusion.get(f"template_kwargs_{side}", {})
        for record in records:
            message = dict(role="user", content=render_prompt_from_record(
                MATH_PROMPT, {"question": record["question"]}))
            text = tokenizer.apply_chat_template([message], tokenize=False, add_generation_prompt=True, **flags)
            if parameters and not text.rstrip().endswith("<think>"):
                raise ValueError("Expected the student's native Thinking generation prompt")
            rows.append(tokenizer.encode(text, add_special_tokens=False))
        prompts.append(rows)
    delta = {0} if parameters else {len(a) - len(b) for a, b in zip(*prompts, strict=True)}
    if paths[0] == paths[1] and any(a == b for a, b in zip(*prompts, strict=True)):
        raise ValueError("The two modes rendered identical prompts")
    if min(delta) < 0 < max(delta):
        raise ValueError("The longer template must be consistent across this dataset")
    width = max(max(map(len, rows)) for rows in prompts)
    if width + generation["max_response_length"] > engine["max_model_len"]:
        raise ValueError("Insufficient context for prompt plus the full generation budget")
    description = ("fixed student Thinking template, tokenizer=A" if parameters
                   else f"excluded={excluded}, prompt delta A-B={delta}")
    print(f"family={family}, vocab={configs[0]['vocab_size']}, {description}, max prompt={width}, "
          f"EOS={stops[0]}", flush=True)
    stop = stops[0]
    return tokenizers, prompts, stop if isinstance(stop, list) else [stop], min(delta) < 0, width, family, excluded


def create_llm(paths, primary_is_b, width, options, seed, reference, family, excluded, *,
               sources=None, max_prompt_shift=0):
    # Keep registry, worker, and engine together, with one process per device.
    # vLLM 0.19.1 hashes the same forward function identically for both
    # towers in its AOT disk cache. That can bake the primary attention
    # layer names into the partner. Compile with separate model tags instead.
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_USE_V2_MODEL_RUNNER="0",
                      VLLM_USE_AOT_COMPILE="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import vllm
    from vllm import LLM, ModelRegistry

    if vllm.__version__.split("+")[0] != "0.19.1":
        raise RuntimeError(f"Fusion targets vLLM 0.19.1, got {vllm.__version__}")
    if options["enforce_eager"] is not False or options["tensor_parallel_size"] != 1:
        raise ValueError("Fusion requires CUDA graphs and one GPU per replica")
    if options["enable_prefix_caching"] or options["compilation_config"]["cudagraph_mode"] != "FULL_DECODE_ONLY":
        raise ValueError("Use private KV pages and FULL_DECODE_ONLY for paired generation")
    primary = int(primary_is_b) if reference is None else reference
    custom = {}
    if sources is not None:
        from engine.parameter_fusion import register_sources
        custom = dict(worker_cls="engine.parameter_fusion.ParameterWorker",
                      load_format=register_sources(sources))
    elif reference is None:
        name = "FusionOlmo3ForCausalLM" if family == "olmo3" else "FusionQwen3ForCausalLM"
        ModelRegistry.register_model(name, f"engine.fusion_qwen3:{name}")
        custom = dict(hf_overrides={"architectures": [name]},
                      worker_cls="engine.fusion_qwen3.FusionWorker",
                      additional_config=dict(primary_is_b=primary_is_b, prompt_capacity=width,
                                             max_prompt_shift=max_prompt_shift,
                                             share_weights=paths[0] == paths[1], excluded_ids=excluded,
                                             partner_path=str(paths[1 - primary])))
    options = dict(options)
    options.setdefault("async_scheduling", False)
    options.setdefault("attention_config", {"backend": "FLASH_ATTN", "flash_attn_version": 2})
    engine = LLM(model=str(paths[primary]), dtype="bfloat16", generation_config="vllm",
                 seed=seed, **options, **custom)
    if family == "olmo3" and options.get("disable_hybrid_kv_cache_manager") is False:
        scheduler = engine.llm_engine.engine_core.engine_core.scheduler
        groups = scheduler.kv_cache_config.kv_cache_groups
        if len(groups) <= 1:
            raise RuntimeError("OLMo hybrid KV allocation requested but no separate page tables were created")
        print(f"OLMo KV groups={len(groups)} retained_windows="
              f"{[getattr(group.kv_cache_spec, 'sliding_window', None) for group in groups]} "
              f"async_scheduling={scheduler.scheduler_config.async_scheduling}", flush=True)
    if sources is None and reference is None:
        status, = engine.collective_rpc("fusion_status")
        print("Fusion backend", status, flush=True)
        if (status["enforce_eager"] or status["graph_mode"] != "FULL_DECODE_ONLY"
                or not status["graph_count"] or not status["separate_kv"]):
            raise RuntimeError("Failed to verify paired KV storage or CUDA graphs")
    return engine


def generate(config, inbox, records, sources=None):
    """Keep weights resident. The coordinator releases one coefficient at a time."""
    actor = config["actor"]
    fusion, parameters = fusion_options(config)
    if parameters != (sources is not None):
        raise ValueError("Unexpected parameter source state")
    evaluation, options = actor["evaluation"], actor["engine"]
    g = evaluation["generation"]
    paths = [Path(p) for p in (config["run"]["policy"]["model_name_or_path"], fusion["model_b"])]
    tokenizers, prompts, stop, primary_is_b, width, family, excluded = prepare_prompts(
        paths, records, options, g, fusion, parameters=parameters)
    reference = 0 if parameters else fusion.get("reference")
    shift = 0 if parameters else max(abs(len(a) - len(b)) for a, b in zip(*prompts, strict=True))
    engine = create_llm(paths, primary_is_b, width, options, g["seed"], reference, family, excluded,
                        sources=sources, max_prompt_shift=shift)
    active = reference
    try:
        while (jobs := inbox.get()) is not None:
            if not jobs:
                continue
            if len({c for c, _, _ in jobs}) != 1:
                raise ValueError("A generation phase must have exactly one coefficient")
            c = jobs[0][0]
            endpoint = int(c) if fusion.get("single_model_endpoints") and c in (0, 1) else reference
            if parameters:
                if engine.llm_engine.has_unfinished_requests():
                    raise RuntimeError("Cannot replace parameters with live requests")
                started = time.monotonic()
                status, = engine.collective_rpc("install_parameters", args=(c, sources))
                print(f"GPU {os.environ['CUDA_VISIBLE_DEVICES']} installed lambda={c} "
                      f"in {time.monotonic() - started:.2f}s {status}", flush=True)
            elif active != endpoint:
                if engine.llm_engine.has_unfinished_requests():
                    raise RuntimeError("Cannot switch models with live requests")
                status, = engine.collective_rpc("select_endpoint", args=(endpoint,))
                if (status["endpoint"] != endpoint or status["enforce_eager"]
                        or status["graph_mode"] != "FULL_DECODE_ONLY" or not status["graph_count"]):
                    raise RuntimeError(f"Failed to capture new decode path: {status}")
                active = endpoint
                print(f"GPU {os.environ['CUDA_VISIBLE_DEVICES']} switched {status}", flush=True)
            primary = int(primary_is_b) if active is None else active
            mode = "fusion" if active is None else ("A", "B")[active]
            if parameters:
                mode = "parameters"
            print(f"GPU {os.environ['CUDA_VISIBLE_DEVICES']} lambda={c} "
                  f"mode={mode} trajectories={len(jobs)}", flush=True)
            yield from decode_phase(engine, tokenizers[primary], prompts, primary, stop, jobs, evaluation, active)
            if engine.llm_engine.has_unfinished_requests():
                raise RuntimeError("Undrained vLLM requests at lambda boundary")
    finally:
        engine.llm_engine.engine_core.shutdown()
        from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
        cleanup_dist_env_and_memory()


def decode_phase(engine, tokenizer, prompts, primary, stop, jobs, evaluation, reference):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    g = evaluation["generation"]
    pending = {}
    # V1 in-process requests keep counters even across preemption. Read them
    # only at reporting boundaries, never synchronize the GPU to sample stats.
    scheduler = engine.llm_engine.engine_core.engine_core.scheduler
    requests = {}
    done_tokens = done_preemptions = 0
    start = time.monotonic()
    previous_elapsed = previous_tokens = 0
    cursor = 0
    steps = 0
    while cursor < len(jobs) or pending:
        capacity = evaluation["rollouts_per_batch"] - len(pending)
        if cursor < len(jobs) and (not pending or capacity >= evaluation["rollouts_per_batch"] // 2):
            batch = jobs[cursor:cursor + capacity]
            for index, (coefficient, question, sample) in enumerate(batch, cursor):
                request = {"prompt_token_ids": prompts[primary][question]}
                extra = None if reference is not None else dict(
                    partner_prompt=prompts[1 - primary][question], coefficient=coefficient)
                seed = g["seed"] + question * evaluation["rollouts_per_prompt"] + sample
                params = SamplingParams(temperature=g["temperature"], top_p=g["top_p"],
                                        top_k=g["top_k"], max_tokens=g["max_response_length"],
                                        seed=seed, detokenize=False, stop_token_ids=stop,
                                        output_kind=RequestOutputKind.FINAL_ONLY, extra_args=extra)
                # vLLM returns an internal UUID-suffixed key on submission,
                # but RequestOutput carries the caller's external ID.
                request_id = f"{coefficient}:{index}"
                internal = engine.llm_engine.add_request(request_id, engine._preprocess_cmpl_one(request), params)
                requests[request_id] = scheduler.requests[internal]
                pending[request_id] = coefficient, question, sample
            cursor += len(batch)
        results = engine.llm_engine.step()
        steps += 1
        for result in results:
            if not result.finished:
                continue
            output, = result.outputs
            if output.finish_reason not in ("length", "stop") or not output.token_ids:
                raise RuntimeError(f"Unexpected generation result {output.finish_reason}")
            tokens = output.token_ids
            req = requests.pop(result.request_id)
            done_tokens += len(tokens)
            done_preemptions += req.num_preemptions
            # For aggregate-only evaluation length-capped replies always score
            # zero. Never detokenize, parse or send their 16K token arrays.
            if output.finish_reason == "length" and not evaluation.get("save_rollouts", True):
                yield pending.pop(result.request_id), dict(truncated_length=len(tokens))
                continue
            tokens = list(tokens)
            response = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            yield pending.pop(result.request_id), dict(token_ids=tokens, response=response,
                                                        finish_reason=output.finish_reason)
        if steps % 512 == 0 or (cursor == len(jobs) and not pending):
            elapsed = time.monotonic() - start
            generated = done_tokens + sum(r.num_output_tokens for r in requests.values())
            preemptions = done_preemptions + sum(r.num_preemptions for r in requests.values())
            # One remaining long sequence can run far below the full-batch rate.
            recent = (generated - previous_tokens) / (elapsed - previous_elapsed)
            previous_elapsed, previous_tokens = elapsed, generated
            remaining_budget = ((len(jobs) - cursor + len(pending)) * g["max_response_length"]
                                - (generated - done_tokens))
            budget_eta = f"{remaining_budget / recent:.0f}s" if recent > 0 else "pending"
            print(f"GPU {os.environ['CUDA_VISIBLE_DEVICES']} engine steps={steps} "
                  f"rate={steps / elapsed:.2f}/s finished={cursor-len(pending)}/{len(jobs)} "
                  f"tokens={generated} tok/s={generated / elapsed:.2f} elapsed={elapsed:.2f} "
                  f"running={len(scheduler.running)} kv={scheduler.kv_cache_manager.usage:.1%} "
                  f"preemptions={preemptions} recent_tok/s={recent:.2f} "
                  f"ETA_at_length_cap={budget_eta}", flush=True)


def trajectory_path(root, job):
    c, i, j = job
    return root / f"lambda_{c}" / f"q{i:03d}_r{j:02d}.json"


def worker(config, inbox, records, events, sources=None):
    root = Path(config["run"]["output_dir"])
    evaluation = config["actor"]["evaluation"]
    print(f"replica GPU={os.environ['CUDA_VISIBLE_DEVICES']} pid={os.getpid()} loading, ETA pending", flush=True)
    for job, output in generate(config, inbox, records, sources):
        c, i, j = job
        if "truncated_length" in output:
            events.put((job, dict(score=0., correct=False,
                                  response_token_length=output["truncated_length"],
                                  response_truncated=True)))
            continue
        trajectory = dict(responses=[output["response"]], response_ids=[output["token_ids"]],
                          response_truncated=[output["finish_reason"] == "length"])
        graded, = build_question_results([records[i]], trajectory, rollouts_per_prompt=1,
                                         save_rollouts=False, data_source=records[i]["data_source"])
        score, = graded["rollouts"]
        if not evaluation.get("save_rollouts", True):
            events.put((job, {k: score[k] for k in (
                "score", "correct", "response_token_length", "response_truncated")}))
            continue
        seed = evaluation["generation"]["seed"] + i * evaluation["rollouts_per_prompt"] + j
        score.update(coefficient=c, record_index=i, rollout_index=j, seed=seed,
                     finish_reason=output["finish_reason"])
        path = trajectory_path(root, job)
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({**score, **output}, ensure_ascii=False, separators=(",", ":")),
                       encoding="utf-8")
        tmp.replace(path)
        events.put((job, score))


def summarize_phase(root, records, c, n, scores, *, aggregate=False):
    by_dataset = {}
    for i, record in enumerate(records):
        rollouts = [scores[c, i, j] for j in range(n)]
        dataset = record.get("data_source", "AMC23")
        by_dataset.setdefault(dataset, []).append(dict(record_index=i, question=record["question"],
            answer=record["answer"], rollouts=rollouts, correct_count=sum(r["correct"] for r in rollouts)))
    if aggregate:
        return {k: compute_metrics(v, rollouts_per_prompt=n) for k, v in by_dataset.items()}
    rows, = by_dataset.values()
    metrics = compute_metrics(rows, rollouts_per_prompt=n)
    write_json(root / f"lambda_{c}" / "results.json", dict(metrics=metrics, questions=rows))
    return metrics


def format_summary(results, n, *, aggregate=False):
    """Show all finished coefficients in evaluation order, including truncations."""
    lines = [f"| λ | 数据集 | Avg@{n} | Pass@{n} | 平均长度（token） | 截断率 |",
             "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for coefficient, result in results.items():
        for dataset, m in (result if aggregate else {"AMC23": result}).items():
            lines.append(f"| {coefficient} | {dataset} | {m[f'avg_at_{n}']:.2%} | "
                         f"{m[f'pass_at_{n}']:.2%} | {m['average_response_length']:,.0f} | "
                         f"{m['truncation_rate']:.2%} |")
    return "\n".join(lines)


def metric_payload(c, datasets, n):
    values = {"lambda": float(c)}
    for dataset, metrics in datasets.items():
        for name, key in ((f"Avg@{n}", f"avg_at_{n}"), (f"Pass@{n}", f"pass_at_{n}"),
                          ("average_response_length", "average_response_length"),
                          ("truncation_rate", "truncation_rate")):
            values[f"{dataset}/{name}"] = metrics[key]
    return values


@contextmanager
def experiment(config, root):
    run = config["run"]
    options = dict(run.get("swanlab", {}))
    if not options.pop("enabled", False):
        yield None
        return
    import swanlab
    from utils.swanlab_privacy import format_run_error, init_public_run

    tracking = init_public_run(swanlab, config=config, name=run["name"], group=run["group"],
                               job_type="evaluation", log_dir=str(root / "swanlog"), **options)
    try:
        yield tracking
    except BaseException as error:
        tracking.finish(state="crashed", error=format_run_error(error))
        raise
    else:
        tracking.finish()


def load_records(evaluation):
    names = evaluation["datasets"]
    if names not in (["AMC23"], ["AMC23", "LogicBench"]):
        raise ValueError("Expected AMC23, optionally followed by LogicBench")
    source = read_json(evaluation.get("dataset_path", "data/OPTS_test.json"))
    limit = evaluation.get("max_examples")
    records = []
    for name in names:
        dataset = source[name]
        if not limit and len(dataset) != {"AMC23": 40, "LogicBench": 250}[name]:
            raise ValueError(f"Incomplete {name} dataset")
        if not dataset or (limit is not None and limit < 1):
            raise ValueError(f"Empty {name} dataset")
        for row in dataset[:limit]:
            if not row["question"].strip() or row["answer"] is None or not str(row["answer"]).strip():
                raise ValueError(f"Missing question or answer in {name}")
            records.append(dict(question=row["question"], answer=row["answer"], data_source=name))
    return records


def remaining_seconds(pending, future, recent_rate, overall_rate):
    # The last few long replies can leave most GPUs idle. Only extrapolate
    # that rate within this phase. Later groups start with all replicas.
    return pending / recent_rate + future / overall_rate


def report(root, scores, total, history, started, first_result, pending):
    count = len(scores)
    now = time.monotonic()
    elapsed = now - started
    # Use a recent window once it contains fresh completions. A batch of
    # long replies may have no completions for several minutes.
    while len(history) > 1 and history[1][0] < now - 600 and history[1][1] < count:
        history.popleft()
    rate = (count - history[0][1]) / (now - history[0][0])
    history.append((now, count))
    overall_rate = (count - first_result[1]) / (now - first_result[0])
    eta = remaining_seconds(pending, total - count - pending, rate, overall_rate)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    progress = dict(phase="eval", step=count, total=total, remaining_seconds=round(eta),
                    updated_at=int(time.time()))
    print(f"{stamp} Eval: {count}/{total} elapsed={elapsed:.1f}s, {rate:.4f} responses/s, "
          f"ETA={eta:.0f}s", flush=True)
    print("GPU_PROGRESS", json.dumps(progress), flush=True)
    progress["completed_by_lambda"] = {
        str(c): sum(key[0] == c for key in scores) for c in sorted({k[0] for k in scores})
    }
    write_json(root / "progress.json", progress)


def run_fusion(config):
    evaluation = config["actor"]["evaluation"]
    fusion, parameters = fusion_options(config)
    if parameters and ("reference" in fusion or config["actor"].get("lora")):
        raise ValueError("Parameter sweeps use full model weights without reference or LoRA overrides")
    _, n, _ = evaluation_batch_limits(evaluation)
    aggregate = not evaluation.get("save_rollouts", True)
    if not aggregate and (evaluation["datasets"] != ["AMC23"] or config["run"].get("swanlab", {}).get("enabled")):
        raise ValueError("Use save_rollouts: false for multi-dataset or SwanLab sweeps")
    records = load_records(evaluation)
    if "model_root" in fusion:
        base = Path(os.environ.get("FUSION_MODEL_ROOT", fusion["model_root"])).expanduser()
        policy = config["run"]["policy"]
        policy["model_name_or_path"] = str((base / policy["model_name_or_path"]).resolve())
        fusion["model_b"] = str((base / fusion["model_b"]).resolve())
    coefficients = list(map(float, fusion["lambdas"]))
    if (not coefficients or len(set(coefficients)) != len(coefficients)
            or not all(map(math.isfinite, coefficients))):
        raise ValueError("Provide distinct finite coefficients")
    if "reference" in fusion and (fusion["reference"] not in (0, 1) or coefficients != [fusion["reference"]]):
        raise ValueError("A single-model reference must match the requested endpoint")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not all(d.isdigit() for d in devices) or len(set(devices)) != len(devices):
        raise ValueError("Select explicit, distinct GPU indices in CUDA_VISIBLE_DEVICES")
    if len(devices) != len(config["actor"].get("gpu_ids", devices)):
        raise ValueError("CUDA_VISIBLE_DEVICES count must match actor.gpu_ids")
    root = Path(config["run"]["output_dir"])
    root.mkdir(exist_ok=True, parents=True)
    verifier = hashlib.sha256(Path(answer_verifier.__file__).read_bytes()).hexdigest()
    payload = json.dumps([records, MATH_PROMPT, verifier], sort_keys=True)
    signature = dict(config=config, schedule="sequential", data_sha256=hashlib.sha256(payload.encode()).hexdigest())
    manifest = root / "manifest.json"
    if manifest.exists() and read_json(manifest) != signature:
        raise ValueError("Fusion configuration or dataset changed. Use a new output directory.")
    write_json(manifest, signature)
    completed = {}
    if aggregate and (root / "summary.json").exists():
        completed = read_json(root / "summary.json")["results"]
        if list(completed) != [str(c) for c in coefficients[:len(completed)]]:
            raise ValueError("Saved results are not a prefix of the configured sweep")
        if len(completed) == len(coefficients):
            return completed
    scores, jobs = {}, []
    for c in coefficients:
        if str(c) in completed:
            continue
        for i in range(len(records)):
            for j in range(n):
                key = (c, i, j)
                path = trajectory_path(root, key)
                if aggregate or not path.is_file():
                    jobs.append(key)
                    continue
                row = read_json(path)
                if (row["coefficient"], row["record_index"], row["rollout_index"]) != key:
                    raise ValueError(f"Wrong trajectory identity in {path}")
                if len(row.pop("token_ids")) != row["response_token_length"] or not isinstance(row.pop("response"), str):
                    raise ValueError(f"Incomplete trajectory in {path}")
                scores[key] = row
    groups = {c: [job for job in jobs if job[0] == c] for c in coefficients}
    for index, c in enumerate(coefficients):
        if groups[c] and any(key[0] in coefficients[index+1:] for key in scores):
            raise ValueError("Later lambda results exist before the current phase has completed")
    print(f"datasets={evaluation['datasets']} completed_phases={len(completed)} "
          f"pending={len(jobs)}, GPU IDs={devices}", flush=True)
    with experiment(config, root) as tracking:
        return execute_sweep(config, groups, scores, records, n, root, devices, completed, tracking, aggregate)


def execute_sweep(config, groups, scores, records, n, root, devices, completed, tracking, aggregate):
    fusion, parameters = fusion_options(config)
    sources = None
    if parameters:
        from utils.parameter_sources import shared_sources
        sources = shared_sources([config["run"]["policy"]["model_name_or_path"], fusion["model_b"]])
    ctx = mp.get_context("spawn")
    events, processes, inboxes = ctx.Queue(), [], []
    try:
        for device in devices[:max(map(len, groups.values()))]:
            os.environ["CUDA_VISIBLE_DEVICES"] = device
            inbox = ctx.Queue()
            inboxes.append(inbox)
            process = ctx.Process(target=worker, args=(config, inbox, records, events, sources))
            process.start()
            processes.append(process)
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
        results = run_phases(groups, scores, records, n, root, inboxes, events, processes,
                             config["actor"]["evaluation"]["generation"]["seed"], aggregate=aggregate,
                             completed=completed, tracking=tracking)
        for inbox in inboxes:
            inbox.put(None)
        for process in processes:
            process.join()
            if process.exitcode:
                raise RuntimeError(f"Worker {process.pid} exited with {process.exitcode}")
    finally:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join()
        for inbox in inboxes:
            inbox.close()
        events.close()
    return results


def run_phases(groups, scores, records, n, root, inboxes, events, processes, seed, *,
               aggregate=False, completed=None, tracking=None):
    """Persist the complete per-lambda score before releasing any later requests."""
    results = {}
    total = sum(map(len, groups.values())) + len(scores)
    started = last = time.monotonic()
    history = deque()
    initial = len(scores)
    first_result = (started, initial)
    for c, jobs in groups.items():
        if completed and str(c) in completed:
            results[str(c)] = completed[str(c)]
            if tracking:
                tracking.log(metric_payload(c, results[str(c)], n), step=len(results))
            continue
        remaining = set(jobs)
        print(f"lambda={c} pending={len(remaining)}", flush=True)
        rng = random.Random(seed)
        for rank, inbox in enumerate(inboxes):
            shard = jobs[rank::len(inboxes)]
            rng.shuffle(shard)
            inbox.put(shard)
        while remaining:
            try:
                key, score = events.get(timeout=5)
            except queue.Empty:
                if any(p.exitcode is not None for p in processes):
                    raise RuntimeError(f"Fusion worker stopped early at {len(scores)}/{total}")
            else:
                if key not in remaining:
                    raise RuntimeError(f"Unexpected or duplicate rollout {key} in phase {c}")
                remaining.remove(key)
                scores[key] = score
                if not history:
                    last = time.monotonic()
                    if total - initial > 1:
                        first_result = (last, len(scores))
                    history.append(first_result)
                    print(f"First trajectory saved, {len(scores)}/{total}, ETA pending", flush=True)
            if history and len(scores) > history[0][1] and (not remaining or time.monotonic() - last > 30):
                report(root, scores, total, history, started, first_result, len(remaining))
                last = time.monotonic()
        results[str(c)] = summarize_phase(root, records, c, n, scores, aggregate=aggregate)
        if tracking:
            tracking.log(metric_payload(c, results[str(c)], n), step=len(results))
        datasets = dict(datasets=list(results[str(c)])) if aggregate else dict(dataset="AMC23")
        write_json(root / "summary.json", dict(**datasets, results=results, complete=len(results) == len(groups)))
        print(f"lambda={c} complete {json.dumps(results[str(c)])}", flush=True)
        table = format_summary(results, n, aggregate=aggregate)
        (root / "summary.md").write_text(table + "\n", encoding="utf-8")
        print(table, flush=True)
    return results
