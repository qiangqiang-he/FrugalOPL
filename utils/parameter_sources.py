"""Read each BF16 checkpoint once for all local replicas, before starting vLLM."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def shards(path):
    path = Path(path)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_bytes())["weight_map"]
        return [(path / f, {k for k, v in mapping.items() if v == f})
                for f in sorted(set(mapping.values()))]
    return [(path / "model.safetensors", None)]


def checkpoint(parts):
    import torch
    from safetensors.torch import load

    weights = {}
    for path, expected in parts:
        print(f"Reading {path.parent.name}/{path.name} into shared CPU memory", flush=True)
        tensors = load(path.read_bytes())
        if expected is not None and tensors.keys() != expected:
            raise ValueError(f"Shard keys differ from the index for {path}")
        # One shared storage per shard avoids one file descriptor per tensor.
        slab = torch.empty(sum(t.numel() for t in tensors.values()), dtype=torch.bfloat16,
                           device="cpu").share_memory_()
        offset = 0
        for key, tensor in tensors.items():
            if key in weights or tensor.dtype != torch.bfloat16:
                raise ValueError(f"Duplicate or non-BF16 weight {key} in {path}")
            view = slab.narrow(0, offset, tensor.numel()).view_as(tensor)
            view.copy_(tensor)
            weights[key] = view
            offset += tensor.numel()
        del tensors
    if not weights:
        raise ValueError("Empty parameter checkpoint")
    return weights


def shared_sources(paths):
    groups = list(map(shards, paths))
    needed = sum(path.stat().st_size for group in groups for path, _ in group)
    if shutil.disk_usage("/dev/shm").free < needed:
        raise RuntimeError(f"Parameter sweep needs {needed / 2**30:.2f} GiB free in /dev/shm. "
                           "Set a larger shared-memory allocation for this node.")
    with ThreadPoolExecutor(max_workers=2) as reader:
        return tuple(reader.map(checkpoint, groups))
