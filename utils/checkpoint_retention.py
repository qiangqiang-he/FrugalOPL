"""Bound full-state storage while preserving every evaluation adapter."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import uuid


def files(path):
    path=Path(path)
    if path.is_symlink(): raise ValueError('Checkpoint roots must not be symlinks.')
    result={}
    for p in path.rglob('*'):
        if p.is_symlink(): raise ValueError(f'Symlink inside checkpoint: {p}')
        if p.is_file(): result[p.relative_to(path).as_posix()]=p
    return result


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''): h.update(b)
    return h.hexdigest()


def clone_or_copy(source,destination):
    """Independent files with copy-on-write where supported, ordinary copy otherwise."""
    source=Path(source); destination=Path(destination)
    try:
        import fcntl
        with source.open('rb') as a,destination.open('wb') as b:
            fcntl.ioctl(b.fileno(),0x40049409,a.fileno())
        shutil.copystat(source,destination)
    except (ImportError,OSError):
        shutil.copy2(source,destination)
    return str(destination)


def same_tree(a,b):
    af,bf=files(a),files(b)
    return set(af)==set(bf) and all(af[k].stat().st_size==bf[k].stat().st_size and digest(af[k])==digest(bf[k]) for k in af)


def validate_complete(checkpoint,step):
    import torch
    checkpoint=Path(checkpoint)
    files(checkpoint)
    for name in ('adapter_lora/adapter_model.safetensors','adapter_lora/adapter_config.json','state/trainer_state.pt'):
        p=checkpoint/name
        if not p.is_file() or not p.stat().st_size: raise ValueError(f'Incomplete checkpoint: {p}')
    state=torch.load(checkpoint/'state/trainer_state.pt',map_location='cpu',weights_only=False)
    if state.get('global_step')!=step or 'optimizer' not in state or 'rng' not in state:
        raise ValueError('Full recovery state is not valid for its checkpoint step.')


def preserve_adapter(run,checkpoint,step):
    source=checkpoint/'adapter_lora'
    for name in ('adapter_model.safetensors','adapter_config.json'):
        if not (source/name).is_file() or not (source/name).stat().st_size:
            raise ValueError('Cannot prune a checkpoint with a missing adapter.')
    for folder in ('eval_adapters','checkpoint_adapters'):
        target=run/folder/f'step_{step}'
        if (run/folder).is_symlink(): raise ValueError('Adapter archive directory must not be a symlink.')
        if target.exists():
            if same_tree(source,target): return target
            if folder=='checkpoint_adapters': raise ValueError('Existing archived adapter differs from checkpoint.')
        elif folder=='checkpoint_adapters':
            target.parent.mkdir(parents=True,exist_ok=True)
            staging=target.parent/f'.step_{step}.retain-{uuid.uuid4().hex}'
            try:
                shutil.copytree(source,staging,copy_function=clone_or_copy)
                if not same_tree(source,staging): raise ValueError('Adapter retention checksum mismatch.')
                os.replace(staging,target)
            finally:
                if staging.exists(): shutil.rmtree(staging)
            return target


def prune_periodic(run,*,keep,confirmed_step):
    """Prune confirmed periodic states only; never touch the live publication pool."""
    if type(keep) is not int or keep<1: raise ValueError('periodic_max_keep must be a positive integer.')
    if Path(run).is_symlink(): raise ValueError('Run directory must not be a symlink.')
    run=Path(run).resolve(strict=True); base=run/'checkpoints'
    candidates=[]
    if base.is_symlink(): raise ValueError('Checkpoint directory must not be a symlink.')
    if not base.exists(): return {'kept':[],'removed':[]}
    for p in base.iterdir():
        match=re.fullmatch(r'step_(\d+)',p.name)
        if match and p.is_dir():
            if p.is_symlink() or p.resolve().parent!=base.resolve(): raise ValueError('Checkpoint path escapes its run.')
            step=int(match.group(1))
            if step<=confirmed_step: candidates.append((step,p))
    candidates.sort()
    if not candidates: return {'kept':[],'removed':[]}
    retained=candidates[-keep:]
    if len(candidates)<=keep: return {'kept':[s for s,_ in retained],'removed':[]}
    for step,path in retained: validate_complete(path,step)
    removed=[]
    for step,path in candidates[:-keep]:
        files(path)
        adapter=preserve_adapter(run,path,step)
        # Recheck the deletion target after all retained models have been verified.
        if path.is_symlink() or path.resolve().parent!=base.resolve(): raise ValueError('Unsafe prune target.')
        shutil.rmtree(path)
        removed.append({'step':step,'retained_adapter':str(adapter)})
    return {'kept':[s for s,_ in retained],'removed':removed}


def deduplicate_copy(source,destination):
    """Reclaim duplicate immutable copies without deleting any logical payload."""
    source=Path(source); destination=Path(destination)
    if not same_tree(source,destination): raise ValueError('Duplicate checkpoint copies differ.')
    count=0
    for name,src in files(source).items():
        dst=destination/name
        if os.path.samefile(src,dst): continue
        temp=dst.with_name('.'+dst.name+'.cow-'+uuid.uuid4().hex)
        try:
            clone_or_copy(src,temp)
            if digest(temp)!=digest(dst): raise ValueError('Copy-on-write verification failed.')
            os.replace(temp,dst); count+=1
        finally:
            temp.unlink(missing_ok=True)
    return count
