#!/usr/bin/env python3
"""Split the two verified original ONNX exports into equal binary halves; rejoin exactly."""
import argparse, hashlib, json, shutil
from pathlib import Path
NAMES=('cue-detr-fp32.onnx','htdemucs-tensor-fp32.onnx')
TABLES=('cue-preprocess-tables.bin','rhythm-mel-44100.bin')
def copy_count(src,dst,count):
    digest=hashlib.sha256()
    while count:
        b=src.read(min(1024*1024,count))
        if not b: raise ValueError('Truncated model fragment')
        dst.write(b); digest.update(b); count-=len(b)
    return digest.hexdigest()
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def check(path,meta):
    assert path.stat().st_size==meta['size'] and sha(path)==meta['sha256'],f'Checksum mismatch: {path.name}'
def split(src,dst):
    dst.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((src/'manifest.json').read_text()); chunks={}
    for name in NAMES:
        meta=manifest['files'][name]; check(src/name,meta); size=meta['size']; parts=[]
        with (src/name).open('rb') as f:
            for i,n in enumerate((size//2,size-size//2),1):
                assert n<100*1024*1024
                part=f'{name}.part{i}'
                with (dst/part).open('wb') as w: digest=copy_count(f,w,n)
                parts.append({'file':part,'size':n,'sha256':digest})
            assert not f.read(1)
        chunks[name]={**meta,'parts':parts}
    for name in TABLES:
        check(src/name,manifest['files'][name]); shutil.copyfile(src/name,dst/name)
    shutil.copyfile(src/'manifest.json',dst/'manifest.json')
    (dst/'chunks.json').write_text(json.dumps(chunks,indent=2,sort_keys=True)+'\n')
def join(src,dst):
    dst.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((src/'manifest.json').read_text()); chunks=json.loads((src/'chunks.json').read_text())
    assert set(chunks)==set(NAMES)
    for name in NAMES:
        meta=manifest['files'][name]; model=chunks[name]
        assert model['size']==meta['size'] and model['sha256']==meta['sha256']
        assert len(model['parts'])==2
        with (dst/name).open('wb') as w:
            for i,part in enumerate(model['parts'],1):
                assert part['file']==f'{name}.part{i}'
                path=src/part['file']; check(path,part)
                with path.open('rb') as f: assert copy_count(f,w,part['size'])==part['sha256']
        check(dst/name,meta); print(f'Verified exact joined model {name}: {meta["sha256"]}',flush=True)
    for name in TABLES:
        check(src/name,manifest['files'][name]); shutil.copyfile(src/name,dst/name)
    shutil.copyfile(src/'manifest.json',dst/'manifest.json')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['split','join']); p.add_argument('source',type=Path); p.add_argument('destination',type=Path); a=p.parse_args(); (split if a.command=='split' else join)(a.source,a.destination)
