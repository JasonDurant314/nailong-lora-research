"""Download the pinned SD 1.5 snapshot over the instance's academic proxy."""

import concurrent.futures
import fcntl
import fnmatch
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = 'stable-diffusion-v1-5/stable-diffusion-v1-5'
REVISION = '451f4fe16113bff5a5d2269ed5ad43b0592e9a14'
HOST = 'https://hf-mirror.com'
MATCH = (
    'model_index.json', '*/*.json', 'tokenizer/merges.txt',
    '*/model.fp16.safetensors', '*/diffusion_pytorch_model.fp16.safetensors',
    'text_encoder/model.safetensors',
)
CURL = ['curl', '-fsSL', '--retry', '3', '--connect-timeout', '15', '--max-time', '600']


def transfer(url, folder, start, end):
    path = folder.with_name(f'{folder.name}.{start}.part')
    tail = path.with_suffix('.tail')
    expected = end - start + 1
    for attempt in range(12):
        size = path.stat().st_size if path.exists() else 0
        if size == expected:
            return path
        request = ['curl', '-fsSL', '--connect-timeout', '15', '--max-time', '180',
                   '--range', f'{start+size}-{end}', '-o', str(tail), '-w', '%{http_code}', url]
        response = subprocess.run(request, capture_output=True, text=True)
        if response.stdout.strip() == '206' and tail.exists() and 0 < tail.stat().st_size <= expected-size:
            with path.open('ab') as out, tail.open('rb') as incoming:
                shutil.copyfileobj(incoming, out, 4 * 1024**2)
        tail.unlink(missing_ok=True)
        if path.exists() and path.stat().st_size == expected:
            print(f'Downloaded {path.name} ({expected:,} bytes)', flush=True)
            return path
        print(f'Retrying {path.name} ({attempt+1}/12)', flush=True)
    raise IOError(f'Incomplete download of {path.name}')


def check(path, item):
    if not path.is_file() or path.stat().st_size != item['size']:
        return False
    with path.open('rb') as file:
        if 'lfs' in item:
            return hashlib.file_digest(file, 'sha256').hexdigest() == item['lfs']['oid']
        data = file.read()
        return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() == item['oid']


def fetch_file(item, pool):
    filename = item['path']
    dest = ROOT / 'sd15' / filename
    if check(dest, item):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f'{HOST}/{REPO}/resolve/{REVISION}/{filename}'
    pending = dest.with_name(dest.name + '.pending')
    block = 32 * 1024**2
    parts = []
    if item['size'] > block:
        jobs = [pool.submit(transfer, url, dest, start, min(start+block, item['size'])-1)
                for start in range(0, item['size'], block)]
        parts = [job.result() for job in jobs]
        with pending.open('wb') as out:
            for part in parts:
                with part.open('rb') as incoming:
                    shutil.copyfileobj(incoming, out, 4 * 1024**2)
    else:
        subprocess.run([*CURL, '-o', str(pending), url], check=True)
    if not check(pending, item):
        raise IOError(f'Integrity check failed for {filename}')
    pending.replace(dest)
    for part in parts:
        part.unlink()
    print(f'Verified {filename}', flush=True)


def main():
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    revision_file = logs / 'base_revision.txt'
    with (ROOT / 'download.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if revision_file.exists() and revision_file.read_text().strip() == REVISION:
            return
        tree = json.loads(subprocess.check_output(
            [*CURL, f'{HOST}/api/models/{REPO}/tree/{REVISION}?recursive=true']
        ))
        items = [entry for entry in tree if entry['type'] == 'file'
                 and any(fnmatch.fnmatch(entry['path'], glob) for glob in MATCH)]
        items.sort(key=lambda item: item['size'], reverse=True)
        assert len(items) >= 14 and any(item['path'] == 'model_index.json' for item in items)
        (logs / 'base_inventory.json').write_text(json.dumps(items, indent=2))
        with concurrent.futures.ThreadPoolExecutor(24) as pool:
            with concurrent.futures.ThreadPoolExecutor(6) as files:
                jobs = [files.submit(fetch_file, item, pool) for item in items]
                for job in jobs:
                    job.result()
        revision_file.write_text(REVISION + '\n')


if __name__ == '__main__':
    main()
