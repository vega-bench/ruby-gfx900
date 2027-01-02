"""Compare two local reference traces."""
import argparse
from capture import validate_schedule
import json
import math
from pathlib import Path
import struct


def check(ok, why):
    if not ok:
        raise ValueError(why)


def tensor(path):
    with path.open('rb') as f:
        size = int.from_bytes(f.read(8), 'little')
        check(1 <= size <= 65536, path.name)
        item = json.loads(f.read(size))['value']
        fmt = {'F32': '<f', 'I64': '<q', 'I32': '<i', 'BOOL': '<?'}[item['dtype']]
        data = f.read()
        check(item['data_offsets'] == [0, len(data)] and
              len(data) == math.prod(item['shape'])*struct.calcsize(fmt), path.name)
    return item['shape'], (v for v, in struct.iter_unpack(fmt, data))


def compare(reference, candidate):
    a, b = [json.loads((p/'complete.json').read_text()) for p in (reference, candidate)]
    validate_schedule(a)
    validate_schedule(b)
    for field in ('family', 'revision', 'prompt', 'seed', 'steps', 'forwards'):
        check(a[field] == b[field], 'trace mismatch '+field)
    for field in ('sigmas', 'timesteps'):
        check(len(a[field]) == len(b[field]) and all(abs(x-y) <= 1e-4 for x,y in
              zip(a[field], b[field])), 'schedule mismatch '+field)
    names = ['input_ids','attention_mask','conditioning','initial','first-block']
    for step in range(a['forwards']):
        names.extend(['prediction-%02d'%step, 'latent-%02d'%step])
    names.append('pixels')
    report = {}
    for name in names:
        (s, x), (t, y) = [tensor(p/(name+'.safetensors')) for p in (reference, candidate)]
        check(s == t, 'shape mismatch '+name)
        peak = diff = norm = 0
        for u, v in zip(x,y):
            check(math.isfinite(u) and math.isfinite(v), 'nonfinite '+name)
            peak = max(peak, abs(u-v))
            diff += (u-v)**2
            norm += u*u
        if name in ('input_ids','attention_mask','initial'):
            check(peak == 0, 'different inputs '+name)
        report[name] = dict(max_abs=peak, relative_l2=math.sqrt(diff/norm) if norm else None)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--compare', type=Path, nargs=2, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(*args.compare), indent=2, allow_nan=False))
