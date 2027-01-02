"""Read headers.sh output for one pinned transformer. No weight data required."""
import json
import math
import sys

GIB = 1 << 30
# Expected tensor count, stored precision and exact payload size.
MODELS = {'z': (521, 'F32', 24619634944), 'klein': (169, 'BF16', 7751089152)}


def read_headers(stream, family):
    count, dtype, expected = MODELS[family]
    sizes = {}
    while line := stream.readline():
        info = json.loads(line)
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError('truncated length')
        n = int.from_bytes(prefix, 'little')
        if info['adapter'] or not 0 < n <= 33554432:
            raise ValueError('expected base headers')
        data = stream.read(n)
        if len(data) != n:
            raise ValueError('truncated header')
        header = json.loads(data)
        header.pop('__metadata__', None)
        cursor = 0
        for name, item in sorted(header.items(), key=lambda pair: pair[1]['data_offsets']):
            start, end = item['data_offsets']
            shape = item['shape']
            if (name in sizes or item['dtype'] != dtype or start != cursor or
                    not shape or any(type(x) is not int or x <= 0 for x in shape) or
                    end-start != math.prod(shape) * (4 if dtype == 'F32' else 2)):
                raise ValueError('invalid or duplicate tensor ' + name)
            sizes[name] = end-start
            cursor = end
        if cursor + 8 + n != info['size']:
            raise ValueError('file length mismatch')
    if len(sizes) != count or sum(sizes.values()) != expected:
        raise ValueError('unexpected checkpoint inventory')
    return sizes


def split_z(sizes):
    blocks = [0] * 30
    prefix = suffix = 0
    for name, size in sizes.items():
        if name.startswith('layers.'):
            index = int(name.split('.')[1])
            if not 0 <= index < len(blocks):
                raise ValueError('invalid layer')
            blocks[index] += size
        elif name.startswith('all_final_layer.'):
            suffix += size
        else:
            prefix += size
    if not all(blocks) or not prefix or not suffix:
        raise ValueError('incomplete Z stages')
    candidates = [(prefix + sum(blocks[:i]), suffix + sum(blocks[i:]), i)
                  for i in range(1, len(blocks))]
    return min(candidates, key=lambda row: max(row[:2]))


def budget(a, b):
    return {device: dict(weights_bytes=size, remaining_after_reserve_bytes=15*GIB-size)
            for device, size in zip('AB', (a, b))}


if __name__ == '__main__':
    family = sys.argv[1]
    sizes = read_headers(sys.stdin.buffer, family)
    if family == 'z':
        a, b, cut = split_z(sizes)
        result = dict(first_layer_on_b=cut, fp32=budget(a, b))
    else:
        result = dict(stored=budget(0, sum(sizes.values())), fp32=budget(0, 2*sum(sizes.values())))
    print(json.dumps(result, indent=2))
