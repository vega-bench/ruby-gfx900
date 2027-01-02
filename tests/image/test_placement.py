import json
import struct
from io import BytesIO

from placement import budget, read_headers, split_z

sizes = {'layers.%d.weight' % i: 100 for i in range(30)}
sizes.update({'noise_refiner.0.weight': 410, 'all_final_layer.weight': 10})
assert split_z(sizes) == (1710, 1710, 13)
assert budget(15 << 30, (15 << 30) + 1)['B']['remaining_after_reserve_bytes'] == -1
del sizes['layers.9.weight']
try:
    split_z(sizes)
except ValueError:
    pass
else:
    raise AssertionError('accepted missing block')

header = json.dumps({'weight': dict(dtype='F32', shape=[1], data_offsets=[0, 4])}).encode()
packet = (json.dumps(dict(adapter=False, size=len(header)+12)).encode() + b'\n' +
          struct.pack('<Q', len(header)) + header)
for data, expected in [(packet, 'inventory'), (packet*2, 'duplicate'), (packet[:-1], 'truncated')]:
    try:
        read_headers(BytesIO(data), 'z')
    except ValueError as exc:
        assert expected in str(exc)
    else:
        raise AssertionError('accepted invalid inventory')
print('PASS placement and incomplete archive rejection')
