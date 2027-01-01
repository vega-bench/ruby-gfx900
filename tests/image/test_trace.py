"""Exercise trace layout and schedule checks with synthetic data."""
import json
import math
from pathlib import Path
import struct
import tempfile

from capture import CASES, validate_schedule
from report import compare


def write(name, header, payload):
    text = json.dumps(header).encode()
    (root / name).write_bytes(struct.pack('<Q', len(text)) + text + payload)


assert len(set(CASES)) == 6
spec = dict(dtype='F32', shape=[2, 2], data_offsets=[0, 16])
with tempfile.TemporaryDirectory() as d:
    dirs = [Path(d)/n for n in ('ref','candidate')]
    for root in dirs:
        root.mkdir()
        (root/'complete.json').write_text(json.dumps(dict(family='z',revision='test',prompt='mug',
            seed=17,steps=1,forwards=1,sigmas=[1,0],timesteps=[1000])))
        for name in ('input_ids','attention_mask','conditioning','initial','first-block',
                     'prediction-00','latent-00','pixels'):
            write(name+'.safetensors', {'value':spec}, struct.pack('<4f',1,0,0,0))
    write('pixels.safetensors',{'value':spec},struct.pack('<4f',1,0,0,0.25))
    assert compare(*dirs)['pixels']['relative_l2']==0.25
    write('initial.safetensors', {'value':spec}, struct.pack('<4f',1,0,0,0.25))
    try:
        compare(*dirs)
    except ValueError as exc:
        assert 'different inputs' in str(exc)
    else:
        raise AssertionError('accepted mismatched inputs')
print('PASS synthetic trace comparison')

trace = dict(steps=9, forwards=9, timesteps=[1000, 954.54541015625, 900, 833.3333129882812,
             750, 642.8571166992188, 500, 300, 0], sigmas=[1, 0.9545454382896423,
             0.8999999761581421, 0.8333333134651184, .75, 0.6428571343421936, .5,
             0.30000001192092896, 0, 0])
validate_schedule(trace)
validate_schedule(dict(trace, forwards=8))
for change in (dict(forwards=7), dict(sigmas=trace['sigmas'][:-1]),
               dict(timesteps=[math.nan] + trace['timesteps'][1:])):
    try:
        validate_schedule(dict(trace, **change))
    except ValueError:
        pass
    else:
        raise AssertionError('accepted malformed schedule')
print('PASS scheduler trace validation')
