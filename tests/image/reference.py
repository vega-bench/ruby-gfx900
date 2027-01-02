"""Synthetic tensors only. No model downloads or dependencies."""
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

build = Path(sys.argv[1]).resolve()


def write(name, header, payload):
    text = json.dumps(header).encode() if isinstance(header, dict) else header
    (root / name).write_bytes(struct.pack('<Q', len(text)) + text + payload)


def check(*args):
    r = subprocess.run([build / 'g9-image', 'inspect', *args], cwd=root,
                       capture_output=True)
    assert r.returncode == 1, (args, r)


with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    spec = dict(dtype='F32', shape=[2, 2], data_offsets=[0, 16])
    write('base', {'test.weight': spec}, struct.pack('<4f', 1, 2, 3, 4))
    cli = build / 'g9-image'
    assert b'encode' in subprocess.check_output([cli, '--help'])
    for flags in (['encode', 'unknown', 'index'], ['headers', 'extra'], ['headers']):
        result = subprocess.run([cli, *flags], input=b'', capture_output=True)
        assert result.returncode == 1
    header_only = (root / 'base').read_bytes()[:-16]
    record = dict(file='base', size=len(header_only)+16, adapter=False)
    packet = json.dumps(record).encode() + b'\n' + header_only
    summary = subprocess.check_output([cli, 'headers'], input=packet)
    assert json.loads(summary) == dict(file='base', tensors=1, bytes={'F32':16})
    for broken in (packet[:-1], packet * 2, b'{}\n'):
        result = subprocess.run([cli, 'headers'], input=broken, capture_output=True)
        assert result.returncode == 1
    a = dict(dtype='BF16', shape=[1, 2], data_offsets=[0, 4])
    b = dict(dtype='F16', shape=[2, 1], data_offsets=[4, 8])
    table = {'model.embed_tokens.weight': spec}
    payload = bytearray(struct.pack('<4f',1,2,3,4))
    for layer in range(35):
        for op in ('input_layernorm','post_attention_layernorm','self_attn.q_norm','self_attn.k_norm',
                   'self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
                   'mlp.up_proj','mlp.down_proj','mlp.gate_proj'):
            norm = 'norm' in op
            lo = len(payload)
            payload.extend(struct.pack('<2f',1,1) if norm else bytes(16))
            table[f'model.layers.{layer}.{op}.weight'] = dict(dtype='F32',shape=[2] if norm else [2,2],
                                                               data_offsets=[lo,len(payload)])
    write('mini',table,payload)
    for prefix in ('transformer.', 'diffusion_model.'):
        write('adapter', {prefix+'test.lora_A.weight': a, prefix+'test.lora_B.weight': b},
              struct.pack('<HH ee', 0x3f80, 0x4000, 1, -1))
        lines = subprocess.check_output([build / 'reference', root]).splitlines()
        assert len(lines) == 12
        for i, line in enumerate(lines):
            row = json.loads(line)
            if i < 8:
                s = 3*(8-i)/(24-2*i)
                t = 1-s
            else:
                mu = 1.89833333 + 1024*8.73809524e-5
                mu += (mu-0.45666666-1024*0.00016927)*6/190
                t = s = 1/(1+math.exp(-mu)*(i-8)/(12-i))
            assert abs(row['sigma']-s)<1e-6 and abs(row['time']-t)<1e-6
    write('adapter', {'lora_unet_test.lora_down.weight':a,'lora_unet_test.lora_up.weight':b,
                      'lora_unet_test.alpha':dict(dtype='F32',shape=[],data_offsets=[8,12])},
          struct.pack('<HHeef',0x3f80,0x4000,1,-1,1))
    subprocess.check_output([build/'reference',root])
    write('counter',{'bn.num_batches_tracked':dict(dtype='I64',shape=[],data_offsets=[0,8])},bytes(8))
    subprocess.check_output([build/'g9-image','inspect',root/'counter'])
    target = 'transformer_blocks.0.attn.to_out'
    write('dual',{target+'.0.weight':spec},bytes(16))
    write('paired',{target+'.lora_A.weight':a,target+'.lora_B.weight':b},bytes(8))
    subprocess.check_output([build/'g9-image','inspect',root/'dual','--adapter',root/'paired'])
    data = (root/'rgb.png').read_bytes()
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    data = data[8:]
    for tag in (b'IHDR', b'IDAT', b'IEND'):
        n = int.from_bytes(data[:4], 'big')
        assert data[4:8] == tag
        assert zlib.crc32(data[4:8+n]) == int.from_bytes(data[8+n:12+n], 'big')
        if tag == b'IDAT':
            assert zlib.decompress(data[8:8+n]) == bytes([0,0,128,255,255,0,128])
        data = data[12+n:]
    assert not data
    index = root / "model.index.json"
    (root/"a.safetensors").write_bytes((root/"base").read_bytes())
    index.write_text(json.dumps({"weight_map":{"test.weight":"a.safetensors"}}))
    subprocess.check_output([build/'g9-image','inspect',index])
    for missing in ("../a.safetensors","absent.safetensors"):
        index.write_text(json.dumps({"weight_map":{"test.weight":missing}}))
        check(index)
    check('base','base')
    check('base','--adapter','base')
    for bad in (dict(shape=[2**63,2]),dict(dtype='I32'),dict(data_offsets=[0,20]),
                dict(data_offsets=[1,16]),dict(shape=[-1,4])):
        write('bad', {'x':dict(spec,**bad)}, bytes(16))
        check('bad')
    for bad in (b'{"x":1,"x":2}', {'x':spec,'y':spec}, {'x':spec}):
        write('bad',bad,bytes(17))
        check('bad')
    write('bad', {'test.lora_A.weight':a},bytes(4))
    check('base','--adapter','bad')
    print('PASS weights, projections, schedules, PNG, rejection paths')
