# CPU image components

The default standalone build provides a safetensors inspector, a reference text encoder and synthetic component tests. It does not render images, run an HTTP service or access GPU devices. It leaves the main build and chat server unchanged.

## Build and test

Use a Linux host with CMake 3.21+, a C++17 compiler, zlib development headers, and Python 3.8+. From the repository root, choose a new build directory.

```sh
sh tests/image/build.sh build/image
build/image/g9-image --help
python3 -B tests/image/capture.py --list
```

CTest exercises tensor reads, attention, block operations, memory planning, trace comparisons, conditioning, scheduler steps, adapter shape checks, PNG encoding and malformed inputs. Fixtures are synthetic and need no checkpoint or network. To build only the CLI, configure with `-DBUILD_TESTING=OFF` and build target `g9-image`.

## Local inputs

- `g9-image inspect FILE... [--adapter FILE]` reads local safetensors metadata and checks adapter shapes. A shard index must end in `.index.json`.
- `bash tests/image/headers.sh FILE... | g9-image headers` reads metadata from local files using GNU coreutils and jq. Header output can include filenames and tensor names.
- `g9-image encode z|klein model.safetensors.index.json <tokens.json >conditioning.safetensors` reads token IDs and an attention mask as flat JSON arrays named `input_ids` and `attention_mask`. Use the matching tokenizer and template. The encoder is a slow CPU reference.

Use only trusted, immutable local files. Keep prompts, filenames, headers, token IDs, weights and traces outside the repository. Optional CPU reference captures use a separate environment with PyTorch 2.8.0+cpu, Diffusers 0.37.0, Transformers 4.57.6, Accelerate 1.12.0 and safetensors 0.7.0. Checkpoint comparisons need separately verified model files. The synthetic tests do not establish model parity.

## Optional experimental components

The standalone CPU tests now also exercise synthetic VAE decoding, host simulation of joint blocks, device matching, memory budgets and guard revocation. They do not initialize HIP. The weight-free tests use dummy tensors and synthetic identifiers. They cannot establish checkpoint fidelity, real GPU behavior or speed.

Use an absolute output directory for each separate build. The following build example targets x86-64 Linux with AVX2/FMA, a C++17 compiler, zlib development headers, ROCm 6.3.4 and an existing PyTorch 2.8.0+cpu package. The torch path contains both include and lib. The optional comparison scripts also require NumPy, Pillow and safetensors. Set ROCM_PATH when the ROCm prefix differs from the default.

```sh
sh tests/image/build_z.sh "${COMPONENT_OUT:?}"
Z_ENCODER_PRECISION=pinned sh tests/image/build_render.sh "${CPU_OUT:?}" "${TORCH_DIR:?}"
# Optional panel accumulation for numerical comparisons. Omit Z_PRODUCT_PRECISION for the default.
Z_PRODUCT_PRECISION=panel Z_ENCODER_PRECISION=pinned sh tests/image/build_z_hip.sh "${HIP_OUT:?}" "${TORCH_DIR:?}"
```

The component script runs synthetic CPU checks. The other scripts build separate CPU and HIP trace executables. The HIP build selects gfx900 explicitly. It requires no GPU during compilation. No launcher or service is installed. The server has no image route in this series.

### Supervision contract

A trusted external supervisor must hold exclusive leases for both devices, verify inputs and cooling, handle cancellation and restore safe operation. The guard accepts a private pipe or socket and a bounded timeout. It is a liveness check, not authentication. Do not invoke the HIP runner directly.

The supervisor must supply both `G9_Z_DEVICE_0` and `G9_Z_DEVICE_1` as distinct full PCI addresses in hexadecimal `dddd:bb:ss.f` notation. Rank 0 receives layers 0–12 and rank 1 receives layers 13–29. These identifiers specify physical order even when the runtime enumerates devices in reverse. No ordinal fallback is available. Exactly two visible gfx900 devices must match the requested addresses. Missing, duplicate, malformed or mismatched values fail before device selection. The admission check requires 2 GiB of free headroom beyond planned allocations. The independent supervisor must enforce actual resource limits throughout the run.

A first-block comparison against independent CPU and reference fixtures is required before evaluating a complete trace. Compare all six reference cases, preserving every failed check. The optional CPU diagnostics for frozen steps help isolate drift and are not independent end-to-end runs. The renderer and model comparisons remain experimental.

### Optional CPU diagnostics

The default build does not look for Torch. For the optional probes use x86-64 Linux with AVX2/FMA, GCC or Clang, and an absolute path to an existing CPU Torch package. Both targets build without HIP. Only the noise implementation uses the AVX2/FMA options and ATen math header. The frozen-step replay links CPU Torch for LP64 SGEMM. Keep the library directory available at runtime.

```sh
cmake -S src/image -B build/image-probes -DG9_IMAGE_DIAGNOSTICS=ON \
  -DG9_IMAGE_TORCH_DIR="${TORCH_DIR:?}" -DBUILD_TESTING=ON
cmake --build build/image-probes --target z_noise z_frozen
ctest --test-dir build/image-probes -R '^image-diagnostic-cli$' --output-on-failure
```

This weight-free check covers finite FP32 output, repeatable seeds, different seeds, malformed seeds and rejection of missing or invalid frozen inputs. It provides no evidence of checkpoint parity.

The following versions were observed in a Python 3.12 CPU reference environment. They document the optional stack without establishing a complete dependency lock. The two diagnostic executables require the CPU Torch package only. The Python capture, parity and comparison scripts use additional packages.

| Component | Observed versions |
| --- | --- |
| CPU Torch | torch 2.8.0+cpu, torchvision 0.23.0+cpu |
| Reference pipelines | diffusers 0.37.0, transformers 4.57.6, accelerate 1.12.0 |
| Tokenizer and local files | tokenizers 0.22.2, sentencepiece 0.2.1, huggingface_hub 0.36.2, safetensors 0.7.0 |
| Array and pixel comparison | numpy 2.5.5, Pillow 13.0.0 |

The noise comparison targets Torch source revision `a1cb3cc05d46d198467bebbb6e8fba50a325d4e7`. Configuration checks the local version marker, math header and CPU library. Verify package origins and checksums independently. Avoid substituting another CPU wheel silently.

For optional parity checks, supply the parent of the six `z-case-N` reference directories. The frozen input comparison additionally needs a verified transformer directory, the matching case-zero CPU and hybrid traces and an unused output directory. The two binary activation traces together occupy about 960 MiB. These are CPU diagnostics using saved inputs.

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 -B tests/image/test_z_noise.py build/image-probes/z_noise "${REF_ROOT:?}"
python3 -B tests/image/frozen_z_step.py build/image-probes/z_frozen \
  "${TRANSFORMER_DIR:?}" "$REF_ROOT/z-case-0" "${CPU_TRACE:?}" "${HYBRID_TRACE:?}" "${NEW_OUTPUT:?}"
python3 -B tests/image/frozen_z_diffusers.py "$TRANSFORMER_DIR" "$NEW_OUTPUT"
```

Check `report.json` and `diffusers.json` for numerical differences. A replay completing successfully does not establish a passing render.
