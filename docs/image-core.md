# CPU image components

This standalone draft provides a safetensors inspector, a reference text encoder and synthetic component tests. It does not render images, run an HTTP service or access GPU devices. It leaves the main build and chat server unchanged.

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
