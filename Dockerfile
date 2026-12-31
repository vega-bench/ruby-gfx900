# syntax=docker/dockerfile:1
#
# ruby-gfx900: HIP LLM inference for AMD Vega 10 (gfx900: Instinct MI25, Radeon Pro WX 9100,
# Radeon Vega Frontier Edition, RX Vega 56 / 64).
#
# The base image is ROCm 6.3.4 (Ubuntu 24.04), which still supports gfx900 out of the box.
# The host only needs the Linux amdgpu kernel driver; no host ROCm install is required.
#
# Prebuilt (portable x86-64 AVX CPU side):
#   docker pull ghcr.io/vega-bench/ruby-gfx900:latest
#
# Local build (tuned to the host CPU by default):
#   docker build -t ruby-gfx900 .
#
# Run (single or dual card):
#   docker run --rm -it --ipc=host --ulimit memlock=-1 \
#     --device=/dev/kfd --device=/dev/dri --group-add video \
#     --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
#     -p 127.0.0.1:8080:8080 -v ~/models:/models \
#     -e G9_RSPLIT=0,1 -e G9_KV_HOST=1 -e CTX=196608 \
#     -e MODEL=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
#     ghcr.io/vega-bench/ruby-gfx900:latest
#
# Settings are env vars read by docker/entrypoint.sh:
#   MODEL, CTX, MTP, KV, MMPROJ, SLOTS, PORT, API_KEY, ALIAS, ARGS.
# Model management: docker run ... ghcr.io/vega-bench/ruby-gfx900:latest pull qwen4 | list | serve

FROM rocm/dev-ubuntu-24.04:6.3.4 AS toolchain

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake ninja-build ccache rocblas-dev hipblas-dev \
    && rm -rf /var/lib/apt/lists/*
ENV CMAKE_PREFIX_PATH=/opt/rocm

# scripts/build.sh image (ruby-dev): toolchain with ccache for incremental builds from a checkout
FROM toolchain AS dev

# Build stage: RUBY_PORTABLE=ON targets any x86-64 CPU with AVX (used for published GHCR images);
# OFF (default) tunes CPU-side code (tokenizer, sampler, CPU vision) for the machine building the image.
FROM toolchain AS builder
ARG RUBY_PORTABLE=OFF
ARG BUILD_JOBS=
ARG GPU_TARGETS=gfx900

WORKDIR /opt/ruby
COPY CMakeLists.txt ./
COPY third_party third_party
COPY src src
COPY tools tools
COPY tests tests

RUN --mount=type=cache,id=ruby-gfx900-ccache,target=/ccache \
    CCACHE_DIR=/ccache CCACHE_NOHASHDIR=1 CCACHE_COMPILERCHECK=content CCACHE_MAXSIZE=6G \
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
      -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache \
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
      -DCMAKE_PREFIX_PATH=/opt/rocm \
      -DRUBY_PORTABLE=${RUBY_PORTABLE} \
      -DGGML_HIP=ON \
      -DAMDGPU_TARGETS=${GPU_TARGETS} \
      -DGPU_TARGETS=${GPU_TARGETS} \
    && CCACHE_DIR=/ccache CCACHE_NOHASHDIR=1 CCACHE_COMPILERCHECK=content \
      ninja -C build ${BUILD_JOBS:+-j$BUILD_JOBS} \
        g9-server g9-gen g9-info g9-kld g9-api-test \
    && ./build/bin/g9-api-test \
    && if [ -f tests/test_glimmer_chat.cpp ]; then \
         CCACHE_DIR=/ccache CCACHE_NOHASHDIR=1 CCACHE_COMPILERCHECK=content \
         ninja -C build ${BUILD_JOBS:+-j$BUILD_JOBS} test_glimmer_chat test_glimmer_api \
         && ./build/bin/test_glimmer_chat \
         && ./build/bin/test_glimmer_api; \
       fi \
    && CCACHE_DIR=/ccache ccache -s \
    && install -d /out/bin \
    && install -m 0755 build/bin/g9-server build/bin/g9-gen build/bin/g9-info build/bin/g9-kld /out/bin/

# Standalone binary/tune export stage (used by CI to package release tarballs without re-pulling the runtime image)
FROM scratch AS dist
COPY --from=builder /out/bin /bin
COPY tune /tune

# Final runtime image: ROCm 6.3.4 base + rocBLAS/hipBLAS runtime + ffmpeg (video input)
FROM rocm/dev-ubuntu-24.04:6.3.4 AS runtime

LABEL org.opencontainers.image.source="https://github.com/vega-bench/ruby-gfx900" \
      org.opencontainers.image.description="ruby-gfx900: Fast HIP LLM inference for AMD Vega 10 (gfx900: MI25, WX 9100, Vega FE, Vega 56/64)" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      rocblas hipblas ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /out/bin/* /usr/local/bin/

# per-model kernel tables, looked up at <exe dir>/../tune
COPY tune /usr/local/tune
COPY docker/entrypoint.sh /usr/local/bin/ruby-entrypoint

# Ruby-Harness, the terminal chat: docker exec -it <container> ruby-harness (or chat)
COPY harness /tmp/ruby_harness
RUN python3 /tmp/ruby_harness/build_pyz.py /usr/local/share/ruby/ruby-harness.pyz && rm -rf /tmp/ruby_harness \
    && chmod +x /usr/local/bin/ruby-entrypoint \
    && ln -s ruby-entrypoint /usr/local/bin/ruby-harness \
    && ln -s ruby-entrypoint /usr/local/bin/chat

# model management & web console (docs/models.md, docs/utilities.md): ruby pull / list / add / remove / serve / configure / ...
COPY scripts/ruby.py scripts/ruby_router.py scripts/ruby_ops.py scripts/ruby_models_api.py models/manifest.json /usr/local/lib/ruby/
COPY scripts/ruby_kit /usr/local/lib/ruby/ruby_kit
RUN chmod +x /usr/local/lib/ruby/ruby.py && ln -s /usr/local/lib/ruby/ruby.py /usr/local/bin/ruby

# reported by GET /v1/diag (bug reports):
#   docker build --build-arg RUBY_VERSION=0.12.0 --build-arg RUBY_COMMIT=$(git rev-parse --short HEAD) .
ARG RUBY_VERSION=dev
ARG RUBY_COMMIT=
ENV RUBY_VERSION=${RUBY_VERSION} RUBY_COMMIT=${RUBY_COMMIT}
ENV HOME=/tmp
EXPOSE 8080
VOLUME /models
ENTRYPOINT ["ruby-entrypoint"]
