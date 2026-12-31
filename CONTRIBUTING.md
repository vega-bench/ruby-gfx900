# Contributing

## Quality

Every kernel or numerics change must pass the KLD gate: decode-path KLD against a frozen llama.cpp reference on the
same GGUF. Report mean KLD before and after in the pull request.

- Build: `scripts/build.sh` (Docker, no ROCm on the host) or the native CMake line in the README.
- Reference, once per GGUF, with upstream llama.cpp:
  `llama-perplexity -m MODEL.gguf -f TEXT.txt -c 512 --chunks 4 -ub 1 --kl-divergence-base MODEL.kldbase`.
  Keep it and the text file: every later run compares against the same reference.
- Gate: `build/bin/g9-kld MODEL.gguf MODEL.kldbase` passes at mean KLD <= 0.01 and same top token >= 95 %. Qwen4-35B-A3B has
  its own bound, relative to llama.cpp's noise ([its page](models/qwen4-35b-a3b/README.md)).

Speed changes also need token identity: `g9-gen --check-n` (0 columns differ), MTP greedy output identical to
plain greedy, and a fresh process fed a prompt longer than one prefill chunk (over 1024 tokens) giving the same
greedy text with `--mtp 1` and `--mtp 0`. The first chunk of a cold process runs a different GEMM path from the
chunks after it, and a short prompt never reaches the second.

## Benchmarks

- Run only on an idle GPU (no other jobs, `gpu_busy_percent` under 10).
- Cool down 120 s, one warm-up run, then two measured runs. Report both.
- Compare against a same-day llama.cpp baseline on the same file and the same power cap.
- Report decode (tok/s), pp512 and pp8192, plus the power cap and clocks if prefill is power-bound.

## Commits

One change a commit, with the measured effect in the message.

## Contributors

Thank you to everyone whose work is in Ruby.

**Code and docs:** [@aberthondeleo](https://github.com/aberthondeleo),
Abe Indoria ([@AIndoria](https://github.com/AIndoria)),
Bryan Smith ([@brabsmit](https://github.com/brabsmit)),
[@glock2how](https://github.com/glock2how),
[@randomdreft](https://github.com/randomdreft),
[@tolylee](https://github.com/tolylee) and
[@urani-dev](https://github.com/urani-dev).

**Bug reports, fixes and testing:** [@aCarr0t](https://github.com/aCarr0t),
[@andyelka-creator](https://github.com/andyelka-creator),
[@iskyun](https://github.com/iskyun),
[@kamuiun-source](https://github.com/kamuiun-source),
[@Nequrim](https://github.com/Nequrim),
[@TFas](https://github.com/TFas) and
[@wlatic](https://github.com/wlatic).

The [changelog](CHANGELOG.md) credits each change.

## Licence

Contributions are accepted under the repository's [MIT licence](LICENSE).
