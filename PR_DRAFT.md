Title: CUDA: tune MMVQ batch thresholds for Pascal DP4A

## Overview

`ggml_cuda_should_use_mmvq` has no per-type tuning for Pascal DP4A GPUs (cc 6.1 / 6.2, GTX 10xx, P40, P4), so they use MMVQ up to `ne11 <= 8`. This PR adds a table for them, because on a GTX 1070 Ti MMQ is faster than MMVQ for Q4_K above 5 columns, Q5_K above 6 and Q4_0 above 7.

The selected range `[DP4A, VOLTA)` matches the Pascal DP4A parameter table from #25479. Other types keep the default. Q6_K and Q8_0 were swept too and showed no gain from a lower threshold.

https://github.com/ggml-org/llama.cpp/blob/22089e2be17c78565b3a63f3d3a2285ff008f83e/ggml/src/ggml-cuda/mmvq.cu#L352-L417

## Additional information

I used a temporary env var override to sweep the threshold per type with `llama-batched-bench` (best of 2 runs, per-step decode time). End-to-end numbers below are `llama-batched-bench` S_TG, mean of 3 paired runs of the parent commit and this PR, built with the same toolchain and run in alternating order. Consumer Pascal cannot lock clocks, so some runs show noise.

Hardware and backend: GTX 1070 Ti 8 GB, CUDA backend, CUDA 12.9 (sm_61 only), Windows 10, driver 582.28. Only this GPU was tested; cc 6.2 (Jetson TX2) is in the selected range but was not tested.

Models tested: Llama 3.2 3B Instruct Q4_K_M, Q5_K_M, Q4_0, Q8_0 and Llama 3.2 1B Instruct Q4_K_M (bartowski GGUFs).

| model | npl 1-5 | npl 6 | npl 7 | npl 8 | npl 9, 16 |
|---|---:|---:|---:|---:|---:|
| 3B Q4_K_M | +0.0 to +0.9% | +9.9% | +20.5% | +27.4% | +0.0% |
| 3B Q5_K_M | -0.1 to +0.1% | -0.0% | +1.5% | +13.6% | -0.1 to +0.0% |
| 3B Q4_0 | -0.2 to +0.1% | -0.0% | -0.0% | +6.1% | +0.0% |
| 3B Q8_0 (code path unchanged) | -6.1 to +0.0% | -0.6% | -2.7% | -1.7% | -2.2 to +1.8% |
| 1B Q4_K_M | +0.2 to +1.6% | +6.2% | +12.7% | +17.6% | -0.3% |

The Q8_0 rows are a null control: Q8_0 takes the same path before and after this PR. Its negative numbers come from noisy runs: one PR run at npl 1 gave 41.0 t/s against 48.3-49.1 t/s for every other run, and iteration 1 at npl 8 gave 240.6 (base) vs 229.2 (PR). Apart from those, base and PR match within 0.5% at npl 1 and 8. The raw output of every run is in the details below.

`test-backend-ops -o MUL_MAT -b CUDA0`: 3020/3020 passed. The tested shapes include n = 1-9 for q4_K, q5_K and q4_0.

<details>
<summary>Threshold sweeps (per-step decode time in ms)</summary>

PASTE results/sweeps.md HERE

</details>

<details>
<summary>Reproduction</summary>

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DLLAMA_BUILD_TESTS=ON
cmake --build build --target llama-batched-bench test-backend-ops

llama-batched-bench -m Llama-3.2-3B-Instruct-Q4_K_M.gguf -ngl 99 -c 8192 -npp 32 -ntg 128 -npl 1,2,4,5,6,7,8,9,16
test-backend-ops test -b CUDA0 -o MUL_MAT
```

</details>

<details>
<summary>Full llama-batched-bench output, Llama 3.2 3B Q4_K_M (3 paired iterations)</summary>

PASTE results/paired-bench/llama-3.2-3b-q4km.txt HERE (and the other four files, or link them)

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES. Claude (Claude Code) found the slowdown, read the dispatch code, wrote the sweep and benchmark scripts, ran the benchmarks and drafted this description. I reviewed the change and the measurements.

_Written with Claude_

---
Before submitting (remove this section):
- Rebase onto current master and re-run the paired benchmark and test-backend-ops; this was measured on b13494 (22089e2).
- Re-check that no open PR already tunes Pascal MMVQ thresholds.
- Commit message trailer per llama.cpp AGENTS.md: `Assisted-by: Claude` (not Co-authored-by).
- You are responsible for every line. Read the diff and the numbers until you can defend them without the assistant.
