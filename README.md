# Faster batched LLM decoding on Pascal GPUs (GTX 10xx) in llama.cpp

A 12-line change to llama.cpp's CUDA kernel selection that makes batched decoding on a GTX 1070 Ti up to **27% faster** at 6-8 parallel sequences, with no change at other batch sizes.

## The problem

I was measuring how many game NPCs a local LLM can voice at once on an 8 GB GTX 1070 Ti. Batching works well (a decode step for 16 sequences takes about 2.3x as long as for one, not 16x), except for one odd spot: **decoding 8 sequences was slower per step than decoding 9.**

| batch | 1 | 4 | 5 | 6 | 7 | **8** | **9** | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| ms per decode step (Llama 3.2 3B Q4_K_M, official b13494 build) | 15.4 | 21.7 | 24.5 | 25.6 | 29.6 | **33.5** | **29.3** | 31.7 | 35.6 |

## The cause

For quantized weights llama.cpp picks one of two matrix-multiply kernels by batch size (`ne11`):

- **MMVQ** (vector kernel) for `ne11 <= 8`. It unpacks the quantized weights again for every column, which is cheap for 1-2 columns but expensive for k-quants at 6-8.
- **MMQ** (tiled kernel) above that. It unpacks once per tile and shares the work across columns.

The switch point is `MMVQ_MAX_BATCH_SIZE = 8`, and `ggml_cuda_should_use_mmvq()` lowers it per GPU (RTX 4090, RTX 5090, Volta, Jetson Orin, several AMD GPUs). Consumer Pascal (compute 6.1) had no entry, so it always used 8.

## The fix

[`pascal-mmvq.patch`](pascal-mmvq.patch), against llama.cpp b13494 (22089e2):

```cpp
if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_DP4A && cc < GGML_CUDA_CC_VOLTA) {
    switch (type) { // tuned on GTX 1070 Ti
        case GGML_TYPE_Q4_K: return ne11 <= 5;
        case GGML_TYPE_Q5_K: return ne11 <= 6;
        case GGML_TYPE_Q4_0: return ne11 <= 7;
        default:             return ne11 <= MMVQ_MAX_BATCH_SIZE;
    }
}
```

The thresholds come from sweeping each type with a temporary env-var hook ([`sweep-hook.patch`](sweep-hook.patch), data in [`results/sweeps.md`](results/sweeps.md)). Q6_K and Q8_0 were swept too and keep the default. The pattern matches the comment in llama.cpp's own code: k-quants are expensive to unpack, so MMQ wins sooner for them.

## Results

`llama-batched-bench` decode throughput (S_TG), mean of 3 paired runs of the parent commit and the patch, same toolchain, alternating order. GTX 1070 Ti, CUDA 12.9, Windows 10, driver 582.28.

| model | batch 1-5 | 6 | 7 | 8 | 9, 16 |
|---|---:|---:|---:|---:|---:|
| Llama 3.2 3B Q4_K_M | +0.0 to +0.9% | +9.9% | +20.5% | **+27.4%** | +0.0% |
| Llama 3.2 3B Q5_K_M | -0.1 to +0.1% | -0.0% | +1.5% | **+13.6%** | -0.1 to +0.0% |
| Llama 3.2 3B Q4_0 | -0.2 to +0.1% | -0.0% | -0.0% | **+6.1%** | +0.0% |
| Llama 3.2 3B Q8_0 (unchanged path) | -6.1 to +0.0% | -0.6% | -2.7% | -1.7% | -2.2 to +1.8% |
| Llama 3.2 1B Q4_K_M | +0.2 to +1.6% | +6.2% | +12.7% | **+17.6%** | -0.3% |

Q8_0 takes the same code path before and after, so it is a null control. Its negative numbers come from a few noisy runs, visible in the [raw output](results/paired-bench/). Consumer Pascal cannot lock its clocks.

Correctness: `test-backend-ops test -b CUDA0 -o MUL_MAT` passed 3020/3020, including n = 1-9 for q4_K, q5_K and q4_0 ([log](results/test-backend-ops-MUL_MAT.log)).

Only one GPU was tested. Other compute 6.1 cards (GTX 1050-1080 Ti, P40, P4) share the architecture but may have a different best threshold.

## Why it matters for games

Batches of 6-8 are a natural size for game NPCs: a party of companions, a tavern table, a guard squad reacting to the same event, or 8 candidate lines generated at once so the game can keep the best one. On this card a 3B model serving 8 NPCs goes from 245 to 312 tokens/s.

## Repository

| path | contents |
|---|---|
| `pascal-mmvq.patch` | the change (12 lines, one file) |
| `PR_DRAFT.md` | draft pull request description for llama.cpp |
| `sweep-hook.patch` | experiment-only env-var hook used for the sweeps |
| `scripts/sweep.py` | threshold sweep driver |
| `scripts/pairbench.py` | paired base-vs-patch benchmark |
| `results/` | sweep tables, raw benchmark output, test log |

## Status

Not yet submitted upstream. It needs a rebase onto current llama.cpp master and a re-run of the benchmark and tests first.
