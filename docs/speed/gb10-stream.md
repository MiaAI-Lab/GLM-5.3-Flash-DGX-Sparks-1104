# Greedy streaming on a second pair of DGX Sparks

On this pair, changing only `DENSE=q8` to `DENSE=q4` in the 1104 configuration increased
single-stream throughput by 15.1% and four-stream throughput by 12.3%. The Python
deployment was faster on both workloads. These are end-to-end client measurements
from one sequential comparison. They do not isolate the effect of the engine.

| Deployment in run order | 1 stream, tok/s | 4 streams total, tok/s | 1 stream TTFT, ms | 4 streams mean TTFT, ms | 8K TTFT, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python 0.6.0, dense q4 | 54.19 | 111.57 | 142.5 | 221.0 | 4.022 |
| Native 1.3.0, dense q8 | 42.08 | 80.34 | 164.2 | 430.2 | 6.152 |
| Native 1.3.0, dense q4 | 48.42 | 90.22 | 166.6 | 439.6 | 6.026 |

## Setup

- Two GB10s, driver 580.126.09, TP2, one RoCE HCA per rank. This differs from the
  two-device setup in the main results. The native logs confirmed RoCE gathers.
- Same GLM-5.3-Flash EXL3 4 bpw checkpoint (`078455ff`) and DFlash2 (`bf582e4e`).
  Four streams, 1,048,576 context, FP8 KV, vision enabled.
- Python recipe [3fd60dfc](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold/commit/3fd60dfc836fab0f1ed0fd4f0afaf2a1d62b2aab),
  image suffix `e66c657a433d`. Native recipe `6c55c20d`, TensorFold `81de26f6`,
  16 patches, `HEAD=q8`, `KV_SHARD=0`. Both native runs used the same image.
- Temperature zero, thinking disabled per request, streaming over loopback on rank 0.
  All measured requests reported zero cached tokens.

## Repeat the workload

Use an idle server. Run the script once per configuration from the checkout root
on the serving host. Change the base URL and served model if needed. For a server
requiring authentication, set `BENCH_API_KEY` in the environment.

```sh
python3 docs/speed/gb10_stream.py --base http://127.0.0.1:8020 --model GLM-5.3-Flash > run.jsonl
python3 docs/speed/gb10_stream.py --summary run.jsonl
```

The script repeats the original request sequence with added validation. It excludes
one 12-token warm-up. Each short prompt was 29 tokens. Throughput is total completion
tokens divided by total batch wall time, including client setup and first-token wait.
TTFT is measured per request from sending it to the first nonempty content delta.
The long case uses repetitive filler with the answer at the end, so it measures
latency and only checks simple extraction. Inspect the usage counts before comparing runs.

| Deployment | Three single batches, 256 tokens each (s) | Two four-way batches, 4 × 192 tokens each (s) | Two 8,218-token requests, TTFT (s) |
| --- | --- | --- | --- |
| Python q4 | 4.7169, 4.7752, 4.6807 | 7.1368, 6.6308 | 4.0308, 4.0135 |
| Native q8 | 6.1600, 6.2805, 5.8122 | 9.2375, 9.8807 | 6.1541, 6.1500 |
| Native q4 | 5.2480, 5.2217, 5.3899 | 8.2361, 8.7895 | 6.0163, 6.0357 |

The small sample, similar prompts and fixed ordering limit generalization.
This workload does not measure sampled prose, coding or accuracy. In particular,
the q4 timings do not address the quality loss documented in [config.sh](../../scripts/config.sh).
