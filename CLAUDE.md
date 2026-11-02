# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A fork of upstream SGLang that adds a HybridGen-style decode-time KV cache offloading backend (`--attention-backend hybrid_kvcache`) for MHA/GQA models. It is the system implementation for the AttnDuo paper ("Scaling Long-Context LLM Inference through Logit-Level CPU-GPU Collaborative Attention"); the paper PDF lives outside the repo at `/home/binma/ISCA27.pdf`. Everything outside the files listed below is upstream SGLang. For SGLang itself, see https://docs.sglang.io/.

Branches: `main` holds the HybridGen backend. `origin/offload-only-baseline` adds an `offload_only` baseline attention backend for comparison.

## HybridGen architecture

The idea: keep a recent KV window on GPU and offload older KV to host memory. At each decode step, the CPU scores the host-resident keys (QKᵀ) and picks the top-k tokens. Only those tokens' V (plus their scores) go to the GPU. The GPU then computes one merged softmax over the CPU top-k logits and the dense GPU segment.

- `python/sglang/srt/layers/attention/hybrid_kvcache_backend.py`: `HybridKVCacheAttnBackend`, registered in `attention_registry.py`.
  - **Extend/prefill** always delegates to `TorchNativeAttnBackend` (`self._fallback`).
  - **Decode** also falls back to torch_native until some request has been evicted (`_host_segments` is non-empty). After that it runs `_run_hybrid_decode`, a per-request loop.
  - **Eviction** happens in `init_forward_metadata` → `_maybe_evict_per_request`. It runs once per forward, not per layer. The GPU residency cap is `max(prompt_len * gpu_cache_factor, min_gpu_recent_tokens, 1)`. The oldest excess tokens are backed up to `MHATokenToKVPoolHost` (created lazily in `_ensure_host_pool`), and their host slot ids are appended to `_host_segments[req_pool_idx]` (oldest first).
  - **Feedback** (`_maybe_step_feedback`) runs only at the last layer of a decode step, so every layer in the step sees the same `topk_ratio` / `cpu_k_cap`. Adaptive state is reset to the initial values for each new request, because one backend instance serves many requests.
  - **Overlap paths**: an H2D side stream and a GPU partial-attention side stream. Both are guarded by size thresholds: `_h2d_overlap_min_bytes` and `_partial_overlap_min_cpu_tokens` (4096 host tokens).
- `hybridgen_topk.py`: CPU top-k scoring (grouped bmm, GQA-aware, reusable `CPUTopKWorkspace`) and Triton kernels for merged-softmax attention, GPU dense partial attention, and partial+top-k merge. It also has PyTorch reference versions; the unit tests check the Triton kernels against them.
- `hybridgen_feedback.py`: analytical latency model (`ModelSpecs`, `SystemSpecs`, host vs. device latency) plus `FeedbackController`, which adapts `topk_ratio` and `cpu_k_cap`.
- `python/sglang/srt/mem_cache/hybridgen_release.py`: GPU KV slots of offloaded, request-owned tokens are physically freed during decode. Their `req_to_token` entries are then set to the sentinel `RELEASED_DEVICE_KV_SLOT = 0` (slot 0 is SGLang's reserved dummy slot). `chunk_cache.py` and `radix_cache.py` import these helpers so they never free or reuse a released slot. Prefixes protected by RadixCache, and tokens evicted during extend, keep GPU shadow copies instead of being released.
- `python/sglang/srt/server_args.py`: `hybridgen_*` fields and `--hybridgen-*` CLI flags.
  - Key flags: `gpu-cache-factor` (default 1.0, which keeps the whole prompt on GPU), `min-gpu-recent-tokens` (512; 0 = factor-only), `topk-ratio`, `cpu-k-cap`, `feedback-interval` (0 = off), `host-ratio`, `host-layout`.

## Commands

The README's example commands use paths from another machine: `/home/binkma/...`, the `.venv`, and `MODEL=/grand/...`. No `.venv` exists in this checkout yet, so adjust the interpreter and model paths before running them.

Run the HybridGen unit tests from the repo root. Each test file runs directly as a unittest script:

```bash
PYTHONPATH=python python test/registered/unit/layers/test_hybridgen_topk.py
PYTHONPATH=python python test/registered/unit/layers/test_hybridgen_feedback.py
PYTHONPATH=python python test/registered/unit/layers/test_hybridgen_residency.py
PYTHONPATH=python python test/registered/unit/mem_cache/test_hybridgen_release.py
# single test case:
PYTHONPATH=python python test/registered/unit/layers/test_hybridgen_topk.py TestHybridGenTopKWorkspace.test_workspace_matches_plain_topk_and_reuses_buffers
```

Lint and format with pre-commit (isort, ruff, black): `pre-commit run --files <changed files>`.

Launch the server (forced offload; the README has the full proxy-unsetting env):

```bash
PYTHONPATH=python python -m sglang.launch_server --model-path "$MODEL" --port 31000 \
  --attention-backend hybrid_kvcache \
  --disable-radix-cache --disable-cuda-graph --disable-piecewise-cuda-graph \
  --max-running-requests 1 --max-total-tokens 12288 --mem-fraction-static 0.70 \
  --hybridgen-gpu-cache-factor 0.1 --hybridgen-min-gpu-recent-tokens 512 \
  --hybridgen-topk-ratio 0.05 --hybridgen-cpu-k-cap 2048 \
  --hybridgen-feedback-interval 4 --hybridgen-host-ratio 2.0 --hybridgen-host-layout layer_first
```

For the pure-GPU baseline, use `--attention-backend torch_native` and drop the `--hybridgen-*` flags. The README's "Benchmark Requests" section has a POST `/generate` script with `ignore_eos` for prompt- and generation-length sweeps. `--max-total-tokens` must be raised for long-context runs.

Profiling: set `SGLANG_HYBRIDGEN_PROFILE=1` (with optional `SGLANG_HYBRIDGEN_PROFILE_INTERVAL`) to log per-layer timing for CPU top-k, host V gather, H2D, GPU attention/merge, and eviction. Profiling inserts GPU syncs, so use it for attribution only, not for throughput numbers.

## Paper experiment context

- Paper default setup: batch size 1, sequence length 2K. AttnDuo keeps the 512 most recent KV tokens per request on GPU, and every offloading baseline uses the same GPU KV budget. StreamingLLM uses 4 sink tokens plus a 1024-token window. Primary platform (Machine A): A100-80GB, Xeon Gold 5320, 128 GB DRAM.
- Figure 16 ("Performance under different sequence length") reports end-to-end latency for sequence lengths 2K, 4K, 8K, 16K, and 32K plus a geomean, on Qwen2.5-7B and Llama-3.1-8B. Latency is normalized to FlexGen (Base). Compared systems: FlexGen, MoE-Lightning, Keyformer, H2O, StreamingLLM, InfiniGen, AttnDuo.

## Repo notes

`INTEGRATION.md` is a local, git-ignored design scratch note. Keep user-facing documentation in `README.md`.
