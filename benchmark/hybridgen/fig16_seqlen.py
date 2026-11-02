"""Figure 16 sweep: end-to-end generation latency vs. sequence length.

For each backend config, launch one SGLang server, then for each sequence
length send one warmup request plus N measured requests (batch size 1) and
record TTFT (prefill) and end-to-end latency via the streaming /generate API.
Results are appended as JSON lines to --out.

Example:
    PYTHONPATH=python .venv/bin/python benchmark/hybridgen/fig16_seqlen.py \
        --model /home/binma/models/Qwen2.5-7B --backends torch_native hybrid_kvcache \
        --seq-lens 2048 4096 8192 16384 32768 --gen-len 128 \
        --out results/fig16/qwen2.5-7b.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]

# Paper setup (Sec. 5.1.1): keep the 512 most recent KV tokens on GPU,
# offload everything older. gpu_cache_factor=0 makes the residency cap
# max(0, min_gpu_recent_tokens, 1) = 512 regardless of prompt length.
HYBRID_COMMON = [
    "--hybridgen-gpu-cache-factor", "0",
    "--hybridgen-min-gpu-recent-tokens", "512",
    "--hybridgen-host-ratio", "2.0",
    "--hybridgen-host-layout", "layer_first",
]

BACKENDS = {
    # Pure GPU, no offload (reference only; not a Figure 16 bar).
    "torch_native": ["--attention-backend", "torch_native"],
    # AttnDuo / HybridGen.
    "hybrid_kvcache": [
        "--attention-backend", "hybrid_kvcache",
        *HYBRID_COMMON,
        "--hybridgen-topk-ratio", "0.05",
        "--hybridgen-cpu-k-cap", "2048",
        "--hybridgen-feedback-interval", "4",
    ],
    # FlexGen-style AoG baseline (only on the offload-only-baseline branch).
    "offload_only": ["--attention-backend", "offload_only", *HYBRID_COMMON],
}


def build_server_cmd(args, backend: str, max_total_tokens: int) -> list[str]:
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", args.model,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--disable-radix-cache",
        "--disable-cuda-graph",
        "--disable-piecewise-cuda-graph",
        "--max-running-requests", "1",
        "--max-total-tokens", str(max_total_tokens),
        "--context-length", str(max_total_tokens),
        "--mem-fraction-static", str(args.mem_fraction_static),
        "--chunked-prefill-size", str(args.chunked_prefill_size),
        *BACKENDS[backend],
    ]
    if args.numa_node is not None and shutil.which("numactl"):
        node = str(args.numa_node)
        cmd = ["numactl", f"--cpunodebind={node}", f"--membind={node}", *cmd]
    return cmd


def wait_ready(base_url: str, proc: subprocess.Popen, timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            if requests.get(f"{base_url}/health_generate", timeout=60).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(5)
    raise TimeoutError("server did not become ready in time")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def make_prompt(prompt_len: int, vocab_lo: int, vocab_hi: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(vocab_lo, vocab_hi) for _ in range(prompt_len)]


def run_one(base_url: str, input_ids: list[int], gen_len: int) -> dict:
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "max_new_tokens": gen_len,
            "temperature": 0,
            "ignore_eos": True,
        },
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft = None
    meta = {}
    with requests.post(f"{base_url}/generate", json=payload, stream=True, timeout=7200) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data:"):
                continue
            body = line[len(b"data:"):].strip()
            if body == b"[DONE]":
                break
            if ttft is None:
                ttft = time.perf_counter() - t0
            meta = json.loads(body).get("meta_info", meta)
    e2e = time.perf_counter() - t0
    completion = meta.get("completion_tokens", 0)
    decode = e2e - (ttft or 0.0)
    return {
        "ttft_s": ttft,
        "e2e_s": e2e,
        "decode_s": decode,
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": completion,
        "decode_tok_per_s": (completion - 1) / decode if completion > 1 and decode > 0 else None,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--backends", nargs="+", default=["torch_native", "hybrid_kvcache"],
                   choices=sorted(BACKENDS))
    p.add_argument("--seq-lens", nargs="+", type=int,
                   default=[2048, 4096, 8192, 16384, 32768])
    p.add_argument("--gen-len", type=int, default=128)
    p.add_argument("--seq-len-mode", choices=["prompt", "total"], default="prompt",
                   help="prompt: prompt_len = seq_len; total: prompt_len = seq_len - gen_len")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--port", type=int, default=31000)
    p.add_argument("--mem-fraction-static", type=float, default=0.40)
    p.add_argument("--chunked-prefill-size", type=int, default=8192)
    p.add_argument("--numa-node", type=int, default=0)
    p.add_argument("--vocab-range", nargs=2, type=int, default=[1000, 30000])
    p.add_argument("--startup-timeout", type=float, default=1200)
    p.add_argument("--out", required=True)
    p.add_argument("--log-dir", default=None)
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir) if args.log_dir else out.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    plan = []
    for s in args.seq_lens:
        prompt_len = s if args.seq_len_mode == "prompt" else s - args.gen_len
        plan.append((s, prompt_len))
    max_total_tokens = max(pl for _, pl in plan) + args.gen_len + 256

    base_url = f"http://127.0.0.1:{args.port}"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)
    env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"

    model_tag = Path(args.model.rstrip("/")).name
    for backend in args.backends:
        cmd = build_server_cmd(args, backend, max_total_tokens)
        log_path = log_dir / f"{model_tag}.{backend}.server.log"
        print(f"[fig16] launching {backend}: {' '.join(cmd)}", flush=True)
        with open(log_path, "w") as log_f:
            proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=log_f,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                wait_ready(base_url, proc, args.startup_timeout)
                for seq_len, prompt_len in plan:
                    ids = make_prompt(prompt_len, *args.vocab_range, seed=seq_len)
                    run_one(base_url, ids, min(args.gen_len, 16))  # warmup
                    for rep in range(args.repeats):
                        res = run_one(base_url, ids, args.gen_len)
                        rec = {
                            "model": model_tag, "backend": backend, "seq_len": seq_len,
                            "prompt_len": prompt_len, "gen_len": args.gen_len,
                            "repeat": rep, **res,
                        }
                        print("[fig16]", json.dumps(rec), flush=True)
                        with open(out, "a") as f:
                            f.write(json.dumps(rec) + "\n")
            finally:
                stop_server(proc)
        print(f"[fig16] {backend} done; server log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
