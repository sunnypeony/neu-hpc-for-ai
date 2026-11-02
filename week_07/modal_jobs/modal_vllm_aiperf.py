"""Start `vllm serve` on a Modal H100 and run `aiperf profile` against it on localhost in the same container; the AIPerf
output files are copied back to build/aiperf/vllm-<model>/ (not committed).

vLLM has its own image (not modal_common.image). AIPerf is installed in a separate venv of that image so that its
dependencies do not change vLLM's. Both versions are pinned.

Run from week_07/:
    modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-0.6B
"""
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

from modal_jobs.modal_common import GPU, HF_HOME, TIMEOUT, hf_cache

VLLM_VERSION = "0.32.0"
AIPERF_VERSION = "0.13.0"
AIPERF = "/opt/aiperf/bin/aiperf"
PORT = 8000
ARTIFACTS = "/root/aiperf"
# Small workload for the smoke test: fixed input and output lengths, a few concurrent requests.
INPUT_TOKENS = 128
OUTPUT_TOKENS = 64
CONCURRENCY = 4
REQUESTS = 32
WARMUP_REQUESTS = 4

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:13.4.3-devel-ubuntu24.04", add_python="3.12")
    .pip_install("uv")
    .run_commands(
        f"uv pip install --system vllm=={VLLM_VERSION}",
        f"uv venv --python 3.12 /opt/aiperf && uv pip install --python /opt/aiperf/bin/python aiperf=={AIPERF_VERSION}",
    )
    .env({"HF_HOME": HF_HOME})
)

app = modal.App("week07-vllm-aiperf", image=vllm_image)


def vllm_command(model):
    return ["vllm", "serve", model, "--port", str(PORT), "--dtype", "bfloat16", "--max-model-len", "4096", "--seed", "0"]


def aiperf_command(model):
    # completions endpoint + streaming: the raw prompt is sent (no chat template, no Qwen3 thinking); ignore_eos makes
    # every request produce exactly OUTPUT_TOKENS tokens; temperature 0 makes vLLM decode greedily like our server.
    return [AIPERF, "profile", "--model", model, "--tokenizer", model, "--url", f"http://localhost:{PORT}",
            "--endpoint-type", "completions", "--streaming",
            "--synthetic-input-tokens-mean", str(INPUT_TOKENS), "--synthetic-input-tokens-stddev", "0",
            "--output-tokens-mean", str(OUTPUT_TOKENS), "--output-tokens-stddev", "0",
            "--extra-inputs", '{"ignore_eos": true, "temperature": 0}',
            "--concurrency", str(CONCURRENCY), "--request-count", str(REQUESTS),
            "--warmup-request-count", str(WARMUP_REQUESTS), "--random-seed", "0",
            "--ui-type", "simple", "--artifact-dir", ARTIFACTS]


def wait_ready(server):
    """Poll /health until vLLM answers (the first run also downloads the checkpoint into the cache Volume)."""
    while server.poll() is None:
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health") as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise SystemExit(f"vllm serve exited with status {server.returncode}")


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model):
    subprocess.run(["vllm", "--version"])
    subprocess.run([AIPERF, "--version"])
    print(" ".join(vllm_command(model)), flush=True)
    server = subprocess.Popen(vllm_command(model))
    wait_ready(server)
    hf_cache.commit()
    print(" ".join(aiperf_command(model)), flush=True)
    status = subprocess.run(aiperf_command(model)).returncode
    server.terminate()
    server.wait()
    files = {str(p.relative_to(ARTIFACTS)): p.read_bytes() for p in Path(ARTIFACTS).rglob("*") if p.is_file()}
    return status, files


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B"):
    status, files = run.remote(model)
    out = Path("build/aiperf") / f"vllm-{model.split('/')[-1]}"
    for name, data in files.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(data)
    print(f"AIPerf output written to {out}")
    raise SystemExit(status)
