"""Shared by modal_vllm_aiperf.py and modal_server_aiperf.py: the AIPerf install, its command and workload, and waiting for
a server on localhost to be ready. The two scripts differ only in the image and how the server is started."""
import time
import urllib.request
from pathlib import Path

AIPERF_VERSION = "0.13.0"
AIPERF = "/opt/aiperf/bin/aiperf"
# AIPerf in its own venv, so that its dependencies do not change those of the server it measures (needs uv in the image).
INSTALL_AIPERF = f"uv venv --python 3.12 /opt/aiperf && uv pip install --python /opt/aiperf/bin/python aiperf=={AIPERF_VERSION}"
PORT = 8000
ARTIFACTS = "/root/aiperf"
# Small workload: fixed input and output lengths, a few concurrent requests.
INPUT_TOKENS = 128
OUTPUT_TOKENS = 64
CONCURRENCY = 4
REQUESTS = 32
WARMUP_REQUESTS = 4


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
    """Poll /health until the server process answers 200 (the first run also downloads the checkpoint)."""
    while server.poll() is None:
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health") as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise SystemExit(f"server exited with status {server.returncode}")


def artifacts():
    """The AIPerf output files by path relative to ARTIFACTS."""
    return {str(p.relative_to(ARTIFACTS)): p.read_bytes() for p in Path(ARTIFACTS).rglob("*") if p.is_file()}


def save(files, name):
    """Write the returned AIPerf output files to build/aiperf/<name>/ locally."""
    out = Path("build/aiperf") / name
    for path, data in files.items():
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        (out / path).write_bytes(data)
    print(f"AIPerf output written to {out}")
