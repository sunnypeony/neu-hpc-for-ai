"""Shared by modal_vllm_aiperf.py and modal_server_aiperf.py: the AIPerf install, the workloads, the AIPerf command, waiting
for a server on localhost, running the configurations of a workload one after another in the server's container, and
saving the results. The two scripts differ only in the image and how the server is started."""
import gzip
import json
import subprocess
import time
import urllib.request
from pathlib import Path

AIPERF_VERSION = "0.13.0"
AIPERF = "/opt/aiperf/bin/aiperf"
# AIPerf in its own venv, so that its dependencies do not change those of the server it measures (needs uv in the image).
INSTALL_AIPERF = f"uv venv --python 3.12 /opt/aiperf && uv pip install --python /opt/aiperf/bin/python aiperf=={AIPERF_VERSION}"
PORT = 8000
ARTIFACTS = "/root/aiperf"
SERVER_LOG = "/root/server.log"
# Concurrency of the smoke workload, also the --max-batch-size of our server when none is given.
CONCURRENCY = 4
# Modal timeout of a workload run (several configurations in one container); the long-context workloads of our server
# default to 1 hour (modal_server_aiperf.py --timeout; Modal allows at most 24 hours).
WORKLOAD_TIMEOUT = 8 * 3600
LONG_TIMEOUTS = {"long128k": 3600, "sweep": 3600}
# AIPerf output files brought back (the summaries); the per-request records and inputs stay in the container, so that the
# result of a workload stays small (a large function result is downloaded from a host the session's network may block).
KEPT_FILES = ["profile_export_aiperf.json", "profile_export_aiperf.csv"]


def config(name, isl, osl, concurrency=None, rate=None, osl_std=0, requests=None, warmup=None):
    """One AIPerf configuration: input / output lengths (output stddev for W4), a fixed concurrency or a Poisson request
    rate. Requests: at least 4 x concurrency and 32 (64 for a rate); warm-up: max(4, concurrency) requests unless given."""
    load = concurrency if concurrency else 0
    return {"name": name, "isl": isl, "osl": osl, "osl_std": osl_std, "concurrency": concurrency, "rate": rate,
            "requests": requests or (max(32, 4 * load) if concurrency else 64),
            "warmup": max(4, load) if warmup is None else warmup}


# Stage 5 workloads (W6 takes its rates at run time, see workload()).
WORKLOADS = {
    # Stages 0-4: the Qwen3-0.6B smoke workload.
    "smoke": [config("smoke", 128, 64, concurrency=CONCURRENCY)],
    # W1 single request: prefill cost and decode time per token against the context length.
    "W1": [config(f"isl{isl}", isl, 128, concurrency=1) for isl in (128, 512, 2048)],
    # W2 concurrency sweep: throughput against latency, batching efficiency.
    "W2": [config(f"c{c}", 512, 128, concurrency=c) for c in (1, 4, 8, 16, 32)],
    # W2 extended to the concurrencies of the K-GPU scaling runs (final Stage 10), same ISL / OSL.
    "W2hi": [config(f"c{c}", 512, 128, concurrency=c) for c in (64, 128)],
    # W3 prefill-heavy against decode-heavy.
    "W3": [config("isl2048-osl32", 2048, 32, concurrency=8), config("isl128-osl512", 128, 512, concurrency=8)],
    # W4 very different output lengths: static batches against continuous batching.
    "W4": [config("osl256-std128", 512, 256, concurrency=8, osl_std=128)],
    # W5 long sequences at high concurrency: KV memory utilization (ISL 1024 instead of 2048: the 32 x 2048 prefill of our
    # server takes about 108 s on Qwen3-4B, human decision in Stage 5).
    "W5": [config("isl1024-osl256-c32", 1024, 256, concurrency=32)],
    # Weekly long-context measurement of the final project (CLAUDE.md): one 131072-token sequence, 256 output tokens.
    "long128k": [config("isl131072-osl256", 131072, 256, concurrency=1, requests=3, warmup=1)],
    # The assignment's single-command measurement (final Stage 14): one sequence, 3072 input and 1024 output tokens, after one
    # warm-up request.
    "single": [config("isl3072-osl1024", 3072, 1024, concurrency=1, requests=1, warmup=1)],
    # TTFT scaling sweep of the weekly measurement's configuration (final Stage 0 step 10): 1 request per length, no warm-up.
    "sweep": [config(f"isl{n}-osl16", n, 16, concurrency=1, requests=1, warmup=0) for n in (4096, 8192, 16384, 32768)],
}


def workload(name, rates="", only="", requests=0, repeat=1, warmup=-1):
    """The configurations of a workload: W6 is ISL 512 / OSL 128 at the Poisson request rates of rates ("0.5,1,2");
    only keeps one configuration by name; requests overrides its request count, warmup (if >= 0) its warm-up count;
    repeat runs each configuration that many times (names get -r<i>)."""
    configs = [config(f"rate{r}", 512, 128, rate=float(r)) for r in rates.split(",")] if name == "W6" else WORKLOADS[name]
    configs = [c for c in configs if not only or c["name"] == only]
    if requests:
        configs = [c | {"requests": requests} for c in configs]
    if warmup >= 0:
        configs = [c | {"warmup": warmup} for c in configs]
    if repeat > 1:
        configs = [c | {"name": f"{c['name']}-r{i}"} for c in configs for i in range(1, repeat + 1)]
    return configs


def aiperf_command(model, c, artifact_dir):
    # completions endpoint + streaming: the raw prompt is sent (no chat template, no Qwen3 thinking); ignore_eos makes
    # every request produce exactly its max_tokens; temperature 0 makes vLLM decode greedily like our server.
    load = ["--concurrency", str(c["concurrency"])] if c["concurrency"] else ["--request-rate", str(c["rate"]), "--arrival-pattern", "poisson"]
    return [AIPERF, "profile", "--model", model, "--tokenizer", model, "--url", f"http://localhost:{PORT}",
            "--endpoint-type", "completions", "--streaming",
            "--synthetic-input-tokens-mean", str(c["isl"]), "--synthetic-input-tokens-stddev", "0",
            "--output-tokens-mean", str(c["osl"]), "--output-tokens-stddev", str(c["osl_std"]),
            "--extra-inputs", '{"ignore_eos": true, "temperature": 0}',
            # AIPerf rejects --warmup-request-count 0; without the flag it runs no warm-up phase.
            *load, "--request-count", str(c["requests"]),
            *(["--warmup-request-count", str(c["warmup"])] if c["warmup"] else []),
            "--random-seed", "0", "--request-timeout-seconds", str(WORKLOAD_TIMEOUT),
            # Neither optional collector has a source here (our server has no Prometheus /metrics, no DCGM exporter on either
            # server); a disabled collector stops heartbeating and is reaped, which fails the run ("ProducerReaped", exit 1)
            # when it happens before its empty results are delivered (final Stage 10). Only the request metrics are used.
            "--no-server-metrics", "--no-gpu-telemetry",
            "--ui-type", "simple", "--artifact-dir", artifact_dir]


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


def run_configs(model, configs):
    """Run AIPerf for every configuration against the server on localhost (its output in SERVER_LOG). Returns
    {name: {"status", "seconds", "files"}}: the KEPT_FILES of the configuration's directory and the part of the server log
    written during the run, gzipped (server_log.txt.gz)."""
    results = {}
    for c in configs:
        directory = f"{ARTIFACTS}/{c['name']}"
        command = aiperf_command(model, c, directory)
        print(" ".join(command), flush=True)
        offset = Path(SERVER_LOG).stat().st_size
        began = time.time()
        status = subprocess.run(command).returncode
        seconds = time.time() - began
        with open(SERVER_LOG, "rb") as log:
            log.seek(offset)
            server_log = log.read()
        files = {name: (Path(directory) / name).read_bytes() for name in KEPT_FILES if (Path(directory) / name).exists()}
        files["server_log.txt.gz"] = gzip.compress(server_log)
        print(f"{c['name']}: exit {status}, {c['requests']} requests, {seconds:.0f} s", flush=True)
        results[c["name"]] = {"status": status, "seconds": seconds, "files": files, "requests": c["requests"]}
    return results


def save(results, name):
    """Write the results of run_configs to build/aiperf/<name>/<config>/ locally (plus run.txt: requests, seconds,
    exit status); returns the worst exit status."""
    for config_name, result in results.items():
        out = Path("build/aiperf") / name / config_name
        for path, data in result["files"].items():
            (out / path).parent.mkdir(parents=True, exist_ok=True)
            (out / path).write_bytes(data)
        (out / "run.txt").write_text(f"requests {result['requests']} seconds {result['seconds']:.1f} exit {result['status']}\n")
        print(f"{name}/{config_name}: {result['requests']} requests, {result['seconds']:.0f} s, exit {result['status']} -> {out}")
    print(f"\n{name}: TTFT and ITL in ms (avg / p50 / p99), output tokens/s")
    print(f"{'configuration':<22} {'TTFT':>26} {'ITL':>26} {'tok/s':>9}")
    for config_name, result in results.items():
        if "profile_export_aiperf.json" in result["files"]:
            d = json.loads(result["files"]["profile_export_aiperf.json"])
            t, i = d["time_to_first_token"], d["inter_token_latency"]
            print(f"{config_name:<22} {t['avg']:>9.1f} / {t['p50']:>6.1f} / {t['p99']:>6.1f} "
                  f"{i['avg']:>9.3f} / {i['p50']:>6.3f} / {i['p99']:>6.3f} {d['output_token_throughput']['avg']:>9.1f}")
    return max(result["status"] for result in results.values())
