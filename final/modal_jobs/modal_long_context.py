"""Long-context correctness on a Modal H200 (final Stage 2):
- test 40K: compile modules/qwen3_model.cu and run server/test_long_context.py (ours in full mode vs HF sdpa fp32 / bf16);
- needle: start our server (full mode) or vLLM (the weekly measurement's flags) and run server/test_needle.py against it.

Run from final/:
    modal run -m modal_jobs.modal_long_context --test long --rope-scaling '<json>' [--prompt-tokens 40960]
    modal run -m modal_jobs.modal_long_context --test needle --server ours [--rope-scaling '<json>'] [--model Qwen/Qwen3-30B-A3B]
    modal run -m modal_jobs.modal_long_context --test needle --server vllm
The exit status is the test result; the needle output is also written to build/needle/<server>.txt.
"""
import os
import subprocess
from pathlib import Path

import modal

from modal_jobs.aiperf_common import SERVER_LOG, wait_ready
from modal_jobs.modal_common import GPU, HF_HOME, WORKDIR, compile_module, hf_cache, image, run_script, server_command
from modal_jobs.modal_vllm_aiperf import vllm_command, vllm_image

MODEL = "Qwen/Qwen3-4B"
# The needle prompt (131072) and its 64 new tokens need 2050 KV blocks of 64.
NEEDLE_KV_BLOCKS = 2100
TIMEOUT = 3 * 3600

app = modal.App("final-long-context", image=image)
vllm_test_image = vllm_image.add_local_dir(Path(__file__).parent.parent, WORKDIR, ignore=["**/__pycache__", "build", "docs"])


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def long_context(rope_scaling, prompt_tokens):
    lib = compile_module("model")
    return run_script(["server.test_long_context", lib, MODEL, rope_scaling, str(prompt_tokens)])


def needle(server, model=MODEL):
    """Run server/test_needle.py against the started server; returns (exit status, output)."""
    with open(SERVER_LOG, "w") as log:
        process = subprocess.Popen(server, cwd=WORKDIR, stdout=log, stderr=subprocess.STDOUT,
                                   env=os.environ | {"VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1"})
        wait_ready(process)
        result = subprocess.run(["python", "-m", "server.test_needle", model], cwd=WORKDIR, capture_output=True, text=True)
        process.terminate()
        process.wait()
    output = result.stdout + result.stderr + "\n--- server log (tail) ---\n" + open(SERVER_LOG).read()[-6000:]
    print(output, flush=True)
    return result.returncode, output


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def needle_ours(rope_scaling, model):
    lib = compile_module("model")
    return needle(server_command(lib, model, "full", log_steps=True, num_kv_blocks=NEEDLE_KV_BLOCKS, max_batch_size=1,
                                 rope_scaling=rope_scaling), model)


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache}, image=vllm_test_image)
def needle_vllm():
    return needle(vllm_command(MODEL, 131328, True))


@app.local_entrypoint()
def main(test: str = "long", server: str = "ours", rope_scaling: str = "", prompt_tokens: int = 40960, model: str = MODEL):
    if test == "long":
        raise SystemExit(long_context.remote(rope_scaling, prompt_tokens))
    status, output = needle_vllm.remote() if server == "vllm" else needle_ours.remote(rope_scaling, model)
    out = Path("build/needle") / f"{server}-{model.split('/')[-1]}{'-yarn' if rope_scaling else ''}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(output)
    raise SystemExit(status)
