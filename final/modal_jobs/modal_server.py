"""Compile modules/qwen3_model.cu on a Modal GPU and run server/test_server.py, or server/server.py on one prompt, with a
real checkpoint (cached in the week7-hf-cache Modal Volume).

Run from week_07/:
    modal run -m modal_jobs.modal_server --model Qwen/Qwen3-0.6B [--mode kv]          # tests D, E, L; exit status is the result
    modal run -m modal_jobs.modal_server --model Qwen/Qwen3-4B --prompt "北京是中国的"   # generate text for one prompt
"""
import modal

from modal_jobs.modal_common import GPU, HF_HOME, TIMEOUT, compile_module, hf_cache, image, run_script

app = modal.App("week07-qwen3-server", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model, prompt, mode):
    lib = compile_module("model")
    if prompt:
        return run_script(["server.server", lib, model, prompt])
    return run_script(["server.test_server", lib, model, mode])


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B", prompt: str = "", mode: str = "baseline"):
    raise SystemExit(run.remote(model, prompt, mode))
