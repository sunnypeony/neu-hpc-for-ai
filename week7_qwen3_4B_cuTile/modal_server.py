"""Compile qwen3_model.cu on a Modal GPU and run test_server.py, or server.py on one prompt, with a real checkpoint
(cached in the week7-hf-cache Modal Volume).

Run from week7_qwen3_4B_cuTile/:
    modal run modal_server.py --model Qwen/Qwen3-0.6B                      # tests D and E; exit status is the result
    modal run modal_server.py --model Qwen/Qwen3-4B --prompt "北京是中国的"   # generate text for one prompt
"""
import modal

from modal_common import GPU, HF_HOME, TIMEOUT, compile_module, hf_cache, image, run_script

app = modal.App("week7-qwen3-server", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model, prompt):
    lib = compile_module("model")
    if prompt:
        return run_script(["server.py", lib, model, prompt])
    return run_script(["test_server.py", lib, model])


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B", prompt: str = ""):
    raise SystemExit(run.remote(model, prompt))
