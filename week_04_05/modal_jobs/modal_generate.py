"""Compile the self-contained C++ programs (engine/qwen3_generate.cu, engine/qwen3_tokenize.cpp) on a Modal GPU and run
engine/test_generate.py, or qwen3_generate on one prompt, with a real checkpoint (cached in the week7-hf-cache Modal
Volume).

Run from week7_qwen3_4B_cuTile/:
    modal run -m modal_jobs.modal_generate --model Qwen/Qwen3-0.6B                      # tests F and G; exit status is the result
    modal run -m modal_jobs.modal_generate --model Qwen/Qwen3-4B --prompt "北京是中国的"   # generate text for one prompt
"""
import subprocess

import modal

from modal_jobs.modal_common import GPU, HF_HOME, TIMEOUT, WORKDIR, compile_program, hf_cache, image, run_script

app = modal.App("week7-qwen3-generate", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model, prompt):
    generate = compile_program("engine/qwen3_generate.cu")
    if prompt:
        # Downloading the pinned checkpoint is not part of the C++ program.
        from server.server import checkpoint_dir
        result = subprocess.run([generate, str(checkpoint_dir(model)), "32", prompt], cwd=WORKDIR)
        return result.returncode
    tokenize = compile_program("engine/qwen3_tokenize.cpp")
    return run_script(["engine.test_generate", generate, tokenize, model])


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B", prompt: str = ""):
    raise SystemExit(run.remote(model, prompt))
