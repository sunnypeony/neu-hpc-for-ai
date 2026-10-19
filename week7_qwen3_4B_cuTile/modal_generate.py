"""Compile the self-contained C++ programs (qwen3_generate.cu, qwen3_tokenize.cpp) on a Modal GPU and run test_generate.py,
or qwen3_generate on one prompt, with a real checkpoint (cached in the week7-hf-cache Modal Volume).

Run from week7_qwen3_4B_cuTile/:
    modal run modal_generate.py --model Qwen/Qwen3-0.6B                      # tests F and G; exit status is the result
    modal run modal_generate.py --model Qwen/Qwen3-4B --prompt "北京是中国的"   # generate text for one prompt
"""
import subprocess
import sys

import modal

from modal_common import GPU, HF_HOME, TIMEOUT, WORKDIR, compile_program, hf_cache, image, run_script

app = modal.App("week7-qwen3-generate", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model, prompt):
    generate = compile_program("qwen3_generate.cu")
    if prompt:
        # Downloading the pinned checkpoint is not part of the C++ program.
        sys.path.insert(0, WORKDIR)
        from server import checkpoint_dir
        result = subprocess.run([generate, str(checkpoint_dir(model)), "32", prompt], cwd=WORKDIR)
        return result.returncode
    tokenize = compile_program("qwen3_tokenize.cpp")
    return run_script(["test_generate.py", generate, tokenize, model])


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B", prompt: str = ""):
    raise SystemExit(run.remote(model, prompt))
