"""Generate build/moe_test.db (tests/generate_moe_test.py, unchanged), compile modules/qwen3_moe_ep.cu (NCCL) and run
tests/run_moe_ep.py with K ranks, one process per GPU, on K Modal H200 in one container (final Stage 9).

Run from final/ (the database is generated in the container):
    modal run -m modal_jobs.modal_moe_ep --k 2
The exit status is the test result (rank 0's, and every rank must exit 0).
"""
import os
import subprocess
import tempfile
from pathlib import Path

import modal

from modal_jobs.modal_common import BUILD, TIMEOUT, WORKDIR, compile_module, image, run_script

app = modal.App("final-qwen3-moe-ep", image=image)


@app.function(gpu="H200", timeout=TIMEOUT)
def run(k):
    lib = compile_module("moe_ep")
    database = Path(f"{BUILD}/moe_test.db")
    database.unlink(missing_ok=True)
    status = run_script(["tests.generate_moe_test", str(database)])
    if status:
        return status
    exchange = tempfile.mkdtemp(prefix="moe-ep-")
    processes = [subprocess.Popen(["python", "-m", "tests.run_moe_ep", str(database), lib, str(k), str(r), exchange],
                                  cwd=WORKDIR, env=os.environ | {"CUDA_VISIBLE_DEVICES": str(r)})
                 for r in range(k)]
    statuses = [p.wait() for p in processes]
    print(f"exit status per rank: {statuses}", flush=True)
    return max(statuses)


@app.local_entrypoint()
def main(k: int = 2):
    raise SystemExit(run.with_options(gpu=f"H200:{k}").remote(k))
