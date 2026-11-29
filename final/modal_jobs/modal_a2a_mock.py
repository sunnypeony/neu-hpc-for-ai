"""Compile multigpu/a2a_mock.cu (Part 2: two-GPU mock of the MoE all-to-all) and run it with two MPI processes on two
H200, one per GPU.

Run from final/:
    modal run -m modal_jobs.modal_a2a_mock    # exit status 0 iff both workers match the CPU expectation
"""
import subprocess
from pathlib import Path

import modal

from modal_jobs.modal_common import BUILD, MPI_FLAGS, NVCC_PROGRAM, TIMEOUT, WORKDIR, image

app = modal.App("final-a2a-mock", image=image)


@app.function(gpu="H200:2", timeout=TIMEOUT)
def run():
    program = f"{BUILD}/a2a_mock"
    Path(BUILD).mkdir(exist_ok=True)
    subprocess.run(NVCC_PROGRAM + ["multigpu/a2a_mock.cu", "-o", program] + MPI_FLAGS, cwd=WORKDIR, check=True)
    result = subprocess.run(["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", "2", program], cwd=WORKDIR)
    return result.returncode


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
