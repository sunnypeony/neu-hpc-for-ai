"""Modal image, GPU and compile settings shared by every modal_jobs/modal_<module>.py (toolchain: see CLAUDE.md "Toolchain")."""
import subprocess
from pathlib import Path

import modal

from modal_jobs.aiperf_common import CONCURRENCY, INSTALL_AIPERF, PORT

# final/ is uploaded to WORKDIR, which is the working directory of every remote function and command, so
# the project is imported and run from its root as locally (python -m <package>.<module>).
WORKDIR = "/root/final"
# Compiled libraries and programs and the test databases are in build/ (not committed).
BUILD = f"{WORKDIR}/build"
# Real checkpoints are cached across runs in a Modal Volume mounted at HF_HOME.
HF_HOME = "/root/hf_cache"
hf_cache = modal.Volume.from_name("final-hf-cache", create_if_missing=True)

# C++ tokenizer for the self-contained programs: the C API of mlc-ai/tokenizers-cpp (the HF tokenizers Rust library,
# crate pinned to 0.21.4) built as a static library at a fixed commit, and the nlohmann/json single header at a fixed tag.
TOKENIZERS_CPP = "/opt/tokenizers-cpp"
TOKENIZERS_CPP_COMMIT = "c586c52f93f7b060753bd2388eb96a105cb7374d"
NLOHMANN_JSON = "/opt/nlohmann"
NCCL = "2.32.3-1+cuda13.4"
OPENMPI = "4.1.6-7ubuntu2"

image = (
    modal.Image.from_registry("nvidia/cuda:13.4.3-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "curl")
    .run_commands(
        "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.97.0",
        f"git clone https://github.com/mlc-ai/tokenizers-cpp {TOKENIZERS_CPP} && git -C {TOKENIZERS_CPP} checkout {TOKENIZERS_CPP_COMMIT}",
        f". /root/.cargo/env && cd {TOKENIZERS_CPP}/rust && cargo generate-lockfile && cargo update -p tokenizers --precise 0.21.4 && cargo build --release",
        f"mkdir -p {NLOHMANN_JSON}/nlohmann && curl -sSL -o {NLOHMANN_JSON}/nlohmann/json.hpp https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp",
    )
    .pip_install("torch==2.14.1", "safetensors==0.8.0", "sqlalchemy>=2.0", "numpy", "transformers==5.20.1")
    # The HTTP server (server/http_server.py), and AIPerf in its own venv (modal_jobs/aiperf_common.py).
    .pip_install("fastapi==0.146.0", "uvicorn==0.54.0", "uv")
    .run_commands(INSTALL_AIPERF)
    # The data-parallel server (server/dp_*.py, final Stage 11): ZMQ between its processes, httpx in its load balancer.
    .pip_install("pyzmq==27.1.0", "httpx==0.28.1")
    # Part 2 (multigpu/a2a_mock.cu): NCCL (the version the base image already ships, pinned) and Open MPI (Ubuntu 24.04).
    .apt_install(f"libnccl2={NCCL}", f"libnccl-dev={NCCL}", f"openmpi-bin={OPENMPI}", f"libopenmpi-dev={OPENMPI}")
    .env({"HF_HOME": HF_HOME})
    .workdir(WORKDIR)
    .add_local_dir(Path(__file__).parent.parent, WORKDIR, ignore=["**/__pycache__", "**/*.so", "build", "docs", ".venv", "__debug__", ".DS_Store"])
)
GPU = "H200"
TIMEOUT = 3600
NVCC = ["nvcc", "--enable-tile", "-std=c++20", "-arch=sm_90", "-shared", "-Xcompiler", "-fPIC"]
# Executables (engine/qwen3_generate.cu, engine/qwen3_tokenize.cpp) link the tokenizer's static library.
NVCC_PROGRAM = ["nvcc", "--enable-tile", "-std=c++20", "-arch=sm_90"]
# The kernel headers are included by name: #include "<x>.cuh".
INCLUDE_KERNELS = "-Ikernels"
PROGRAM_FLAGS = [f"-I{TOKENIZERS_CPP}/include", f"-I{NLOHMANN_JSON}", f"-L{TOKENIZERS_CPP}/rust/target/release",
                 "-ltokenizers_c", "-ldl", "-lpthread", "-lm"]

# Multi-GPU programs (multigpu/<x>.cu): Open MPI's headers and library, and NCCL.
MPI_FLAGS = ["-I/usr/lib/x86_64-linux-gnu/openmpi/include", "-lmpi", "-lnccl"]


# The libraries with the expert-parallel MoE layer (kernels/moe_ep.cuh, final Stage 9) link NCCL.
NCCL_MODULES = {"model", "moe_ep"}


def compile_module(module):
    """Compile modules/qwen3_<module>.cu inside the Modal container; returns the path of the shared library."""
    lib = f"{BUILD}/libqwen3_{module}.so"
    Path(BUILD).mkdir(exist_ok=True)
    nccl = ["-lnccl"] if module in NCCL_MODULES else []
    subprocess.run(NVCC + [INCLUDE_KERNELS, f"modules/qwen3_{module}.cu", "-o", lib] + nccl, cwd=WORKDIR, check=True)
    return lib


def compile_program(source):
    """Compile the executable source (e.g. engine/qwen3_generate.cu) inside the Modal container; returns its path."""
    program = f"{BUILD}/{Path(source).stem}"
    Path(BUILD).mkdir(exist_ok=True)
    subprocess.run(NVCC_PROGRAM + [INCLUDE_KERNELS, source, "-o", program] + PROGRAM_FLAGS, cwd=WORKDIR, check=True)
    return program


def run_script(args):
    """Run python -m with args (module and its arguments) in the uploaded folder; returns its exit status."""
    result = subprocess.run(["python", "-m"] + args, cwd=WORKDIR)
    return result.returncode


def compile_and_run(module):
    """Generate build/<module>_test.db with tests/generate_<module>_test.py, compile modules/qwen3_<module>.cu and run
    tests/run_<module>.py against the database, all inside the Modal container. Returns the exit status of the generator
    if it fails, otherwise that of run_<module>.py (0 iff all cases pass)."""
    lib = compile_module(module)
    database = Path(f"{BUILD}/{module}_test.db")
    # The generators append to an existing database.
    database.unlink(missing_ok=True)
    status = run_script([f"tests.generate_{module}_test", str(database)])
    if status:
        return status
    return run_script([f"tests.run_{module}", str(database), lib])


def server_command(lib, model, mode, log_steps=False, num_kv_blocks=0, max_batch_size=CONCURRENCY, rope_scaling=""):
    """The command that starts server/http_server.py on aiperf_common.PORT (num_kv_blocks 0: the server's default pool
    size; max_batch_size by default aiperf_common.CONCURRENCY; rope_scaling: the --rope-scaling JSON, "" for plain RoPE)."""
    return (["python", "-m", "server.http_server", lib, model, "--mode", mode, "--max-batch-size", str(max_batch_size),
             "--port", str(PORT)] + (["--log-steps"] if log_steps else [])
            + (["--num-kv-blocks", str(num_kv_blocks)] if num_kv_blocks else [])
            + (["--rope-scaling", rope_scaling] if rope_scaling else []))
