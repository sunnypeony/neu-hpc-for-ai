"""Modal image, GPU and compile settings shared by every modal_<module>.py (toolchain validated by smoke_test/, see CLAUDE.md "工具链")."""
import subprocess
from pathlib import Path

import modal

WORKDIR = "/root/week7"
# Real checkpoints are cached across runs in a Modal Volume mounted at HF_HOME.
HF_HOME = "/root/hf_cache"
hf_cache = modal.Volume.from_name("week7-hf-cache", create_if_missing=True)

# C++ tokenizer for the self-contained programs: the C API of mlc-ai/tokenizers-cpp (the HF tokenizers Rust library,
# crate pinned to 0.21.4) built as a static library at a fixed commit, and the nlohmann/json single header at a fixed tag.
TOKENIZERS_CPP = "/opt/tokenizers-cpp"
TOKENIZERS_CPP_COMMIT = "c586c52f93f7b060753bd2388eb96a105cb7374d"
NLOHMANN_JSON = "/opt/nlohmann"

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
    .env({"HF_HOME": HF_HOME})
    .add_local_python_source("modal_common")
    .add_local_dir(Path(__file__).parent, WORKDIR, ignore=["**/__pycache__", "**/*.so", "docs", ".venv", "__debug__", ".DS_Store"])
)
GPU = "A10"
TIMEOUT = 3600
NVCC = ["nvcc", "--enable-tile", "-std=c++20", "-arch=sm_80", "-shared", "-Xcompiler", "-fPIC"]
# Executables (qwen3_generate.cu, qwen3_tokenize.cpp) link the tokenizer's static library.
NVCC_PROGRAM = ["nvcc", "--enable-tile", "-std=c++20", "-arch=sm_80"]
PROGRAM_FLAGS = [f"-I{TOKENIZERS_CPP}/include", f"-I{NLOHMANN_JSON}", f"-L{TOKENIZERS_CPP}/rust/target/release",
                 "-ltokenizers_c", "-ldl", "-lpthread", "-lm"]


def compile_module(module):
    """Compile qwen3_<module>.cu inside the Modal container; returns the path of the shared library."""
    lib = f"/tmp/libqwen3_{module}.so"
    subprocess.run(NVCC + [f"qwen3_{module}.cu", "-o", lib], cwd=WORKDIR, check=True)
    return lib


def compile_program(source):
    """Compile the executable source (e.g. qwen3_generate.cu) inside the Modal container; returns its path."""
    program = f"/tmp/{Path(source).stem}"
    subprocess.run(NVCC_PROGRAM + [source, "-o", program] + PROGRAM_FLAGS, cwd=WORKDIR, check=True)
    return program


def run_script(args):
    """Run python with args (script and its arguments) in the uploaded folder; returns its exit status."""
    result = subprocess.run(["python"] + args, cwd=WORKDIR)
    return result.returncode


def compile_and_run(module):
    """Compile qwen3_<module>.cu and run run_<module>.py against <module>_test.db inside the Modal container.
    Returns the exit status of run_<module>.py (0 iff all cases pass)."""
    lib = compile_module(module)
    return run_script([f"run_{module}.py", f"{module}_test.db", lib])
