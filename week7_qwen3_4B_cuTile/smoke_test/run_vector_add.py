"""Calls the vector add tile kernel in libvector_add.so and compares against the CPU result."""
import ctypes
import sqlite3
import sys

import torch

lib = ctypes.CDLL(sys.argv[1])
lib.vector_add.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
lib.vector_add.restype = ctypes.c_int

print("sqlite3.sqlite_version", sqlite3.sqlite_version)
assert sqlite3.sqlite_version_info >= (3, 37), "schema.sql uses STRICT tables"
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name())

for n in [1, 1000, 1024, 8000]:
    a = torch.randn(n, dtype=torch.bfloat16)
    b = torch.randn(n, dtype=torch.bfloat16)
    expected = a + b
    a_gpu = a.cuda()
    b_gpu = b.cuda()
    c_gpu = torch.empty_like(a_gpu)
    err = lib.vector_add(a_gpu.data_ptr(), b_gpu.data_ptr(), c_gpu.data_ptr(), n)
    assert err == 0, f"CUDA error {err}"
    assert torch.equal(c_gpu.cpu(), expected), n
    print(f"n={n}: ok")
