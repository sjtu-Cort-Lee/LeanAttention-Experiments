"""Offline NVRTC compiler. Run directly to test without touching the GPU."""
import ctypes as C
import hashlib
import os
from pathlib import Path

def compile_decode(arch=89):
    src = Path(__file__).with_name("decode.cu").read_bytes()
    cuda = Path(os.environ["CUDA_PATH"])
    options = [f"--gpu-architecture=sm_{arch}".encode(), b"--std=c++17",
               os.fsencode("-I" + str(cuda / "include")), b"--ptxas-options=-v"]
    with os.add_dll_directory(str(cuda / "bin")):
        lib = C.CDLL(str(cuda / "bin" / "nvrtc64_120_0.dll"))
        def check(name, *args):
            rc = getattr(lib, "nvrtc" + name)(*args)
            if rc:
                raise RuntimeError("nvrtc" + name, rc)
        program = C.c_void_p()
        size = C.c_size_t()
        check("CreateProgram", C.byref(program), src, b"decode.cu", 0, None, None)
        try:
            opt = (C.c_char_p * len(options))(*options)
            status = lib.nvrtcCompileProgram(program, len(options), opt)
            check("GetProgramLogSize", program, C.byref(size))
            buf = C.create_string_buffer(size.value)
            check("GetProgramLog", program, buf)
            log = buf.value.decode(errors="replace")
            if status:
                raise RuntimeError("nvrtcCompileProgram", status, log)
            check("GetCUBINSize", program, C.byref(size))
            buf = C.create_string_buffer(size.value)
            check("GetCUBIN", program, buf)
            return buf.raw, dict(source=hashlib.sha256(src).hexdigest(),
                                 cubin=hashlib.sha256(buf.raw).hexdigest(),
                                 options=[os.fsdecode(o) for o in options], log=log)
        finally:
            check("DestroyProgram", C.byref(program))

if __name__ == "__main__":
    print(compile_decode()[1]["log"])
