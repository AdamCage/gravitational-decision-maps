"""Measure duration of real, synthetic-payload DMA transfers with CUDA events.

No network traffic, user data in the payload, clock control or system-wide CUDA reset.
The decoder receives durations. The payload is a known fixed diagnostic pattern.
"""
import ctypes as C
from contextlib import ExitStack
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np


def library():
    if os.name == "nt":
        root = Path(os.environ["CUDA_PATH"])
        for path in (root/"bin/x64/cudart64_13.dll",root/"bin/cudart64_12.dll"):
            if path.is_file():
                return C.WinDLL(str(path.resolve()))
        raise FileNotFoundError("Set CUDA_PATH to a CUDA toolkit installation")
    return C.CDLL("libcudart.so")


def device():
    """Public hardware metadata only, without machine IDs."""
    fields = ("name","driver_version","pcie.link.gen.current","pcie.link.width.current",
              "clocks.current.sm","temperature.gpu","utilization.gpu")
    rows = subprocess.check_output(["nvidia-smi","-i","0","--query-gpu="+",".join(fields),
                                    "--format=csv,noheader,nounits"],text=True)
    return dict(zip(fields,[s.strip() for s in rows.strip().split(",")],strict=True),
                os=platform.system(),python=platform.python_version())


class CudaMeter:
    """One bounded private stream and a reusable page-locked host allocation."""

    def __init__(self,max_bytes,capacity):
        if not (0 < max_bytes <= 16*1024**2 and 0 < capacity <= 1024):
            raise ValueError("Invalid buffer or batch capacity")
        self.lib=library()
        self.limit,self.capacity=int(max_bytes),int(capacity)
        ptr,pp,size,i = C.c_void_p,C.POINTER(C.c_void_p),C.c_size_t,C.c_int
        functions=dict(cudaSetDevice=[i],cudaRuntimeGetVersion=[C.POINTER(i)],
                       cudaMallocHost=[pp,size],cudaFreeHost=[ptr],
                       cudaMalloc=[pp,size],cudaFree=[ptr],
                       cudaStreamCreateWithFlags=[pp,C.c_uint],cudaStreamDestroy=[ptr],
                       cudaStreamSynchronize=[ptr],cudaEventCreate=[pp],cudaEventDestroy=[ptr],
                       cudaMemcpyAsync=[ptr,ptr,size,i,ptr],cudaEventRecord=[ptr,ptr],
                       cudaEventElapsedTime=[C.POINTER(C.c_float),ptr,ptr])
        for name,types in functions.items():
            f=getattr(self.lib,name)
            f.argtypes,f.restype=types,i
        self.lib.cudaGetErrorString.argtypes=[i]
        self.lib.cudaGetErrorString.restype=C.c_char_p
        self.closed=True

    def _call(self,f,*args):
        code=f(*args)
        if code:
            msg=self.lib.cudaGetErrorString(code)
            raise RuntimeError(f"{f.__name__}: {code}, {msg!r}")

    def __enter__(self):
        if not self.closed:
            raise RuntimeError("Already acquired")
        self.closed=False
        lib=self.lib
        def allocate(create,destroy,*args):
            ptr=C.c_void_p()
            self._call(create,C.byref(ptr),*args)
            stack.callback(self._call,destroy,ptr)
            return ptr
        with ExitStack() as stack:
            self._call(lib.cudaSetDevice,0)
            ver=C.c_int()
            self._call(lib.cudaRuntimeGetVersion,C.byref(ver))
            self.version=ver.value
            self.stream=allocate(lib.cudaStreamCreateWithFlags,lib.cudaStreamDestroy,1)
            self.host=allocate(lib.cudaMallocHost,lib.cudaFreeHost,self.limit)
            self.gpu=allocate(lib.cudaMalloc,lib.cudaFree,self.limit)
            C.memset(self.host,0x5a,self.limit)
            self.events=[allocate(lib.cudaEventCreate,lib.cudaEventDestroy)
                         for _ in range(self.capacity+1)]
            stack.callback(self._call,lib.cudaStreamSynchronize,self.stream)
            self._finalize=stack.pop_all()
        return self

    def __exit__(self,*exc):
        self.closed=True
        self._finalize.close()

    def loop_check(self):
        """Full round trip outside timing. Bytes cross the bus correctly on this check."""
        if self.closed:
            raise RuntimeError("Meter is not open")
        for value in (0x4d,0x5a):
            C.memset(self.host,value,self.limit)
            for dst,src,kind in ((self.gpu,self.host,1),(self.host,self.gpu,2)):
                self._call(self.lib.cudaMemcpyAsync,dst,src,self.limit,kind,self.stream)
                self._call(self.lib.cudaStreamSynchronize,self.stream)
                if kind==1:
                    C.memset(self.host,0,self.limit)
            if C.string_at(self.host,self.limit)!=bytes([value])*self.limit:
                raise ArithmeticError("Diagnostic round trip failed")

    def measure(self,sizes,reverse=False):
        if self.closed:
            raise RuntimeError("Meter is not open")
        sizes=np.asarray(sizes)
        if (sizes.dtype.kind not in "iu" or sizes.ndim!=1 or not 1<=len(sizes)<=self.capacity
                or min(sizes)<1 or max(sizes)>self.limit):
            raise ValueError("Invalid transfer lengths")
        dst,src,kind=(self.host,self.gpu,2) if reverse else (self.gpu,self.host,1)
        stream=self.stream
        record=self.lib.cudaEventRecord
        copy=self.lib.cudaMemcpyAsync
        events=self.events
        t0=time.perf_counter_ns()
        self._call(record,events[0],stream)
        for i,size in enumerate(sizes.tolist(),1):
            self._call(copy,dst,src,size,kind,stream)
            self._call(record,events[i],stream)
        self._call(self.lib.cudaStreamSynchronize,stream)
        wall=time.perf_counter_ns()-t0
        dt=C.c_float()
        elapsed=self.lib.cudaEventElapsedTime
        us=np.empty(len(sizes),dtype=np.float64)
        for i in range(len(sizes)):
            self._call(elapsed,C.byref(dt),events[i],events[i+1])
            us[i]=1000*dt.value
        if not np.isfinite(us).all() or us.min()<0:
            raise ArithmeticError("Invalid event time")
        return us,wall
