"""Optional scoped C oneMKL thread control for direct references/fallbacks."""
from contextlib import contextmanager
import ctypes
from pathlib import Path

@contextmanager
def direct_threads(threads):
    if not 1<=threads<=16:raise ValueError('Direct thread cap must be1..16')
    maps=Path('/proc/self/maps')
    paths=sorted({line.split()[-1] for line in maps.read_text().splitlines()
                  if 'libmkl_rt' in line and '/' in line.split()[-1]}) if maps.exists() else []
    if not paths:
        yield dict(library=None,requested=threads);return
    lib=ctypes.CDLL(paths[0]);query=lib.MKL_Get_Max_Threads
    query.argtypes=[];query.restype=ctypes.c_int
    setter=lib.MKL_Set_Num_Threads_Local
    setter.argtypes=[ctypes.c_int];setter.restype=ctypes.c_int
    before=int(query());previous=int(setter(threads))
    try:
        if int(query())!=threads:raise RuntimeError('MKL local thread control failed')
        yield dict(library=paths[0],before=before,actual=int(query()))
    finally:
        setter(previous)
        if int(query())!=before:raise RuntimeError('MKL local thread restoration failed')
