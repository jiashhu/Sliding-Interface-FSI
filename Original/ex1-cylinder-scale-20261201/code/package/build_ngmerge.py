"""Build the small merge adapter against the active installed NGSolve ABI.

Run on the solver host with the same Python/environment as the drivers.
"""
import hashlib
import builtins
import re
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sysconfig


def configuration():
    import ngsolve
    import netgen
    # Wheels and conda layouts install headers under their environment prefix.
    module=Path(ngsolve.__file__).resolve()
    prefix=module.parents[4]
    include=Path(os.environ.get('FSI_NGSOLVE_INCLUDE',str(prefix/'include/netgen')))
    libraries=Path(os.environ.get('FSI_NGSOLVE_LIB',str(module.parent.parent/'netgen_mesher.libs')))
    python_include=Path(sysconfig.get_path('include'))
    if not (python_include/'Python.h').exists():python_include=prefix/'include'/('python'+platform.python_version()[:3])
    source=Path(__file__).resolve().parent/'native/ngmerge.cpp'
    identity=hashlib.sha256(source.read_bytes()+source.with_name('thread_capacity.hpp').read_bytes()+Path(__file__).read_bytes()+str(module).encode()+ngsolve.__version__.encode()
        +platform.python_version().encode()+(include/'sparsematrix.hpp').read_bytes()
        +(include/'pybind11/detail/internals.h').read_bytes()).hexdigest()[:16]
    output=source.parents[2]/'build/ngmerge'/identity/('_fsi_ngmerge'+sysconfig.get_config_var('EXT_SUFFIX'))
    return source,include,libraries,python_include,output


def build():
    source,inc,libs,pyinc,output=configuration()
    output.parent.mkdir(parents=True,exist_ok=True)
    # Match the wheel's ABI flag and pybind type-registry key. GCC 9 can
    # accept -fabi-version=14 while reporting 1013; sharing the loaded wheel's
    # registry explicitly is necessary for its BaseMatrix Python wrappers.
    ids=[k for k in vars(builtins) if k.startswith('__pybind11_internals_')]
    abi=next((re.search(r'_cxxabi(10[0-9]+)',k).group(1) for k in ids if '_gcc_libstdcpp_cxxabi' in k),None)
    abi_flags=['-fabi-version='+str(int(abi)-1000),'-DPYBIND11_BUILD_ABI="_cxxabi'+abi+'"'] if abi else []
    command=[shutil.which(os.environ.get('CXX','c++')),'-std=c++17','-O3','-DNDEBUG','-fPIC','-shared','-pthread',
       *abi_flags,'-DNGS_PYTHON','-DNETGEN_PYTHON','-DNG_PYTHON','-DPYBIND11_SIMPLE_GIL_MANAGEMENT',
       '-I'+str(inc),'-I'+str(pyinc),str(source),'-L'+str(libs),'-Wl,-rpath,'+str(libs),
       '-lngsolve','-lngla','-lngstd','-lngcore','-o',str(output)]
    subprocess.run(command,check=True)
    output.with_suffix(output.suffix+'.json').write_text(json.dumps(dict(command=command,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()),indent=2)+'\n')
    print(output,flush=True)
    return output


def load():
    output=configuration()[-1]
    if not output.exists():
        raise RuntimeError('Build native merge on this host: python package/build_ngmerge.py')
    spec=importlib.util.spec_from_file_location('_fsi_ngmerge',output)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


if __name__=='__main__':build()
