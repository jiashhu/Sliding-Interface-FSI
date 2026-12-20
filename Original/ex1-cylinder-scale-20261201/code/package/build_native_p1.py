"""Build the auxiliary-space adapter on the same NGSolve host as the solver."""
import hashlib,builtins,re,importlib.util,json,os,shutil,subprocess,sysconfig,platform
from pathlib import Path
from build_ngmerge import configuration as merge_configuration

def configuration():
 import ngsolve
 _,inc,libs,pyinc,_=merge_configuration()
 source=Path(__file__).resolve().parent/'native/p1_auxiliary.cpp'
 identity=hashlib.sha256(source.read_bytes()+source.with_name('thread_capacity.hpp').read_bytes()+Path(__file__).read_bytes()+ngsolve.__version__.encode()
  +str(Path(ngsolve.__file__).resolve()).encode()+platform.python_version().encode()
  +(inc/'blockjacobi.hpp').read_bytes()+(inc/'pybind11/detail/internals.h').read_bytes()).hexdigest()[:16]
 output=source.parents[2]/'build/native_p1'/identity/('_fsi_native_p1'+sysconfig.get_config_var('EXT_SUFFIX'))
 return source,inc,libs,pyinc,output

def build():
 source,inc,libs,pyinc,output=configuration();output.parent.mkdir(parents=True,exist_ok=True)
 ids=[k for k in vars(builtins) if k.startswith('__pybind11_internals_')]
 abi=next((re.search(r'_cxxabi(10[0-9]+)',k).group(1) for k in ids if '_gcc_libstdcpp_cxxabi' in k),None)
 flags=['-fabi-version='+str(int(abi)-1000),'-DPYBIND11_BUILD_ABI="_cxxabi'+abi+'"'] if abi else []
 command=[shutil.which(os.environ.get('CXX','c++')),'-std=c++17','-O3','-DNDEBUG','-fPIC','-shared','-pthread',*flags,
  '-DNGS_PYTHON','-DNETGEN_PYTHON','-DNG_PYTHON','-DPYBIND11_SIMPLE_GIL_MANAGEMENT',
  '-I'+str(inc),'-I'+str(pyinc),str(source),'-L'+str(libs),'-Wl,-rpath,'+str(libs),
  '-lngsolve','-lngla','-lngstd','-lngcore','-o',str(output)]
 subprocess.run(command,check=True)
 output.with_suffix(output.suffix+'.json').write_text(json.dumps(dict(command=command,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()),indent=2)+'\n')
 print(output,flush=True);return output

def load():
 output=configuration()[-1]
 if not output.exists():raise RuntimeError('Build native P1 on the solver host: python package/build_native_p1.py')
 spec=importlib.util.spec_from_file_location('_fsi_native_p1',output);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
if __name__=='__main__':build()
