"""Build the portable C++17 interface kernel, without extra Python packages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess


def native_path():
    source = Path(__file__).resolve().parent / 'native/interface_kernel.cpp'
    inputs = [source, source.with_name('cylinder_cap.cpp'), source.with_name('cylinder_side.cpp'), source.with_name('overlay_result.hpp'), source.with_name('overlay_kernel.cpp'),
              source.with_name('interface_sparse.cpp'),source.with_name('interface_patch.hpp'),source.with_name('thread_capacity.hpp')]
    identity = hashlib.sha256(b''.join(p.read_bytes() for p in inputs)+platform.machine().encode()).hexdigest()[:16]
    suffix = '.dylib' if platform.system() == 'Darwin' else '.so'
    return source.parents[2] / 'build/native' / ('fsi_interface_'+identity+suffix)


def build():
    source = Path(__file__).resolve().parent / 'native/interface_kernel.cpp'
    geometry = source.with_name('overlay_kernel.cpp')
    sparse_source = source.with_name('interface_sparse.cpp')
    output = native_path()
    compiler = shutil.which(os.environ.get('CXX', 'c++'))
    if compiler is None:
        raise RuntimeError('A C++17 compiler is required. Set CXX to its path.')
    output.parent.mkdir(parents=True,exist_ok=True)
    command = [compiler,'-std=c++17','-O3','-DNDEBUG','-fPIC','-pthread',
               '-dynamiclib' if platform.system()=='Darwin' else '-shared',str(source),str(geometry),str(source.with_name('cylinder_side.cpp')),str(source.with_name('cylinder_cap.cpp')),str(sparse_source),'-o',str(output)]
    subprocess.run(command,check=True)
    output.with_suffix(output.suffix+'.json').write_text(json.dumps({
        'command':command,'platform':platform.platform(),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'cylinder_cap_sha256':hashlib.sha256(source.with_name('cylinder_cap.cpp').read_bytes()).hexdigest(),
        'cylinder_side_sha256':hashlib.sha256(source.with_name('cylinder_side.cpp').read_bytes()).hexdigest(),
        'geometry_sha256':hashlib.sha256(geometry.read_bytes()).hexdigest(),
        'sparse_source_sha256':hashlib.sha256(sparse_source.read_bytes()).hexdigest(),
        'patch_header_sha256':hashlib.sha256(source.with_name('interface_patch.hpp').read_bytes()).hexdigest()
    },indent=2)+'\n')
    print(output)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    build()
