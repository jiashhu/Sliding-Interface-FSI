"""Server benchmark of reference, previous optimized, and fully native interfaces."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shlex
import socket
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'package'))
from spherical_overlay import SphereOverlay
from spherical_interface_assembly import assemble_spherical_interface
from overlay_fixtures import octahedron, rotation


def publish(output, name, data):
    p = output/(name+'.tmp')
    p.write_text(json.dumps(data, indent=2)+'\n')
    p.replace(output/name)


def publish_npz(output,name,**arrays):
    """Publish final diagnostic fields atomically, before completion status."""
    temporary=output/(name+'.tmp')
    with temporary.open('xb') as stream:
        np.savez_compressed(stream,**arrays)
        stream.flush();os.fsync(stream.fileno())
    temporary.replace(output/name)


def begin(output, parameters):
    output = output.resolve()
    if output == ROOT or output in ROOT.parents or any(
            d == output or d in output.parents for d in
            [ROOT/'package', ROOT/'tests', ROOT/'EX0', ROOT/'EX2']):
        raise ValueError('Output must be a separate results directory')
    output.mkdir(parents=True, exist_ok=False)
    sources = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
               for folder in ['package', 'tests','EX0','EX2'] for p in (ROOT/folder).rglob('*')
               if p.is_file() and p.suffix in ['.cpp', '.py','.hpp','.h','.json']}
    metadata = dict(command=shlex.join(sys.argv), output=str(output),
                    host=socket.gethostname(), platform=platform.platform(),
                    python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    parameters=parameters, random_seed=812, source_sha256=sources,
                    started=datetime.now(timezone.utc).isoformat(),
                    revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                    dirty=subprocess.check_output(['git','status','--porcelain'], cwd=ROOT, text=True).strip(),
                    thread_environment={k:os.environ.get(k) for k in
                        ['FSI_NUM_THREADS','FSI_NATIVE_THREADS','FSI_VOLUME_BACKEND','FSI_MERGE_BACKEND','FSI_INTERFACE_SPARSE_BACKEND','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    publish(output, 'metadata.json', metadata)
    publish(output, 'status.json', {'status':'running'})
    return output


def matrix_inputs(inner, outer):
    itet = np.concatenate((inner, np.zeros((len(inner),1,3))), axis=1)
    center = outer.sum(axis=1)
    center /= np.linalg.norm(center, axis=1)[:,None]
    otet = np.concatenate((outer, 1.8*center[:,None,:]), axis=1)
    coefficients = lambda t:np.linalg.inv(np.concatenate((t,np.ones((len(t),4,1))),axis=2))
    n = len(inner)
    vi = np.arange(n*30).reshape(n,30)
    vo = vi+n*30
    pi = np.arange(n*4).reshape(n,4)+n*60
    po = pi+n*4
    return coefficients(itet), coefficients(otet), vi, vo, pi, po, n*68


def benchmark(refinement, repeats, threads):
    from test_spherical_interface_assembly import driver_basis
    from test_native_overlay import moments
    outer = octahedron(refinement)
    inner = outer@rotation(.317).T
    ci,co,vi,vo,pi,po,total = matrix_inputs(inner,outer)
    velocity = np.random.default_rng(812).normal(size=total)
    basis = driver_basis()
    overlays = {b:SphereOverlay(outer,1.,quadrature_order=8,backend=b) for b in ['python','cpp']}
    rules = {}
    geometry = {}
    geometry_threads = {}
    for backend in ['python','cpp']:
        overlays[backend].quadrature(inner)
        times=[]
        for _ in range(repeats):
            start=perf_counter();rules[backend]=overlays[backend].quadrature(inner)
            times.append(perf_counter()-start)
        geometry[backend]=times
    for t in threads:
        os.environ['FSI_NATIVE_THREADS']=str(t)
        times=[]
        for _ in range(repeats):
            start=perf_counter();overlays['cpp'].quadrature(inner);times.append(perf_counter()-start)
        geometry_threads[str(t)]=times
    os.environ['FSI_NATIVE_THREADS']='2'
    timings={};matrices={}
    for backend in ['python','cpp']:
        q=rules['python']
        inputs=(q,ci,co,vi,vo,pi,po,velocity,1.,.03,.2,total,basis)
        assemble_spherical_interface(*inputs,backend=backend)
        times=[]
        for _ in range(repeats):
            start=perf_counter();matrices[backend]=assemble_spherical_interface(*inputs,backend=backend)
            times.append(perf_counter()-start)
        timings[backend]=times
    # Independently time entire paths; do not add separately measured medians.
    pipelines={}
    for name,gb,ab in [('reference','python','python'),('previous','python','cpp'),('native','cpp','cpp')]:
        times=[]
        for _ in range(repeats):
            start=perf_counter();q=overlays[gb].quadrature(inner)
            matrix=assemble_spherical_interface(q,ci,co,vi,vo,pi,po,velocity,1.,.03,.2,total,basis,backend=ab)
            times.append(perf_counter()-start)
        pipelines[name]=times
        if name=='native':native=matrix
    norm=np.linalg.norm(matrices['python'].data)
    error=float(np.linalg.norm((native-matrices['python']).data)/norm)
    same_rule=float(np.linalg.norm((matrices['cpp']-matrices['python']).data)/norm)
    moment_error=float(np.max(np.abs(moments(rules['cpp'],np.zeros(3),1.)-
                                     moments(rules['python'],np.zeros(3),1.))))
    # Input mesh has small caps at these refinements: default order 8 resolves sphere moments.
    assert error<1e-11,(refinement,error)
    assert same_rule<5e-13,(refinement,same_rule)
    assert moment_error<2e-10,(refinement,moment_error)
    q=rules['cpp']
    med=lambda x:float(np.median(x))
    return dict(refinement=refinement,faces_per_side=len(outer),patches=q.patch_count,
                quadrature_points=len(q.weights),geometry_seconds=geometry,
                geometry_thread_seconds=geometry_threads,assembly_seconds=timings,
                pipeline_seconds=pipelines,geometry_speedup=med(geometry['python'])/med(geometry['cpp']),
                pipeline_speedup_vs_previous=med(pipelines['previous'])/med(pipelines['native']),
                pipeline_speedup_vs_reference=med(pipelines['reference'])/med(pipelines['native']),
                relative_matrix_difference=error,same_rule_matrix_difference=same_rule,
                maximum_moment_difference=moment_error,
                sphere_area_relative_error=float(abs(q.weights.sum()-4*np.pi)/(4*np.pi)),
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--refinements',type=int,nargs='+',default=[1,2,3])
    p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args()
    if any(n<1 or n>4 for n in a.refinements) or a.repeats<1:p.error('Invalid settings')
    output=begin(a.output,dict(refinements=a.refinements,repeats=a.repeats,threads=[1,2,4]))
    results=[]
    try:
        for n in a.refinements:
            result=benchmark(n,a.repeats,[1,2,4]);results.append(result)
            publish(output,'benchmark.json',results)
            print(json.dumps(result),flush=True)
        publish(output,'status.json',dict(status='complete',completed=datetime.now(timezone.utc).isoformat(),
                 outputs=['metadata.json','benchmark.json'],completed_cases=len(results)))
    except Exception as error:
        publish(output,'status.json',dict(status='failed',error=repr(error)))
        raise


if __name__=='__main__':main()
