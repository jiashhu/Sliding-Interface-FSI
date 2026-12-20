"""Strong scaling of actual 3D assembly at a fixed mesh, angle and flow state.

No factorization/time advancement. The real driver prepares the first step,
then the same operations are repeated with at most 16 physical cores.
"""
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter,process_time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'package'))
from benchmark_overlay_pipeline import begin,publish
from validate_spherical_driver import SmallRun


class SnapshotReady(Exception):pass


class AssemblySnapshot(SmallRun):
    def __init__(self,h,inventory=False):
        super().__init__(h);self.inventory=inventory;self.stop_found=False
    def visit_Expr(self,node):
        if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='SetNumThreads':
            # Old NGSolve caches assembly partitions during initialization.
            # A partition built with 2 tasks cannot be used with 1 thread.
            node.value.args=[ast.Constant(1)]
            return self.generic_visit(node)
        if isinstance(node.value,ast.ListComp) and isinstance(node.value.elt,ast.Call) and getattr(node.value.elt.func,'attr',None)=='Assemble':
            node.value.generators[0].iter.elts=[x for x in node.value.generators[0].iter.elts
                                                if not isinstance(x,ast.Name) or x.id!='Rhs_F']
            return self.generic_visit(node)
        call=node.value if isinstance(node.value,ast.Call) else None
        if call and isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Name) and call.func.value.id=='B_uv' and call.func.attr=='Assemble':
            name='__snapshot_stop' if self.inventory else '__snapshot_gate'
            marker=ast.Expr(ast.Call(ast.Name(name,ast.Load()),[],[]))
            return marker if self.inventory else [marker,super().visit_Expr(node)]
        if call and isinstance(call.func,ast.Name) and call.func.id=='print' and call.args and isinstance(call.args[0],ast.Constant) and call.args[0].value=='Start Assemble':
            self.stop_found=True
            return ast.Expr(ast.Call(ast.Name('__snapshot_stop',ast.Load()),[],[]))
        return super().visit_Expr(node)


def physical_cpus():
    allowed=os.sched_getaffinity(0)
    rows=subprocess.check_output(['lscpu','-p=CPU,CORE,SOCKET,NODE'],text=True)
    chosen={}
    for row in rows.splitlines():
        if row.startswith('#'):continue
        cpu,core,socket,node=map(int,row.split(','))
        if cpu in allowed:chosen.setdefault((socket,core),(socket,node,cpu))
    return [x[2] for x in sorted(chosen.values())]


def pin(cpus):
    # Existing worker pools and subsequently created threads use the same mask.
    for tid in Path('/proc/self/task').iterdir():
        try:os.sched_setaffinity(int(tid.name),cpus)
        except ProcessLookupError:pass


def samples(call,repeats):
    wall=[];cpu=[];result=None
    for _ in range(repeats):
        t=perf_counter();c=process_time();result=call()
        cpu.append(process_time()-c);wall.append(perf_counter()-t)
    return result,dict(wall_seconds=wall,cpu_seconds=cpu,
                       median_seconds=float(np.median(wall)),
                       average_busy_cores=float(sum(cpu)/sum(wall)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--h',type=float,default=.015)
    p.add_argument('--threads',type=int,nargs='+',default=[1,2,4,8,16])
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--source-repeats',type=int,default=2)
    p.add_argument('--max-dofs',type=int,default=1500000)
    p.add_argument('--inventory-only',action='store_true')
    a=p.parse_args()
    if a.h<.0025 or a.h>.03 or any(t<1 or t>16 for t in a.threads):p.error('Use h>=.0025 and 1..16 cores')
    if a.repeats<1 or a.source_repeats<1:p.error('Repeats must be positive')
    cpus=physical_cpus()
    if max(a.threads)>len(cpus):p.error('Not enough physical cores')
    # Keep all default cases on one socket. Never use SMT siblings.
    cpus=cpus[:max(a.threads)]
    parameters=dict(h=a.h,threads=a.threads,repeats=a.repeats,source_repeats=a.source_repeats,
        state_time=.01,dt=.01,max_dofs=a.max_dofs,inventory_only=a.inventory_only,
        physical_cpus=cpus,blas_threads=1,solver='not run',random_seed=812)
    output=begin(a.output,parameters)
    try:
        import ngsolve as ng
        from block_solver import csr_matrix
        from spherical_interface_assembly import assemble_spherical_interface
        from performance import combine_interface_and_bulk
        pin(cpus)
        ns={'__name__':'__assembly_snapshot__','__file__':str(ROOT/'EX0/SI/New2_Conv_EulerSPH1.py')}
        def stop():raise SnapshotReady()
        def gate():
            if ns['fes'].ndof>a.max_dofs:
                raise ValueError('Mesh has {} DOFs, above limit {}'.format(ns['fes'].ndof,a.max_dofs))
        ns.update(__snapshot_stop=stop,__snapshot_gate=gate)
        transform=AssemblySnapshot(a.h,a.inventory_only)
        tree=ast.fix_missing_locations(transform.visit(ast.parse(Path(ns['__file__']).read_text())))
        assert transform.stop_found
        started=perf_counter()
        try:exec(compile(tree,ns['__file__'],'exec'),ns)
        except SnapshotReady:pass
        else:raise RuntimeError('Snapshot stop was not reached')
        gate()
        mesh=dict(h=a.h,dofs=ns['fes'].ndof,elements=ns['mesh_ALL'].ne,
                  setup_seconds=perf_counter()-started,ngsolve=ng.__version__,
                  mesh_coordinate_sha256=hashlib.sha256(ns['CoordsInt'].tobytes()+ns['CoordsExt'].tobytes()).hexdigest()
                      if 'CoordsInt' in ns else None)
        if not a.inventory_only:
            mesh.update(patches=ns['interface_rule'].patch_count,
                        quadrature_points=len(ns['interface_rule'].weights))
        publish(output,'mesh.json',mesh);print('MESH '+str(mesh),flush=True)
        if a.inventory_only:
            publish(output,'status.json',dict(status='complete',completed=datetime.now(timezone.utc).isoformat(),
                outputs=['metadata.json','mesh.json'],inventory_only=True))
            return

        def matrix_copy(matrix):
            c=csr_matrix(matrix).copy();c.eliminate_zeros();return c
        reference={name:matrix_copy(ns[name].mat) for name in ['B_uv_2','B_vp','B_uq']}
        reference['Rhs_u_old']=ns['Rhs_u_old'].vec.FV().NumPy().copy()
        reference['interface']=ns['interface_matrix'].copy()
        rule_ref=ns['interface_rule']
        bulk=[ns['Matuv_old'],ns['B_uv_2'].mat,ns['B_vp'].mat,ns['B_uq'].mat,
              ns['B_Ctrial_q'].mat,ns['B_Ctest_p'].mat]
        reference['merge']=matrix_copy(combine_interface_and_bulk(reference['interface'],bulk,offsets=ns['volume'].offsets))
        norms={k:float(np.linalg.norm(v.data if hasattr(v,'tocsr') else v)) for k,v in reference.items()}
        velocity=ns['U_n'].vec.FV().NumPy()
        geometry=lambda:ns['sphere_overlay'].quadrature(ns['CoordsInt'][ns['inner_face_vertices']])
        interface=lambda:assemble_spherical_interface(rule_ref,ns['incoe_matrix'],ns['outcoe_matrix'],
            ns['V_dof_int'],ns['V_dof_out'],ns['p_dof_int'],ns['p_dof_out'],velocity,
            ns['r'],ns['mu'],a.h,ns['all_dof'],ns['Basisfunc_value'],penalty=10,backend='cpp')
        order=list(np.random.default_rng(812).permutation(a.threads))
        if 1 not in order:raise ValueError('One-core reference is required')
        order.remove(1);order.insert(0,1)
        records=[]
        for t_ in order:
            t=int(t_);pin(cpus[:t]);ng.SetNumThreads(t)
            os.environ['FSI_NATIVE_THREADS']=str(t)
            timings={};errors={}
            print('BEGIN cores='+str(t),flush=True)
            with ng.TaskManager():
                # The driver has already initialized all sparse graphs. Warm the
                # active task pool with the inexpensive old-state vector form.
                ns['mesh_ALL'].SetDeformation(ns['deform_old']);ns['Rhs_u_old'].Assemble()
                _,timings['Rhs_u_old']=samples(ns['Rhs_u_old'].Assemble,a.repeats)
                value=ns['Rhs_u_old'].vec.FV().NumPy()
                errors['Rhs_u_old']=float(np.linalg.norm(value-reference['Rhs_u_old'])/max(norms['Rhs_u_old'],1e-30))
                ns['mesh_ALL'].SetDeformation(ns['deform_new'])
                for name in ['Rhs_F','B_uv_2','B_vp','B_uq']:
                    n=a.source_repeats if name=='Rhs_F' else a.repeats
                    _,timings[name]=samples(ns[name].Assemble,n)
                    value=ns[name].vec.FV().NumPy() if name=='Rhs_F' else matrix_copy(ns[name].mat)
                    if name not in reference:
                        reference[name]=value.copy();norms[name]=float(np.linalg.norm(value))
                    difference=value-reference[name]
                    errors[name]=float(np.linalg.norm(difference.data if hasattr(difference,'tocsr') else difference)/max(norms[name],1e-30))
                    print('TIMING cores={} {} {:.6f}s'.format(t,name,timings[name]['median_seconds']),flush=True)
                bulk=[ns['Matuv_old'],ns['B_uv_2'].mat,ns['B_vp'].mat,ns['B_uq'].mat,
                      ns['B_Ctrial_q'].mat,ns['B_Ctest_p'].mat]
                q,timings['geometry']=samples(geometry,a.repeats)
                for field in ['points','weights','inner_faces','outer_faces','patch_offsets']:
                    assert np.array_equal(getattr(q,field),getattr(rule_ref,field)),field
                value,timings['interface']=samples(interface,a.repeats)
                errors['interface']=float(np.linalg.norm((value-reference['interface']).data)/max(norms['interface'],1e-30))
                value,timings['merge']=samples(lambda:combine_interface_and_bulk(reference['interface'],bulk,offsets=ns['volume'].offsets),a.repeats)
                errors['merge']=float(np.linalg.norm((matrix_copy(value)-reference['merge']).data)/max(norms['merge'],1e-30))
            assert max(errors.values())<1e-11,errors
            row=dict(threads=t,cpus=cpus[:t],timings=timings,relative_differences=errors,
                     peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            records.append(row);publish(output,'scaling.json',records)
            publish(output,'status.json',dict(status='running',completed_threads=[x['threads'] for x in records]))
            print('DONE cores='+str(t)+' max_error='+str(max(errors.values())),flush=True)
        publish(output,'status.json',dict(status='complete',completed=datetime.now(timezone.utc).isoformat(),
            completed_threads=[x['threads'] for x in records],outputs=['metadata.json','mesh.json','scaling.json']))
    except Exception as error:
        publish(output,'status.json',dict(status='failed',error=repr(error)))
        raise


if __name__=='__main__':main()
