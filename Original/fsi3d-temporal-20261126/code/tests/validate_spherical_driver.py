"""Paired native/reference operators and solves on the actual EX0 3D driver.

Both paths see the same mesh and preceding state. The native solution advances
the driver. Reference solves independently check each native update, including
the boundary lift. This is a two-step consistency test, not a convergence study.
"""
import argparse
import ast
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'package'))
from benchmark_overlay_pipeline import begin, publish,publish_npz


class SmallRun(ast.NodeTransformer):
    def __init__(self,h):self.h=h
    def visit_ImportFrom(self,node):
        if node.module=='ngsolve.webgui':return None
        return node
    def visit_Assign(self,node):
        if any(isinstance(t,ast.Name) and t.id in ['savefunc_obj1','savefunc_obj2'] for t in node.targets):
            return None
        if len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            values={'h':self.h,'T':.02,'Ntset':2,'pvdsave':False}
            name=node.targets[0].id
            if name in values:node.value=ast.Constant(values[name])
        return self.generic_visit(node)
    def visit_Expr(self,node):
        if isinstance(node.value,ast.Call):
            call=node.value
            if isinstance(call.func,ast.Name):
                if call.func.id=='Draw':return None
                if call.func.id=='SetNumThreads':call.args=[ast.Constant(2)]
            if isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Name):
                if call.func.value.id=='np' and call.func.attr=='save':return None
        return self.generic_visit(node)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--h',type=float,default=.015)
    a=p.parse_args()
    if a.h<.008:p.error('This validation is intentionally small')
    output=begin(a.output,dict(h=a.h,T=.02,steps=2,ngsolve_threads=2,
                              comparison='same mesh and previous state at each step'))
    try:
        import ngsolve
        import spherical_overlay as geometry
        import spherical_interface_assembly as assembly
        import performance
        from block_solver import csr_matrix,ReusedLUGMRES
        publish(output,'dependencies.json',dict(ngsolve=ngsolve.__version__))
        path=ROOT/'EX0/SI/New2_Conv_EulerSPH1.py'
        tree=ast.fix_missing_locations(SmallRun(a.h).visit(ast.parse(path.read_text())))
        ns={'__file__':str(path),'__name__':'__spherical_validation__'}
        context={};records=[]
        old_geometry=geometry.SphereOverlay.quadrature
        old_assembly=assembly.assemble_spherical_interface
        old_merge=performance.combine_interface_and_bulk
        old_solve=performance.LinearSolverContext.solve
        def quadrature(self,triangles):
            row={};context.clear();context['row']=row
            previous=self.backend
            try:
                self.backend='python';start=perf_counter();ref=old_geometry(self,triangles)
                row['geometry_python_seconds']=perf_counter()-start
                self.backend='cpp';start=perf_counter();q=old_geometry(self,triangles)
                row['geometry_cpp_seconds']=perf_counter()-start
            finally:self.backend=previous
            context['reference_rule']=ref
            row.update(patches=q.patch_count,quadrature_points=len(q.weights),
                       area_relative_error=float(abs(q.weights.sum()-4*np.pi*self.radius**2)/(4*np.pi*self.radius**2)))
            return q
        def assemble(*args,**kwargs):
            row=context['row'];kw=dict(kwargs)
            kw['backend']='python';reference_args=(context['reference_rule'],)+args[1:]
            start=perf_counter();ref=old_assembly(*reference_args,**kw)
            row['assembly_python_seconds']=perf_counter()-start
            kw['backend']='cpp';start=perf_counter();matrix=old_assembly(*args,**kw)
            row['assembly_cpp_seconds']=perf_counter()-start
            row['interface_relative_matrix_difference']=float(np.linalg.norm((matrix-ref).data)/np.linalg.norm(ref.data))
            context['reference_interface']=ref
            return matrix
        def merge(interface,matrices,**kwargs):
            context['reference_matrix']=old_merge(context['reference_interface'],matrices,**kwargs)
            start=perf_counter();matrix=old_merge(interface,matrices,**kwargs)
            context['row']['merge_cpp_seconds']=perf_counter()-start
            ref=csr_matrix(context['reference_matrix']);actual=csr_matrix(matrix)
            context['row']['full_relative_matrix_difference']=float(np.linalg.norm((actual-ref).data)/np.linalg.norm(ref.data))
            return matrix
        def solve(self,matrix,rhs,freedofs,initial=None):
            result=old_solve(self,matrix,rhs,freedofs,initial)
            reference=context['reference_matrix'];g=ns['gfu'].vec
            rhs_ref=np.asarray(rhs)+ngsolve.BaseVector(matrix*g).FV().NumPy()-ngsolve.BaseVector(reference*g).FV().NumPy()
            solver=ReusedLUGMRES(rtol=1e-9,max_reuse=1,inverse=self.solver.inverse)
            ref=solver.solve(reference,rhs_ref,freedofs)
            lift=g.FV().NumPy()
            row=context['row'];row.update(step=int(ns['step']),time=float(ns['t_old']),
                dofs=len(result),relative_solution_difference=float(np.linalg.norm(result-ref)/max(np.linalg.norm(ref+lift),1e-30)),
                native_solver=self.stats[-1],reference_solver=solver.stats[-1])
            assert row['interface_relative_matrix_difference']<1e-10,row
            assert row['full_relative_matrix_difference']<1e-11,row
            assert row['relative_solution_difference']<1e-7,row
            assert row['area_relative_error']<1e-9,row
            records.append(row.copy());publish(output,'steps.json',records)
            print('CONSISTENCY '+str(row),flush=True)
            return result
        with patch.object(geometry.SphereOverlay,'quadrature',quadrature), \
             patch.object(assembly,'assemble_spherical_interface',assemble), \
             patch.object(performance,'combine_interface_and_bulk',merge), \
             patch.object(performance.LinearSolverContext,'solve',solve):
            exec(compile(tree,str(path),'exec'),ns)
        assert int(ns['step'])==2 and abs(float(ns['t_old'])-.02)<1e-14
        publish_npz(output,'final_solution.npz',solution=ns['num'].vec.FV().NumPy(),
                            time=float(ns['t_old']))
        publish(output,'status.json',dict(status='complete',completed=datetime.now(timezone.utc).isoformat(),
                steps=2,final_time=.02,outputs=['metadata.json','dependencies.json','steps.json','final_solution.npz']))
    except Exception as error:
        publish(output,'status.json',dict(status='failed',error=repr(error)))
        raise


if __name__=='__main__':main()
