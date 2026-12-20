"""Paper Example3 geometry, mesh selection and two-stage execution on ws3."""
import argparse,ast,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'package'),str(ROOT/'tests')]
import numpy as np
from benchmark_overlay_pipeline import begin,publish,publish_npz
from benchmark_assembly_scaling import physical_cpus,pin

class NoDraw(ast.NodeTransformer):
 def visit_ImportFrom(self,node):
  return None if node.module in ["ngsolve.webgui","netgen.webgui"] else node
 def visit_Expr(self,node):
  if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='Draw':return None
  return self.generic_visit(node)

def split_boundary_only_cells(mesh, dirichlet):
    """Split all-Dirichlet tetrahedra at their barycentres, preserving faces."""
    import ngsolve as ng
    from netgen.meshing import Element2D, Element3D, FaceDescriptor, Mesh, MeshPoint, Pnt

    space = ng.H1(mesh, order=2, dirichlet=dirichlet)
    free = space.FreeDofs()
    cells = list(space.Elements(ng.VOL))
    split = {cell.nr for cell in cells if not any(d >= 0 and free[d] for d in cell.dofs)}
    if not split:
        return mesh, 0

    result = Mesh(dim=3)
    labels = list(dict.fromkeys(mesh.GetBoundaries()))
    descriptors = {}
    for i, label in enumerate(labels, 1):
        descriptors[label] = result.Add(FaceDescriptor(bc=i, domin=1, domout=0, surfnr=i))
        result.SetBCName(i-1, label)
    xyz = np.array([v.point for v in mesh.vertices])
    points = [result.Add(MeshPoint(Pnt(*point))) for point in xyz]
    for face in mesh.Elements(ng.BND):
        result.Add(Element2D(descriptors[face.mat], [points[v.nr] for v in face.vertices]))
    for cell in cells:
        vertices = [v.nr for v in cell.vertices]
        corners = [points[v] for v in vertices]
        if cell.nr not in split:
            result.Add(Element3D(1, corners))
            continue
        center = result.Add(MeshPoint(Pnt(*xyz[vertices].mean(axis=0))))
        for i in range(4):
            child = corners.copy()
            child[i] = center
            result.Add(Element3D(1, child))
    return ng.Mesh(result), len(split)


def geometry(h,out):
 import ngsolve as ng
 from netgen.csg import CSGeometry,OrthoBrick,Pnt
 from netgen.read_gmsh import ReadGmsh
 path=ROOT/'EX2/PaperEX2.py';tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
 ns={'__file__':str(path)};exec(compile(ast.fix_missing_locations(NoDraw().visit(ast.Module(body=nodes,type_ignores=[]))),str(path),'exec'),ns)
 source=ROOT/'inputs/paper_ex2/RO2.msh';solid=ng.Mesh(ReadGmsh(str(source)))
 # The source ex3.msh is absent. Rebuild its specified exact cube boundary.
 cube=OrthoBrick(Pnt(-.15,-.15,-.15),Pnt(.15,.15,.15));g=CSGeometry();g.Add(cube);outer=ng.Mesh(g.GenerateMesh(maxh=h))
 # Face names are assigned from their coordinate planes, not assumed ordering.
 points=np.array([v.point for v in outer.vertices])
 names={}
 for face in outer.Elements(ng.BND):
  pp=points[[v.nr for v in face.vertices]];name=None
  for k,axis in enumerate('xyz'):
   if np.max(np.abs(pp[:,k]+.15))<1e-10:name=axis+'min'
   if np.max(np.abs(pp[:,k]-.15))<1e-10:name=axis+'max'
  if name is None:raise ValueError('Non-cubic outer face')
  assert face.index not in names or names[face.index]==name
  names[face.index]=name
 for i,name in names.items():outer.ngmesh.SetBCName(i,name)
 inner,count=ns['RotatoInSphere'](h,solid)
 exterior=ns['SphereInCube'](inner,outer)
 inner,inner_splits=split_boundary_only_cells(inner,'rotator')
 exterior,outer_splits=split_boundary_only_cells(exterior,'xmin|xmax|ymin|ymax|zmin|zmax')
 combined,indices=ns['MeshCouple'](inner,exterior,count)
 V=[ng.Compress(ng.VectorH1(combined,definedon='mat_int',order=2,dirichlet='rotator')),ng.Compress(ng.VectorH1(combined,definedon='mat_ext',order=2,dirichlet='xmin|xmax|ymin|ymax|zmin|zmax'))]
 Q=[ng.Compress(ng.H1(combined,definedon=x,order=1)) for x in ['mat_int','mat_ext']]
 dofs=sum(v.ndof for v in V+Q)+1
 volumes={m:float(ng.Integrate(ng.CF(1),combined,definedon=combined.Materials(m))) for m in ['mat_int','mat_ext']}
 info=dict(h=h,dofs=dofs,free_velocity_dofs=sum(sum(v.FreeDofs()) for v in V),tetrahedra=combined.ne,vertices=combined.nv,sphere_vertices=count,boundary_only_cells_split=[inner_splits,outer_splits],volumes=volumes,solid_input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),cube_bounds=[-.15,.15],sphere_radius=.12)
 publish(out,'mesh.json',info)
 for name,mesh in [('inner',inner),('outer',exterior),('combined',combined),('solid_surface',solid)]:mesh.ngmesh.Save(str(out/(name+'.vol')))
 np.save(out/'inner_indices.npy',np.array(indices,dtype=int),allow_pickle=False)
 print(json.dumps(info),flush=True)
 return info

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--h',type=float,default=.012);p.add_argument('--mode',choices=['mesh'],default='mesh');a=p.parse_args()
 cpus=physical_cpus()[:16];pin(cpus);np.random.seed(812)
 out=begin(a.output,dict(mode=a.mode,h=a.h,threads=16,physical_cpus=cpus,dt=.025,mu=.01,rho_f=1,rho_s=10000,penalty=0,phase_steps=[80,80]))
 try:
  import ngsolve as ng
  ng.SetNumThreads(16)
  with ng.TaskManager():info=geometry(a.h,out)
  publish(out,'status.json',dict(status='complete',outputs=['metadata.json','mesh.json','combined.vol','inner.vol','outer.vol','solid_surface.vol','inner_indices.npy']))
 except Exception as e:publish(out,'status.json',dict(status='failed',error=repr(e)));raise
if __name__=='__main__':main()
