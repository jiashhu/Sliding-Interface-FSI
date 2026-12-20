"""Example 3 temporal study. Generate one mesh for all six steps."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
import numpy as np
from support import begin,publish,publish_npz
from support import physical_cpus,pin

from pressure_support_mesh import split_boundary_only_cells

def geometry(h,out):
 import ngsolve as ng
 from netgen.csg import CSGeometry,OrthoBrick,Pnt
 from netgen.read_gmsh import ReadGmsh
 import mesh_functions as constructors
 ns=vars(constructors)
 source=ROOT.parent/'RO2.msh';solid=ng.Mesh(ReadGmsh(str(source)))
 # Generate the cube boundary directly.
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
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--h',type=float,default=.007);p.add_argument('--mode',choices=['mesh'],default='mesh');a=p.parse_args()
 cpus=physical_cpus()[:16];pin(cpus);np.random.seed(812)
 out=begin(a.output,dict(mode=a.mode,h=a.h,threads=16,physical_cpus=cpus,dt=.025,mu=.01,rho_f=1,rho_s=10000,penalty=0,phase_steps=[80,80]))
 try:
  import ngsolve as ng
  ng.SetNumThreads(16)
  with ng.TaskManager():info=geometry(a.h,out)
  publish(out,'status.json',dict(status='complete',outputs=['metadata.json','mesh.json','combined.vol','inner.vol','outer.vol','solid_surface.vol','inner_indices.npy']))
 except Exception as e:publish(out,'status.json',dict(status='failed',error=repr(e)));raise
if __name__=='__main__':main()
