"""Run only on the selected server. Retain both traces on separate mesh copies."""
from pathlib import Path
import os, json, sys, hashlib
import ngsolve as ng
import netgen.meshing as nm
from netgen.read_gmsh import ReadGmsh
from pressure_support_mesh import split_boundary_only_cells
from collections import Counter

src = Path(__file__).resolve().parent
case = int(os.environ['PAPER_CASE'])
assert case in (2,4)
n = int(os.environ['FSI_NUM_THREADS'])
ng.SetNumThreads(n)
h, ri, half, name, tag = ((.0024,.045,.02,'RO1.msh',1) if case==2
                         else (.008,.11,.16,'ship2.msh',3))
file=src/f'PaperEX{tag}.py'
legacy=file.read_text()
# Import the mesh constructors alone, without the old integration or solver.
header=legacy[legacy.index('from ngsolve import *'):legacy.index('from cylindrical_interface import')].replace('from ngsolve.webgui import Draw','def Draw(*a,**kw): pass')
functions=legacy[legacy.index('def Search_BND'):legacy.index('def Pos_Transformer')]
ns={}
exec(compile('import netgen\n'+header+functions,str(file),'exec'),ns)
mesh_ro=ng.Mesh(ReadGmsh(str(src/name)))
print('Generating',case,h,ng.__version__,flush=True)
mi=ns['RotatoInCylinder3'](msize=h, mesh_ro=mesh_ro)
mo=ns['CylinderInCylinder3'](msize=h, r_circ_in=ri+2*h)
_,inner,outer,sectors,tri,layers,_,_=ns['MeshCouple3'](mi,mo,h,r_in_cylinder=ri,h_in_cylinder=2*half)
print('subdomains',inner.ne,outer.ne,'interface',sectors,layers,flush=True)
M=nm.Mesh(dim=3)
maps={'InRO':'RO','InCY':'slide_i','InDISC':'IDISC','OutDISC':'ODISC',
      'InZmin':'IZmin','InZmax':'IZmax','OutZmin':'OZmin','OutZmax':'OZmax',
      'OutOCY':'CY','OutICY':'slide_o'}
repairs=[]
for side,sub,dbc in [('mat_int',inner,'InRO|InDISC' if case==2 else 'InRO|InZmin'),
                    ('mat_ext',outer,'OutOCY|OutDISC' if case==2 else 'OutOCY|OutZmin')]:
    sub,nsplit=split_boundary_only_cells(sub,dbc)
    repairs.append(nsplit)
    bulk=M.AddRegion(side,dim=3)
    ids={k:M.AddRegion(maps[k],dim=2) for k in dict.fromkeys(sub.GetBoundaries())}
    pts=[M.Add(nm.MeshPoint(nm.Pnt(*v.point))) for v in sub.vertices]
    for el in sub.Elements(ng.VOL):
        M.Add(nm.Element3D(bulk,[pts[v.nr] for v in el.vertices]))
    for el in sub.Elements(ng.BND):
        M.Add(nm.Element2D(ids[el.mat],[pts[v.nr] for v in el.vertices]))
mesh=ng.Mesh(M)
counts=Counter(e.mat for e in mesh.Elements(ng.BND))
assert counts['slide_i']==counts['slide_o']==2*sectors*layers and counts['RO'] and counts['CY']
M.Save('reference.vol')
loaded=ng.Mesh('reference.vol')
assert loaded.ne==mesh.ne and Counter(e.mat for e in loaded.Elements(ng.BND))==counts
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
meta=dict(case=case,h=h,radius=ri+h,height=2*half,sectors=sectors,layers=layers,
          tetrahedra=mesh.ne,nv=mesh.nv,split=repairs,boundaries=counts,sha=sha('reference.vol'),
          source=sha(file),blade=sha(src/name),ngsolve=ng.__version__)
print(meta,flush=True)
Path('mesh.tmp').write_text(json.dumps(meta,indent=2))
Path('mesh.tmp').replace('mesh.json')
