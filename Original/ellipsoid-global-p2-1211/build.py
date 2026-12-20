"""Two independent CAD mother meshes, globally refined red tetrahedra."""
import csv, itertools, json, math
from pathlib import Path
import ngsolve as ng
import numpy as np
import netgen.meshing as nm
from netgen.csg import CSGeometry, Sphere, Ellipsoid, Cylinder, Plane, Pnt, Vec
from mesh_audit import audit
from standard_p2.geometry import QuadraticGeometry

def mother(size, wall, curvature):
    origin=Pnt(0,0,0); height=math.sqrt(3)
    body=Ellipsoid(origin,Vec(1,0,0),Vec(0,.75,0),Vec(0,0,.5)).bc('body')
    can=(Cylinder(origin,Pnt(0,0,1),2).bc('wall')*
         Plane(Pnt(0,0,height),Vec(0,0,1)).bc('wall')*
         Plane(Pnt(0,0,-height),Vec(0,0,-1)).bc('wall'))
    domains=[]
    for material,side in [('mat_int','slide_i'),('mat_ext','slide_o')]:
        sphere=Sphere(origin,1.5).bc(side)
        geo=CSGeometry()
        geo.Add(sphere-body if material=='mat_int' else can-sphere)
        if material=='mat_int':
            for j in range(32):
                z=(j+.5)/16-1
                phi=j*np.pi*(3-np.sqrt(5))
                d=np.array([np.cos(phi)*np.sqrt(1-z*z),np.sin(phi)*np.sqrt(1-z*z),z])
                geo.RestrictH(Pnt(*(d*(np.array([1.,.75,.5])+.12))),wall)
        mesh=geo.GenerateMesh(maxh=size,curvaturesafety=curvature)
        domains.append((geo,mesh,material,side))
    return domains

def save(domains,path):
    m=nm.Mesh(dim=3)
    for geo,mesh,material,side in domains:
        sub=ng.Mesh(mesh)
        points=[m.Add(nm.MeshPoint(nm.Pnt(*v.point))) for v in sub.vertices]
        region=m.AddRegion(material,dim=3)
        for el in sub.Elements(ng.VOL):
            m.Add(nm.Element3D(region,[points[v.nr] for v in el.vertices]))
        labels={k:m.AddRegion(k,dim=2) for k in (side,'body' if material=='mat_int' else 'wall')}
        for el in sub.Elements(ng.BND):
            m.Add(nm.Element2D(labels[el.mat],[points[v.nr] for v in el.vertices]))
    m.Save(str(path))

def measure(path):
    mesh=ng.Mesh(str(path)); coords=np.array([p.point for p in mesh.vertices])
    tet=list(mesh.Elements(ng.VOL)); cells=np.array([[v.nr for v in e.vertices] for e in tet])
    inner=np.array([e.mat=='mat_int' for e in tet])
    bd=list(mesh.Elements(ng.BND))
    slide={v.nr for e in bd if e.mat.startswith('slide_') for v in e.vertices}
    near=np.isin(cells,list(slide)).any(axis=1)
    diameter=np.max([np.linalg.norm(coords[cells[:,a]]-coords[cells[:,b]],axis=1) for a,b in itertools.combinations(range(4),2)],axis=0)
    q=audit(path); g=QuadraticGeometry(mesh)
    q.update(h_vol=(g.volume/mesh.ne)**(1/3),jacobian_lower=g.lower)
    for label,mask in [('inner',inner),('outer',~inner),('sliding',near),('other',~near)]:
        q[label+'_diam']=float(np.median(diameter[mask]))
        q[label+'_count']=int(mask.sum())
    return q

def build():
    folder=Path('meshes');folder.mkdir(exist_ok=True)
    # Probe CAD meshes directly because maxh is not a measured diameter.
    rows={}; selected={}
    for family,levels in [('A',[1,3,5]),('B',[2,4])]:
        goal=.33 if family=='A' else rows[1]['h_vol']/math.sqrt(2)
        probe=Path('candidate.vol')
        candidates=[]
        scales=([1.02,.98,1.06,.94,1.10,.90,1.14,.86,.81] if family=='A'
                else [.67,.71,.75,.79,.63,.82,.60,.85])
        for scale in scales:
            params=(.85*scale,.31*scale,1.05/scale)
            dom=mother(*params);save(dom,probe)
            try:q=measure(probe)
            except ValueError as exc:
                print('invalid mother',family,params,exc,flush=True)
                continue
            h=q['h_vol'];print('probe',family,params,h,q['jacobian_lower'],flush=True)
            candidates.append((abs(math.log(h/goal)),dom,params))
        for _,dom,params in sorted(candidates,key=lambda item:item[0]):
            trial={}
            try:
                for depth,l in enumerate(levels):
                    if depth:
                        for _,mesh,_,_ in dom:mesh.Refine()
                    path=folder/f'L{l}.vol';save(dom,path);q=measure(path)
                    q.update(level=l,family=family,maxh=params[0]/(2**depth))
                    if depth:
                        prev=trial[levels[depth-1]]
                        for k in ['inner_count','outer_count','elements']:
                            assert q[k]==8*prev[k],(k,q[k],prev[k])
                        for k in ['body_faces','slide_i_faces','slide_o_faces']:
                            assert q[k]==4*prev[k],(k,q[k],prev[k])
                    trial[l]=q
            except ValueError as exc:
                print('rejected hierarchy',family,params,exc,flush=True)
                continue
            rows.update(trial);selected[family]=params
            for l,q in trial.items():
                print('selected',l,q['elements'],q['h_vol'],q['jacobian_lower'],flush=True)
            break
        else:raise ValueError(f'No certified hierarchy in {family}')
    assert all(rows[i]['h_vol']>rows[i+1]['h_vol'] for i in range(1,5))
    (folder/'levels.json').write_text(json.dumps({l:{k:r[k] for k in ('maxh','ndof','elements','h_vol','mesh_sha256')} for l,r in rows.items()},indent=2))
    with open('regions.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[1]));w.writeheader();w.writerows(rows[i] for i in range(1,6))
    Path('mothers.json').write_text(json.dumps(selected,indent=2))
if __name__=='__main__':build()
