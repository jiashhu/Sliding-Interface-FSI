"""Common overlay and trace assembly for the quadratic interface drivers."""
import numpy as np
from time import perf_counter
from trace_mesh import InterfaceTrace
from cylindrical_interface import CappedCylinderAssembly
from spherical_overlay import SphereOverlay
from native_interface import NativeInterfacePlan

class Surface:
    def __init__(self, mesh, V, P, geometry, config, *, check_coverage=True):
        radius, labels = config.radius, config.labels
        sphere, embedded, half = config.sphere, config.embedded, config.half
        self.radius, self.sphere = radius, sphere
        self.check_coverage = check_coverage
        self.geo=geometry
        self.inner,self.outer=[InterfaceTrace(mesh,V,P,V.ndof,names) for names in labels]
        side,caps,co=self.outer.geometry(geometry.xyz)
        self.co=geometry.coefficients(self.outer,co,np.eye(3))
        for trace in (self.inner,self.outer):
            a,b,_=trace.geometry(geometry.xyz)
            assert np.allclose(np.linalg.norm(a[:,:,:(3 if sphere else 2)],axis=2),radius,rtol=0,atol=1.e-10)
            if not sphere:
                assert np.allclose([a[:,:,2].min(),a[:,:,2].max()],[-half,half],rtol=0,atol=1.e-10)
                assert bool(b)==embedded
        if sphere:
            self.overlay=SphereOverlay(side,radius,quadrature_order=7,backend='cpp')
            self.plan=NativeInterfacePlan()
            self.area=4*np.pi*radius**2
        else:
            self.coupling=CappedCylinderAssembly(side,radius,(-half,half),caps,order=6)
            self.area=4*np.pi*radius*half+(2*np.pi*radius**2 if embedded else 0)
    def assemble(self,rot,u,mu,h,total,threads):
        radius, sphere = self.radius, self.sphere
        t0=perf_counter()
        i,o=self.inner,self.outer
        side,caps,ci=i.geometry(self.geo.xyz@rot.T)
        ci=self.geo.coefficients(i,ci,rot)
        args=(ci,self.co,i.velocity_dofs,o.velocity_dofs,i.pressure_dofs,o.pressure_dofs,u)
        if sphere:
            q=self.overlay.quadrature(side)
            A=self.plan.assemble(q,*args,radius,mu,h,total,penalty=0.,normals=q.points/radius,threads=threads)
        else:
            A,q=self.coupling.assemble(side,caps,*args,mu,h,total,penalty=0.,threads=threads)
        A.fsi_assembly_stats['interface_seconds']=perf_counter()-t0
        self.nodes=len(q.weights)
        if self.check_coverage:
            assert np.all(q.weights>0) and np.isfinite(q.weights).all()
            assert len(np.unique(q.inner_faces))==len(i.groups[0]) and len(np.unique(q.outer_faces))==len(o.groups[0])
        err=abs(q.weights.sum()/self.area-1)
        assert err<5.e-8,err
        return A,err
