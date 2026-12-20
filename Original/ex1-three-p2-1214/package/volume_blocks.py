"""Compact volume assembly, preserving [uI,uO,pI,pO,C] global ordering.

The full space remains the home of boundary values, states and direct solves.
FSI_VOLUME_BACKEND=reference retains the original monolithic forms for paired
same-mesh checks. No physical parameters, quadrature or time scheme change.
"""
import os
import numpy as np
from ngsolve import BilinearForm, LinearForm, BaseVector, InnerProduct, grad, div, dx


class PaddedRHS:
    def __init__(self,size,parts):
        self.parts=parts
        self.vec=BaseVector(np.zeros(size))
    def Assemble(self):
        target=self.vec.FV().NumPy();target[:]=0
        for offset,form in self.parts:
            form.Assemble()
            values=form.vec.FV().NumPy()
            target[offset:offset+len(values)]+=values
        return self


class VolumeForms:
    def __init__(self,full,V,Q,C,U,w,tau,mu,f,g,h,backend=None):
        self.backend=backend or os.environ.get('FSI_VOLUME_BACKEND','blocks')
        self.nv=V.ndof;self.nq=Q.ndof;self.size=full.ndof
        has_mean = C is not None
        if self.size!=self.nv+self.nq+int(has_mean) or (has_mean and C.ndof!=1):
            raise ValueError('Expected velocity, pressure and optional scalar pressure mean')
        if self.backend=='reference':
            if not has_mean:
                raise ValueError('The legacy monolithic open-boundary path is in its driver')
            uI,uO,pI,pO,c=full.TrialFunction()
            vI,vO,qI,qO,d=full.TestFunction()
            mass=BilinearForm(full);momentum=BilinearForm(full)
            gradient=BilinearForm(full);divergence=BilinearForm(full)
            mean_column=BilinearForm(full);mean_row=BilinearForm(full)
            old_rhs=LinearForm(full);source_rhs=LinearForm(full)
            source_rhs+=(InnerProduct(f,vI)+InnerProduct(f,vO)+g*qI+g*qO+h*d)*dx(bonus_intorder=3)
            self.offsets=[(0,0)]*6
        elif self.backend=='blocks':
            uI,uO=V.TrialFunction();vI,vO=V.TestFunction()
            pI,pO=Q.TrialFunction();qI,qO=Q.TestFunction()
            mass=BilinearForm(V);momentum=BilinearForm(V)
            gradient=BilinearForm(Q,V);divergence=BilinearForm(V,Q)
            old_v=LinearForm(V)
            source_v=LinearForm(V);source_q=LinearForm(Q)
            source_v+=(InnerProduct(f,vI)+InnerProduct(f,vO))*dx(bonus_intorder=6)
            source_q+=(g*qI+g*qO)*dx(bonus_intorder=3)
            parts=[(0,source_v),(self.nv,source_q)]
            self.offsets=[(0,0),(0,0),(0,self.nv),(self.nv,0)]
            mean_column=mean_row=None
            if has_mean:
                c=C.TrialFunction();d=C.TestFunction()
                mean_column=BilinearForm(C,Q);mean_row=BilinearForm(Q,C)
                source_c=LinearForm(C)
                source_c+=h*d*dx(bonus_intorder=3)
                parts.append((self.nv+self.nq,source_c))
                self.offsets.extend([(self.nv,self.nv+self.nq),(self.nv+self.nq,self.nv)])
            source_rhs=PaddedRHS(self.size,parts)
            old_rhs=old_v
        else:raise ValueError('FSI_VOLUME_BACKEND must be blocks or reference')
        if has_mean:
            mean_column+=(c*qI+c*qO)*dx(bonus_intorder=3)
            mean_row+=(-d*pI-d*pO)*dx(bonus_intorder=3)
        mass+=1/(2*tau)*InnerProduct(uI,vI)*dx(bonus_intorder=3)
        momentum+=1/(2*tau)*InnerProduct(uI,vI)*dx(bonus_intorder=3)
        momentum+=.5*mu*(InnerProduct(grad(uI)+grad(uI).trans,grad(vI)+grad(vI).trans)
                         +InnerProduct(grad(uO)+grad(uO).trans,grad(vO)+grad(vO).trans))*dx(bonus_intorder=3)
        momentum+=.5*(InnerProduct(grad(uI)*(U.components[0]-w),vI)
                      -InnerProduct(grad(vI)*(U.components[0]-w),uI)
                      +InnerProduct(grad(uO)*U.components[1],vO)
                      -InnerProduct(grad(vO)*U.components[1],uO))*dx(bonus_intorder=3)
        momentum+=1/tau*InnerProduct(uO,vO)*dx(bonus_intorder=3)
        old_rhs+=1/tau*(InnerProduct(U.components[0],vI)+InnerProduct(U.components[1],vO))*dx(bonus_intorder=3)
        divergence+=(div(uI)*qI+div(uO)*qO)*dx(bonus_intorder=3)
        gradient+=(-div(vI)*pI-div(vO)*pO)*dx(bonus_intorder=3)
        if self.backend=='blocks':old_rhs=PaddedRHS(self.size,[(0,old_rhs)])
        self.mass=mass;self.momentum=momentum;self.gradient=gradient;self.divergence=divergence
        self.mean_column=mean_column;self.mean_row=mean_row
        self.old_rhs=old_rhs;self.source_rhs=source_rhs

    def velocity_mass_product(self,matrix,vector):
        # stage2's angular-velocity couplings use this same invariant mass.
        argument=BaseVector(vector.FV().NumPy()[:self.nv]) if self.backend=='blocks' else vector
        product=BaseVector(matrix*argument)
        return product.FV().NumPy()[:self.nv].copy()
