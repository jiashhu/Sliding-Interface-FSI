"""Unchanged P2 operator, exact coupled P1 Galerkin coarse space, native patch SGS."""
from time import perf_counter
import os
import numpy as np
from scipy import sparse
from block_solver import csr_matrix
from solver_threads import direct_threads

def native_matrix(matrix, builder=None, threads=16):
 import os
 if os.environ.get("FSI_P1_MATRIX_BACKEND","csr")=="csr":
  from build_native_p1 import load
  c=matrix.tocsr(copy=False)
  if c.shape[0]!=c.shape[1]:raise ValueError("Square CSR required")
  if not c.has_canonical_format:
   c=c.copy();c.sum_duplicates();c.sort_indices()
  if c.indices.size and (c.indices.min()<0 or c.indices.max()>np.iinfo(np.int32).max):raise ValueError("CSR index overflow")
  return (builder or load().CSRBuilder()).build(np.ascontiguousarray(c.indptr,dtype=np.int64),np.ascontiguousarray(c.indices,dtype=np.int32),np.ascontiguousarray(c.data,dtype=float),c.shape[0],threads)
 from ngsolve import la
 c=matrix.tocoo();return la.SparseMatrixd.CreateFromCOO(c.row,c.col,c.data,*c.shape)

class P1Topology:
 def __init__(self,mesh,spaces):
  from ngsolve import NodeId,VERTEX,EDGE,GridFunction,CF,x,y,z
  self._mapping=None;self.mapping_hits=0;self._builders={}
  self.nu=sum(s.ndof for s in spaces);self.split=spaces[0].ndof
  self.groups=[];self.vertex_dofs=[];offset=0
  for space in spaces:
   for kind,nodes in [(VERTEX,mesh.vertices),(EDGE,mesh.edges)]:
    for node in nodes:
     dofs=sorted(set(offset+int(d) for d in space.GetDofNrs(NodeId(kind,node.nr)) if int(d)>=0))
     if dofs:
      self.groups.append(dofs)
      if kind==VERTEX:self.vertex_dofs.extend(dofs)
   offset+=space.ndof
  counts=np.bincount(np.concatenate(self.groups),minlength=self.nu)
  if len(counts)!=self.nu or not np.all(counts==1):raise ValueError('Only hierarchical vector P2 vertex/edge spaces supported')
  self.vertex_dofs=np.unique(self.vertex_dofs)
  # The coarse space consists of mapped reference P1 functions. On a curved
  # element physical coordinates themselves have a quadratic pullback.
  from ngsolve import VectorH1
  coarse_field=GridFunction(VectorH1(mesh,order=1))
  defects=[]
  for space in spaces:
   vertex=set(int(d) for node in mesh.vertices for d in space.GetDofNrs(NodeId(VERTEX,node.nr)) if int(d)>=0)
   high=np.array(sorted(set(range(space.ndof))-vertex),dtype=int);g=GridFunction(space)
   for field in [CF((1,2,3)),CF((x,y,z)),CF((y,z,x))]:
    coarse_field.Interpolate(field)
    g.Set(coarse_field);v=g.vec.FV().NumPy();defects.append(float(np.max(np.abs(v[high]))) if len(high) else 0.)
  self.affine_injection_defect=max(defects)
  if self.affine_injection_defect>1e-10:raise ValueError('P1 injection fails independent affine interpolation check')

 def restrict(self,indices):
  if self._mapping is not None and np.array_equal(indices,self._mapping[0]):
   self.mapping_hits+=1;return self._mapping[1]
  lookup=np.full(self.nu,-1,dtype=int);lookup[indices]=np.arange(len(indices))
  blocks=[];node_of=np.full(len(indices),-1,dtype=int)
  for group in self.groups:
   b=lookup[group];b=b[b>=0]
   if len(b):node_of[b]=len(blocks);blocks.append(b.tolist())
  low=lookup[self.vertex_dofs];low=np.sort(low[low>=0])
  if not len(low) or np.any(node_of<0):raise ValueError('Invalid free P1/patch partition')
  low.setflags(write=False);node_of.setflags(write=False)
  result=(low,tuple(tuple(b) for b in blocks),node_of)
  self._mapping=(np.array(indices,copy=True),result)
  return result

class NativeP1Velocity:
 def __init__(self,topology,a,indices,threads=16,max_neighbors=8,interface=True, smoothing_matrix=None, adjoint_of=None):
  from build_native_p1 import load
  from ngsolve import BitArray
  if threads < 1 or not 1<=max_neighbors<=32:raise ValueError('Native P1 requires a positive thread count and 1..32 patch neighbors')
  self.threads=threads;start=perf_counter();self.a=a.tocsr(copy=True);self.indices=indices.copy()
  self.interface_sweeps = int(os.environ.get("FSI_P1_INTERFACE_SWEEPS", "1"))
  if not 1 <= self.interface_sweeps <= 8:
   raise ValueError("FSI_P1_INTERFACE_SWEEPS must be in 1..8")
  self.adjoint = adjoint_of is not None
  self.symmetric_smoother = smoothing_matrix is None
  self.post_sweeps = int(os.environ["FSI_P1_POST_SWEEPS"]) if "FSI_P1_POST_SWEEPS" in os.environ else None
  if self.post_sweeps is not None and not 1 <= self.post_sweeps <= 8:
   raise ValueError("FSI_P1_POST_SWEEPS must be in 1..8")
  low,nodal,node_of=topology.restrict(indices);self.low=low
  split=int(np.searchsorted(indices,topology.split))
  smoother=self.a if smoothing_matrix is None else smoothing_matrix.tocsr()
  if smoother.shape!=self.a.shape:raise ValueError('Smoother and auxiliary dimensions differ')
  cross=smoother[:split,split:].tocoo()
  center=node_of[cross.row];other=node_of[cross.col+split]
  weights=sparse.coo_matrix((np.abs(cross.data),(center,other)),shape=(len(nodal),len(nodal))).tocsr()
  weights=weights+weights.T;weights.eliminate_zeros();patches=[];seen=set()
  if adjoint_of is not None:
   patches=adjoint_of.patches
  elif interface:
   for i in np.flatnonzero(np.diff(weights.indptr)):
    begin,end=weights.indptr[i:i+2];js=weights.indices[begin:end];vs=weights.data[begin:end]
    order=np.lexsort((js,-vs))[:max_neighbors];nodes=np.r_[i,js[order]]
    block=tuple(sorted(d for j in nodes for d in nodal[j]))
    if block not in seen:seen.add(block);patches.append(list(block))
  self.patches=patches
  self.matrix=self._convert(topology,"fine" if adjoint_of is None else "transpose",smoother,threads)
  if adjoint_of is None:
   self.coarse=self.a[low][:,low].tocsr()
   self.coarse_matrix=self._convert(topology,"coarse",self.coarse,threads)
  else:
   self.coarse=adjoint_of.coarse
   self.coarse_matrix=adjoint_of.coarse_matrix
  mapped_split=np.searchsorted(indices[low],topology.split)
  coupling=self.coarse[:mapped_split,mapped_split:]
  setup_matrix=perf_counter();self.graph_seconds=setup_matrix-start
  with direct_threads(threads):
   if adjoint_of is not None:
    self.coarse_inverse=adjoint_of.coarse_inverse
   elif smoothing_matrix is None:
    self.coarse_inverse=self.coarse_matrix.Inverse(BitArray([True]*len(low)))
   else:
    self.coarse_inverse=self.coarse_matrix.Inverse(BitArray([True]*len(low)),inverse='sparsecholesky')
  factor_done=perf_counter()
  self.native=load().NativeP1Cycle(self.matrix,self.coarse_inverse,low.tolist(),nodal,patches)
  self.stats=dict(backend='native-p1',levels=[len(indices),len(low)],p1_coarse_solver='ngsolve-direct',
   interface_sweeps=self.interface_sweeps,post_sweeps_override=self.post_sweeps,
   p1_coarse_nnz=int(self.coarse.nnz),p1_cross_domain_nnz=int(coupling.nnz),fine_cross_domain_nnz=int(cross.nnz),
   p1_affine_injection_defect=topology.affine_injection_defect,nodal_blocks=len(nodal),interface_blocks=len(patches),
   maximum_interface_block=max(map(len,patches),default=0),graph_seconds=self.graph_seconds,
   coarse_factor_seconds=factor_done-setup_matrix,block_factor_seconds=perf_counter()-factor_done,
   setup_seconds=perf_counter()-start,interface_smoothing=bool(interface),maximum_patch_neighbors=max_neighbors,csr_conversion=getattr(self,"conversion",{}),mapping_cache_hits=topology.mapping_hits)
  if cross.nnz and ((smoothing_matrix is None and not coupling.nnz) or (interface and not patches)):raise RuntimeError('Lost coupled sphere interface in auxiliary operator')
 def _convert(self,topology,key,matrix,threads):
  import os
  if os.environ.get("FSI_P1_MATRIX_BACKEND","csr")=="coo":return native_matrix(matrix)
  from build_native_p1 import load
  if key not in topology._builders:topology._builders[key]=load().CSRBuilder()
  start=perf_counter();result=native_matrix(matrix,topology._builders[key],threads)
  if not hasattr(self,"conversion"):self.conversion={}
  self.conversion[key]=dict(seconds=perf_counter()-start,**dict(topology._builders[key].stats()))
  return result
 def apply(self,rhs,cycles=1,sweeps=1):
  pre = sweeps
  post = sweeps if self.post_sweeps is None else self.post_sweeps
  if self.symmetric_smoother and pre != post:
   raise ValueError("Unequal pre/post sweep counts require the native-p1-skew backend with its adjoint")
  if self.adjoint:
   pre, post = post, pre
  with direct_threads(self.threads):
   return self.native.apply(np.ascontiguousarray(rhs,dtype=float),cycles,pre,self.interface_sweeps,post)
 def counters(self):return dict(self.native.stats())
