"""Paper Example3: exact original blade, alpha=0, rho_s=1e4, 80+80 steps."""
import argparse,ast,csv,hashlib,json,os,sys,time,shutil,fcntl
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'package'),str(ROOT/'tests'),str(ROOT/'tools')]
import numpy as np
from benchmark_overlay_pipeline import begin,publish,publish_npz
from benchmark_assembly_scaling import physical_cpus,pin
from paper_propeller import NoDraw

class StopAtPilot(Exception):pass
class RunAST(NoDraw):
 def __init__(self,phase,h,out,steps,dt):self.dt=dt;self.phase=phase;self.h=h;self.out=out;self.steps=steps;self.corrections=0
 def visit_FunctionDef(self,node):return NoDraw().visit(node)
 def visit_Assign(self,node):
  if len(node.targets)!=1:return self.generic_visit(node)
  target=node.targets[0]
  if isinstance(target,ast.Name):
   name=target.id
   constants={'h':self.h,'T':self.dt*self.steps,'Ntset':self.steps,'pvdsave':False,'Base_Dir':str(self.out/self.phase),'datadir':str(self.out/'powered')}
   if name in constants:node.value=ast.Constant(constants[name]);return node
   if name=='I_r' and isinstance(node.value,ast.BinOp) and isinstance(node.value.op,ast.Div) and isinstance(node.value.left,ast.Name) and node.value.left.id=='I_r':
    self.corrections+=1;return None
   factories={'ngmesh_out':'__ng_outer()','mesh_out':'__outer()','ngmesh':'__ng_solid()','mesh_ro':'__solid_surface()','mesh_RO':'__solid_volume()','mesh_Out':'__outer()'}
   if name in factories:node.value=ast.parse(factories[name],mode='eval').body;return node
  if isinstance(target,ast.Tuple):
   names=[getattr(t,'id',None) for t in target.elts]
   if names==['mesh_In','sphere_pnum']:node.value=ast.parse('__inner()',mode='eval').body;return node
   if names==['mesh_ALL','Int_ind']:node.value=ast.parse('__combined()',mode='eval').body;return node
  return self.generic_visit(node)
 def visit_Call(self,node):
  if isinstance(node.func,ast.Name) and node.func.id=='assemble_spherical_interface':
   for kw in node.keywords:
    if kw.arg=='penalty':kw.value=ast.Constant(0)
  if isinstance(node.func,ast.Name) and node.func.id=='Vtk_out':node.func=ast.Name('__vtk_disabled',ast.Load())
  return self.generic_visit(node)
 def visit_Expr(self,node):
  c=node.value
  if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute):
   if isinstance(c.func.value,ast.Name) and ((c.func.value.id=='ngmesh_out' and c.func.attr=='SetBCName') or (c.func.value.id=='np' and c.func.attr=='save')):return None
  return super().visit_Expr(node)
 def visit_If(self,node):
  test=node.test
  if isinstance(test,ast.Compare) and isinstance(test.left,ast.Attribute) and isinstance(test.left.value,ast.Name) and test.left.value.id=='linear_solver' and test.left.attr=='mode':node.test=ast.Constant(True)
  return self.generic_visit(node)
 def visit_While(self,node):
  node=self.generic_visit(node)
  if any(isinstance(n,ast.Name) and n.id=='t_old' for n in ast.walk(node.test)):
   node.body.insert(0,ast.Expr(ast.Call(ast.Name('__step_begin',ast.Load()),[],[])))
   node.body.append(ast.Expr(ast.Call(ast.Name('__checkpoint',ast.Load()),[],[])))
   return [ast.Expr(ast.Call(ast.Name('__restore',ast.Load()),[],[])),node]
  return node

class DisabledVTK:
 def __init__(self,*a,**kw):pass

class Campaign:
 def __init__(self,args,out):
  self.args=args;self.out=out;self.rows=[];self.phase=None;self.ns=None;self.solver_stats=None;self.solve_wall=None;self.step_start=None
  self.meshdir=args.mesh.resolve();assert json.loads((self.meshdir/'status.json').read_text())['status']=='complete'
  self.meshinfo=json.loads((self.meshdir/'mesh.json').read_text())
  self.phase_steps=args.phase_steps;self.powered_steps=args.phase_steps[0];self.total_steps=sum(args.phase_steps)
  self.h=self.meshinfo['h'];assert .8e6<=self.meshinfo['dofs']<=1.2e6 or args.allow_mesh_probe
  import ngsolve as ng
  self.ng=ng;self.inner=ng.Mesh(str(self.meshdir/'inner.vol'));self.outer=ng.Mesh(str(self.meshdir/'outer.vol'));self.combined=ng.Mesh(str(self.meshdir/'combined.vol'));self.solid=ng.Mesh(str(self.meshdir/'solid_surface.vol'));self.indices=np.load(self.meshdir/'inner_indices.npy');self.solidvol=None
  if args.resume:self.rows=json.loads((out/'history.json').read_text())
 def solid_volume(self):
  if self.solidvol is None:self.solidvol=self.ns['Rotato'](self.solid)
  return self.solidvol
 def atomic_npy(self,path,value):
  tmp=path.with_suffix('.tmp')
  with tmp.open('wb') as f:np.save(f,value,allow_pickle=True);f.flush();os.fsync(f.fileno())
  tmp.replace(path)
 def restore(self):
  n=self.ns;phase_rows=[r for r in self.rows if r['phase']==self.phase]
  if not phase_rows:
   if self.phase=='powered':
    ng=self.ng;solid_volume=float(ng.Integrate(ng.CF(1),self.solidvol));inertia=np.asarray(n['I_r'])
    assert abs(sum(self.meshinfo['volumes'].values())+solid_volume-.027)<1e-8
    publish(self.out,'initial_conditions.json',dict(solid_volume=solid_volume,rho_s=10000,solid_mass=10000*solid_volume,inertia=inertia.tolist(),inertia_eigenvalues=np.linalg.eigvalsh(inertia).tolist(),omega=[0,0,0],fluid_energy=0,total_energy=0))
   return
  with np.load(self.out/self.phase/('field_%03d.npz'%phase_rows[-1]['phase_step'])) as z:
   n['U_n'].vec.FV().NumPy()[:]=z['velocity'];n['Coord_old']=z['coord_old'];n['Ori_CoordsInt']=z['ori_coords'];n['CoordsInt'][n['Int_ind']]=z['ori_coords'];n['I_r']=z['inertia'];n['step']=int(z['phase_step']);n['t_old']=float(z['phase_time'])
   n['omega_x'],n['omega_y'],n['omega_z']=z['omega']
  for key,field in [('Fluid_Eng','fluid_energy_raw'),('Omega_x','omega_x'),('Omega_y','omega_y'),('Omega_z','omega_z'),('T_Set','phase_time'),('Total_Eng','total_energy_raw')]:
   if key in n:n[key]=[r[field] for r in phase_rows]
 def save_curves(self):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  t=[0]+[r['time'] for r in self.rows]
  for name,fields in [('omega',['omega_x','omega_y','omega_z','angular_speed']),('energy',['fluid_energy','rigid_energy','total_energy'])]:
   fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
   for key in fields:ax.plot(t,[0]+[r[key] for r in self.rows],label=key)
   ax.axvline(self.args.dt*self.powered_steps,color='.5',linestyle='--',linewidth=.7);ax.set_xlabel('t');ax.legend(fontsize=8);ax.grid(alpha=.2)
   tmp=self.out/(name+'.tmp.png');fig.savefig(tmp,dpi=150);tmp.replace(self.out/(name+'.png'));plt.close(fig)
 def checkpoint(self):
  n=self.ns;ng=self.ng;phase_step=int(n['step']);global_step=phase_step+(self.powered_steps if self.phase=='free' else 0);tn=float(n['t_old']);tg=tn+(self.args.dt*self.powered_steps if self.phase=='free' else 0)
  omega=np.array([float(n[k]) for k in ['omega_x','omega_y','omega_z']]);inertia=np.asarray(n['I_r']);fluid=float(n['fluid_eng']);rigid=float(omega@inertia@omega)
  full=n['num'].vec.FV().NumPy().copy() if self.phase=='powered' else n['resDiri'].FV().NumPy().copy()
  assert np.isfinite(full).all() and np.isfinite(omega).all() and np.linalg.eigvalsh(inertia).min()>0
  stat=self.solver_stats;assert stat is not None
  row=dict(step=global_step,phase=self.phase,phase_step=phase_step,phase_time=tn,time=tg,omega_x=omega[0],omega_y=omega[1],omega_z=omega[2],angular_speed=float(np.linalg.norm(omega)),fluid_energy_raw=fluid,rigid_energy_raw=rigid,total_energy_raw=fluid+rigid,fluid_energy=.5*fluid,rigid_energy=.5*rigid,total_energy=.5*(fluid+rigid),solve_seconds=self.solve_wall,step_wall_seconds=time.perf_counter()-self.step_start,solver=stat,dofs=len(full)+(3 if self.phase=='free' else 0))
  if self.phase=='powered':np.testing.assert_allclose(omega,[np.pi*min(2*tn,1),0,np.pi*min(tn,1)],rtol=1e-14,atol=1e-14)
  if self.phase=='free' and self.rows:
   previous=self.rows[-1]['total_energy'];row['energy_increment']=row['total_energy']-previous
   if row['energy_increment']>max(1e-10*abs(previous),1e-12):raise RuntimeError('Free energy increased: '+str(row['energy_increment']))
  if stat.get('fallback',False):raise RuntimeError('Direct fallback forbidden for this run')
  if stat['relative_residual']>5e-12:raise RuntimeError('True residual failed')
  if phase_step<=self.args.pilot_steps and (stat.get('fallback',False) or stat['iterations']>self.args.maxiter):raise RuntimeError('Pilot iterative convergence gate failed')
  arrays=dict(solution=full,velocity=n['U_n'].vec.FV().NumPy().copy(),coord_old=n['Coord_old'],ori_coords=n['Ori_CoordsInt'],inertia=inertia,omega=omega,phase_step=phase_step,phase_time=tn,time=tg)
  target=self.out/self.phase;publish_npz(target,'field_%03d.npz'%phase_step,**arrays);publish_npz(target,'latest.npz',**arrays)
  for filename,value in [('solu.npy',arrays['velocity']),('Coord_old.npy',arrays['coord_old']),('Ori_CoordsInt.npy',arrays['ori_coords']),('I_r.npy',inertia),('soldata.npy',n['NumSol_dict'])]:self.atomic_npy(target/filename,value)
  if global_step%4==0 or global_step in [1,2,3,self.powered_steps+1,self.powered_steps+2,self.powered_steps+3,self.total_steps]:
   field=ng.GridFunction(n['fes']);field.vec.FV().NumPy()[:]=full
   stem='flow_%03d'%global_step
   vtk=ng.VTKOutput(ma=n['mesh_ALL'],coefs=[n['U_n'].components[0]+n['U_n'].components[1],field.components[2]+field.components[3]],names=['velocity','pressure'],filename=str(self.out/'vtk'/stem),subdivision=1,legacy=False)
   vtk.Do(time=tg)
   written=list((self.out/'vtk').glob(stem+'*.vtu'));assert len(written)==1
   row['vtk']=str(written[0].relative_to(self.out))
  row['step_wall_seconds']=time.perf_counter()-self.step_start
  self.rows.append(row);publish(self.out,'history.json',self.rows)
  self.write_outputs()
  print('PAPER_STEP '+json.dumps({k:row[k] for k in ['step','phase','time','angular_speed','total_energy','solve_seconds','step_wall_seconds']})+' iterations='+str(stat['iterations']),flush=True)
  if self.args.stop_after and global_step>=self.args.stop_after:raise StopAtPilot()
 def write_outputs(self):
  if not self.rows:return
  columns=list(dict.fromkeys(k for r in self.rows for k in r if k not in ['solver','vtk']))
  with (self.out/'history.csv.tmp').open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(self.rows)
  (self.out/'history.csv.tmp').replace(self.out/'history.csv')
  pvd=['<?xml version="1.0"?><VTKFile type="Collection" version="0.1" byte_order="LittleEndian"><Collection>']
  for r in self.rows:
   if 'vtk' in r:
    assert (self.out/r['vtk']).is_file()
    pvd.append('<DataSet timestep="%s" file="%s"/>'%(r['time'],r['vtk']))
  pvd.append('</Collection></VTKFile>');tmp=self.out/'flow.pvd.tmp';tmp.write_text('\n'.join(pvd));tmp.replace(self.out/'flow.pvd')
  self.save_curves();last=self.rows[-1];stat=last['solver']
  publish(self.out,'progress.json',dict(step=last['step'],phase=last['phase'],time=last['time'],solver_iterations=stat['iterations'],fallback=stat.get('fallback',False),solve_seconds=last['solve_seconds'],total_energy=last['total_energy']))
  for phase in ['powered','free']:
   phase_rows=[r for r in self.rows if r['phase']==phase][:self.args.pilot_steps]
   if len(phase_rows)==self.args.pilot_steps:
    assert all(r['solver']['relative_residual']<=5e-12 and not r['solver'].get('fallback',False) for r in phase_rows)
    report=dict(status='passed',steps=len(phase_rows),actual_dofs=phase_rows[0]['dofs'],solver_iterations=[r['solver']['iterations'] for r in phase_rows],solve_seconds=[r['solve_seconds'] for r in phase_rows],step_wall_seconds=[r['step_wall_seconds'] for r in phase_rows],continue_automatically=True)
    publish(self.out,'pilot_'+phase+'.json',report)
    if phase=='powered':publish(self.out,'pilot.json',report)
 def run_phase(self,phase):
  if len([r for r in self.rows if r['phase']==phase])==self.phase_steps[0 if phase=='powered' else 1]:return
  self.phase=phase
  for mesh in [self.inner,self.outer,self.combined]:mesh.UnsetDeformation()
  path=ROOT/'EX2'/('PaperEX2.py' if phase=='powered' else 'PaperEX2_stage2.py');ns={'__file__':str(path),'__name__':'__paper_run__','os':os};self.ns=ns
  ns.update(__ng_outer=lambda:self.outer.ngmesh,__outer=lambda:self.outer,__ng_solid=lambda:self.solid.ngmesh,__solid_surface=lambda:self.solid,__solid_volume=self.solid_volume,__inner=lambda:(self.inner,self.meshinfo['sphere_vertices']),__combined=lambda:(self.combined,self.indices.tolist()),__checkpoint=self.checkpoint,__restore=self.restore,__vtk_disabled=DisabledVTK,__step_begin=lambda:setattr(self,'step_start',time.perf_counter()))
  transform=RunAST(phase,self.h,self.out,self.phase_steps[0 if phase=='powered' else 1],self.args.dt);tree=ast.fix_missing_locations(transform.visit(ast.parse(path.read_text())))
  assert transform.corrections==(1 if phase=='free' else 0)
  exec(compile(tree,str(path),'exec'),ns)

def claim_writer(out):
 lock=(out/'.writer.lock').open('a+')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
 lock.seek(0);lock.truncate();lock.write(json.dumps(dict(pid=os.getpid(),time=datetime.now(timezone.utc).isoformat())));lock.flush()
 return lock

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--mesh',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--pilot-steps',type=int,default=3);p.add_argument('--stop-after',type=int);p.add_argument('--allow-mesh-probe',action='store_true');p.add_argument('--phase-steps',type=int,nargs=2,default=None);p.add_argument('--restart',type=int,default=240);p.add_argument('--maxiter',type=int,default=800);p.add_argument('--side',choices=['left','right'],default='right');p.add_argument('--velocity-backend',choices=['native-p1','native-p1-skew'],default='native-p1-skew');p.add_argument('--dt',type=float,default=.025);a=p.parse_args()
 if not (0 < a.dt <= .5):p.error('dt must be positive and at most 0.5')
 if a.phase_steps is None:
  half=round(2/a.dt)
  if abs(half*a.dt-2)>1e-13 or abs(round(.5/a.dt)*a.dt-.5)>1e-13:p.error('time grid must contain both forcing breakpoints and release')
  a.phase_steps=[half,half]
 elif not a.allow_mesh_probe:p.error('explicit phase lengths are reserved for probes')
 cpus=physical_cpus()[:16]
 if not cpus:raise RuntimeError('No available physical CPU')
 pin(cpus);np.random.seed(812)
 os.environ.update(FSI_LINEAR_SOLVER='upper-amg',FSI_UPPER_VELOCITY_BACKEND=a.velocity_backend,FSI_P1_MATRIX_BACKEND='csr',FSI_UPPER_SIDE=a.side,FSI_UPPER_VELOCITY_CYCLES='1',FSI_NUM_THREADS='16',FSI_NATIVE_THREADS='16',FSI_SOLVER_RTOL='1e-10',FSI_UPPER_MAX_ITERATIONS=str(a.maxiter),FSI_UPPER_RESTART=str(a.restart),FSI_UPPER_MAX_SECONDS='600',FSI_UPPER_FALLBACK='0',FSI_SOLVER_VERBOSE='1')
 params=dict(mesh=str(a.mesh.resolve()),mesh_sha256=hashlib.sha256((a.mesh/'combined.vol').read_bytes()).hexdigest(),physical_cpus=cpus,threads=16,dt=a.dt,phase_steps=a.phase_steps,mu=.01,rho_f=1,rho_s=10000,penalty=0,pilot_steps=a.pilot_steps,restart=a.restart,maxiter=a.maxiter,side=a.side,solver='upper-amg',velocity_backend=a.velocity_backend,fallback=False)
 if a.resume:
  out=a.output.resolve();writer_lock=claim_writer(out);meta=json.loads((out/'metadata.json').read_text());assert meta['parameters']==params
  assert json.loads((out/'runtime_configuration.json').read_text())['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'Resume launcher identity mismatch'
  for f,h in meta['source_sha256'].items():
   if f.startswith(('package/','EX2/')):assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f
  events=json.loads((out/'resume_events.json').read_text()) if (out/'resume_events.json').exists() else []
  events.append(dict(command=sys.argv,time=datetime.now(timezone.utc).isoformat()));publish(out,'resume_events.json',events)
 else:
  out=begin(a.output,params);writer_lock=claim_writer(out)
  for name in ['powered','free','vtk']:(out/name).mkdir()
  publish(out,'runtime_configuration.json',dict(environment={k:v for k,v in os.environ.items() if k.startswith('FSI_') or k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),paper_input_sha256=hashlib.sha256((ROOT/'inputs/paper_ex2/RO2.msh').read_bytes()).hexdigest()))
 if not a.resume:
  reference=out/'reference_mesh';reference.mkdir()
  for filename in ['mesh.json','inner.vol','outer.vol','combined.vol','solid_surface.vol','inner_indices.npy']:
   shutil.copy2(a.mesh/filename,reference/filename)
  publish(out,'reference_mesh_sha256.json',{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in reference.iterdir()})
 if a.resume:
  stale=list(out.glob('*.tmp'))+list((out/'powered').glob('*.tmp'))+list((out/'free').glob('*.tmp'))
  if stale:
   quarantine=out/'recovery_orphans'/str(time.time_ns());quarantine.mkdir(parents=True)
   for f in stale:f.rename(quarantine/str(f.relative_to(out)).replace('/','__'))
 log=(out/'run.log').open('ab',buffering=0);sys.stdout.flush();sys.stderr.flush();os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
 try:
  import ngsolve as ng,performance
  ng.SetNumThreads(16);campaign=Campaign(a,out)
  if a.resume:
   campaign.write_outputs()
   publish(out,'status.json',dict(status='running',resumed=True,committed_steps=len(campaign.rows)))
  original=performance.LinearSolverContext.solve
  def solve(self,*args,**kwargs):
   start=time.perf_counter()
   if campaign.ns['step']==1:
    from block_solver import csr_matrix
    matrix=csr_matrix(args[0]);free=np.asarray(list(args[2]),dtype=bool)
    nv=campaign.ns['Vfes_all'].ndof
    nq=campaign.ns['pfes_all'].ndof
    g=matrix[:nv,nv:nv+nq][free[:nv]]
    column_norms=np.sqrt(np.asarray(g.power(2).sum(axis=0)).ravel())
    if not np.isfinite(column_norms).all() or np.min(column_norms)<=0:
     raise RuntimeError('Pressure node without free velocity coupling')
    publish(out,'pressure_support_'+campaign.phase+'.json',
            dict(dofs=nq,min_column_norm=float(np.min(column_norms)),max_column_norm=float(np.max(column_norms))))
   try:result=original(self,*args,**kwargs)
   except Exception:
    from scipy import sparse
    from block_solver import csr_matrix
    folder=out/'diagnostics';folder.mkdir(exist_ok=True)
    sparse.save_npz(folder/('failed_'+campaign.phase+'_operator.npz'),csr_matrix(args[0]),compressed=False)
    publish_npz(folder,'failed_'+campaign.phase+'_rhs.npz',rhs=np.asarray(args[1]),free=np.asarray(list(args[2]),dtype=bool))
    raise
   campaign.solve_wall=time.perf_counter()-start
   campaign.solver_stats=self.stats[-1].copy()
   return result
  performance.LinearSolverContext.solve=solve
  campaign.run_phase('powered');campaign.run_phase('free')
  assert len(campaign.rows)==sum(a.phase_steps) and abs(campaign.rows[-1]['time']-a.dt*sum(a.phase_steps))<1e-12
  for row in campaign.rows:
   assert (out/row['phase']/('field_%03d.npz'%row['phase_step'])).is_file()
  publish(out,'status.json',dict(status='complete',steps=sum(a.phase_steps),final_time=a.dt*sum(a.phase_steps),outputs=['metadata.json','runtime_configuration.json','history.json','history.csv','pilot.json','flow.pvd','omega.png','energy.png','powered/field_%03d.npz'%a.phase_steps[0],'free/field_%03d.npz'%a.phase_steps[1]]))
 except StopAtPilot:publish(out,'status.json',dict(status='pilot_stopped',steps=len(campaign.rows),resume_allowed=True))
 except Exception as e:
  committed = len(campaign.rows) if 'campaign' in locals() else 0
  publish(out,'status.json',dict(status='failed',error=repr(e),committed_steps=committed))
  raise
if __name__=='__main__':main()
