"""Linux affinity, source identification and atomic output."""
import hashlib,json,os,platform,shlex,socket,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import scipy
ROOT=Path(__file__).resolve().parents[3]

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


def publish(output, name, data):
    p = output/(name+'.tmp')
    p.write_text(json.dumps(data, indent=2)+'\n')
    p.replace(output/name)


def publish_npz(output,name,**arrays):
    """Publish final diagnostic fields atomically, before completion status."""
    temporary=output/(name+'.tmp')
    with temporary.open('xb') as stream:
        np.savez_compressed(stream,**arrays)
        stream.flush();os.fsync(stream.fileno())
    temporary.replace(output/name)


def begin(output, parameters):
    output = output.resolve()
    if ROOT == output or ROOT in output.parents or output in ROOT.parents:
        raise ValueError('Use a separate results directory')
    output.mkdir(parents=True, exist_ok=False)
    sources = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
               for folder in [ROOT/'core',ROOT/'experiments'/'example_3'] for p in folder.rglob('*')
               if p.is_file() and p.suffix in ['.cpp','.py','.hpp','.msh']}
    metadata = dict(command=shlex.join(sys.argv), output=str(output),
                    host=socket.gethostname(), platform=platform.platform(),
                    python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    parameters=parameters, random_seed=812, source_sha256=sources,
                    started=datetime.now(timezone.utc).isoformat(),
                    revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                    dirty=subprocess.check_output(['git','status','--porcelain'], cwd=ROOT, text=True).strip(),
                    thread_environment={k:os.environ.get(k) for k in
                        ['FSI_NUM_THREADS','FSI_NATIVE_THREADS','FSI_VOLUME_BACKEND','FSI_MERGE_BACKEND','FSI_INTERFACE_SPARSE_BACKEND','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    publish(output, 'metadata.json', metadata)
    publish(output, 'status.json', {'status':'running'})
    return output
