"""Pin the tested Example 1(a) overlay and MG sources. Only adapt geometry and open-outlet dimensions."""
from pathlib import Path
import sys
src=Path(sys.argv[1])
def edit(text,a,b):
    assert text.count(a)==1,a
    return text.replace(a,b)
g=(src/'geometry.py').read_text()
g=edit(g,'from config import sphere','from config import sphere, outer, radius')
g=edit(g,"'IDISC','ODISC','bot_i','top_i','bot_o','top_o'","'IDISC','ODISC','IZmin','IZmax','OZmin','OZmax','RO'")
g=edit(g,"r=.06 if face.mat=='CY' else .037","r=outer if face.mat=='CY' else radius")
a=g.index("                elif face.mat=='RO':")
b=g.index('                else:',a)
g=g[:a]+g[b:]
Path('geometry.py').write_text(g)
s=(src/'surface.py').read_text()
s=edit(s,'        err=abs(q.weights.sum()',"""        assert np.all(q.weights>0) and np.isfinite(q.weights).all()
        assert len(np.unique(q.inner_faces)) == len(i.groups[0])
        assert len(np.unique(q.outer_faces)) == len(o.groups[0])
        self.nodes=len(q.weights)
        err=abs(q.weights.sum()""")
Path('surface.py').write_text(s)
s=(src/'package/upper_amg_solver.py').read_text()
s=edit(s,'1<=nt<=4','0<=nt<=4')
s=edit(s,'Expected1..4','Expected0..4')
for stem in ('he=np.column_stack([H(e[:,j]) for j in range(nt)])','htc=np.column_stack([HT(c[j,:].toarray().ravel()) for j in range(nt)])'):
    s=edit(s,stem,stem+' if nt else e')
Path('upper_amg_solver.py').write_text(s)
