from pathlib import Path
from PIL import Image
import numpy as np, scipy.ndimage as nd, csv,json
from skimage.morphology import skeletonize
def read(p):return np.array(Image.open(p))
def div(a,b):return a/b if b else 0.
def f(a,b):return div(2*a*b,a+b)
def edge(x):return x^nd.binary_erosion(x,np.ones((3,3)))
def dist(x):return nd.distance_transform_edt(~x) if x.any() else np.full(x.shape,999)
def components(g,p):
 a,n=nd.label(g,np.ones((3,3)));b,m=nd.label(p,np.ones((3,3)))
 k=a.astype('int64')*(m+1)+b
 u,c=np.unique(k[g&p],return_counts=True)
 u=u[c>=10]
 return sum(np.bincount(u//(m+1))>=2),sum(np.bincount(u%(m+1))>=2)
def calc(g,p):
 a,b=edge(g),edge(p); da,db=dist(a),dist(b)
 s,t=skeletonize(g),skeletonize(p)
 tp=(g&p).sum();fp=(~g&p).sum();fn=(g&~p).sum()
 r=dict(TP=tp,FP=fp,FN=fn,F1=div(2*tp,2*tp+fp+fn))
 for d in [1,2,3]:
  x=(da[b]<=d).mean() if b.any() else 0;y=(db[a]<=d).mean() if a.any() else 0
  r['BF'+str(d)]=f(x,y)
  if d==2:r.update(BP=x,BR=y)
 r['clDice']=f(div((t&g).sum(),t.sum()),div((s&p).sum(),s.sum()))
 r['split'],r['merge']=components(g,p)
 r['farFP']=(p&~g&(da>2)).sum();r['farFN']=(g&~p&(da>2)).sum()
 w=2*nd.distance_transform_edt(g)
 for i,reg in enumerate([w<=4,(w>4)&(w<=8),w>8]):
  q=s&reg
  r['N'+str(i)]=q.sum();r['miss'+str(i)]=(q&~p).sum()
 return r
if __name__=='__main__':
 rows=[]
 for x in sorted(Path('masks').glob('*_pre.png')):
  k=x.name[:-8];g=read(x.with_name(k+'_lab.png'))>127;p=read(x)>0
  assert g.shape==p.shape==(512,512)
  rows.append(dict(id=k,**calc(g,p)))
 assert len(rows)==106
 with open('逐图诊断.csv','w',encoding='utf-8-sig') as h:
  c=csv.DictWriter(h,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
 for k in list(rows[0])[1:]:
  v=np.array([r[k] for r in rows]);print(k,round(v.mean(),6),v.sum(),sum(v>0),rows[v.argmax() if k not in ['BF2','clDice','F1'] else v.argmin()]['id'])
