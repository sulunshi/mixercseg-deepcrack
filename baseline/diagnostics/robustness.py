from diagnose import *
z=np.zeros((3,4),int)
for x in Path('masks').glob('*_pre.png'):
 g=read(x.with_name(x.name[:-8]+'_lab.png'))>127;p=read(x)>0
 s=skeletonize(g);w=2*nd.distance_transform_edt(g);d=dist(p)
 for i,m in enumerate([w<=4,(w>4)&(w<=8),w>8]):
  ds=d[s&m];z[i]+=np.array([len(ds),*(sum(ds<=j) for j in [0,1,2])])
print(z,z[:,1:]/z[:,:1])
