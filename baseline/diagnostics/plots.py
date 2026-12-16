from diagnose import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc')
rows={x['id']:x for x in csv.DictReader(open('逐图诊断.csv',encoding='utf-8-sig'))}
def draw(keys,name,dpi=190):
 fig,axs=plt.subplots(3,5,figsize=(15,10),layout='constrained')
 for i,k in enumerate(keys):
  im=Image.open('examples/'+k+'.jpg').resize((512,512),Image.Resampling.BICUBIC)
  g=read('masks/'+k+'_lab.png')>127;p=read('masks/'+k+'_pre.png')>0
  s=skeletonize(g);t=skeletonize(p)
  def colors(a,b):
   c=np.full((*a.shape,3),[15,28,43],dtype='uint8')
   c[a&b]=[55,214,164];c[a&~b]=[74,153,255];c[b&~a]=[255,95,70]
   return c
  z=colors(g,p)
  q=colors(edge(g),edge(p));q[edge(g)&(dist(edge(p))<=2)|edge(p)&(dist(edge(g))<=2)]=[55,214,164]
  w=2*nd.distance_transform_edt(g)
  def wide(m):return nd.binary_dilation(m,iterations=2)
  u=np.zeros_like(z)+[15,28,43]
  for m,c in [(s&(w>8),[104,162,247]),(s&(w>4)&(w<=8),[255,198,73]),(s&(w<=4),[253,93,104])]:u[wide(m)]=c
  a=colors(wide(s&~p),wide(t&~g));a[wide((s&p)|(t&g))]=[55,214,164]
  for j,img in enumerate([im,z,q,a,u]):
   ax=axs[i,j];ax.imshow(img,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
   for sp in ax.spines.values():sp.set_visible(False)
   if not i:ax.set_title(['测试输入','像素误差','边界匹配（2 px）','骨架覆盖','标注局部宽度'][j],fontproperties=font,fontsize=16,pad=12)
   if j==0:ax.set_ylabel(k,fontsize=13)
   if j==1:ax.set_xlabel('FP '+rows[k]['FP']+'    FN '+rows[k]['FN'],fontsize=12)
   if j in [2,3]:m=['BF2','clDice'][j-2];ax.set_xlabel(m+'   %.2f%%'%(100*float(rows[k][m])),fontsize=12)
 fig.supxlabel('中间三列：绿 = 匹配，红 = 误检，蓝 = 漏检（骨架加粗显示）     |     末列：红 ≤ 4 px，黄 4–8 px，蓝 > 8 px',fontproperties=font,fontsize=14)
 fig.savefig(name+'.png',dpi=dpi);fig.savefig('/tmp/'+name+'.png',dpi=55);plt.close()
draw(['11141','11269-6','IMG_6544-3'],'边界误差')
draw(['11190','11296-8','11187-5'],'细缝与连通性')
for j in range(3):
 a,b=np.array([[int(x['N'+str(j)]),int(x['miss'+str(j)])] for x in rows.values()]).T
 print(j,1-b.sum()/a.sum(),np.median(1-b[a>=20]/a[a>=20]),sum(a>=20),1-(b.sum()-max(b))/(a.sum()-a[b.argmax()]))
h=json.load(open('masks/history.json'));assert len(h)==50
with open('完整50轮验证记录.csv','w',encoding='utf-8-sig') as out:
 c=csv.DictWriter(out,fieldnames=h[0]);c.writeheader()
 for x in h:c.writerow(dict(x,epoch=x['epoch']+1))
