import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
f=FontProperties(fname='/System/Library/Fonts/STHeiti Medium.ttc')
fig,ax=plt.subplots(figsize=(12,5.8))
for i,(a,c,t) in enumerate([([68.71,97.89,97.76],'#12556b','严格覆盖'),([80.89,98.88,98.58],'#21a493','允许偏移 2 像素')]):
 bars=ax.bar(np.arange(3)+.33*(i-.5),a,width=.3,color=c,label=t)
 ax.bar_label(bars,fmt='%.2f%%',padding=5,fontsize=13)
ax.set_ylim(0,115);ax.set_xticks(range(3),['细段 ≤ 4 px','中段 4–8 px','宽段 > 8 px'],fontproperties=f,fontsize=14)
ax.spines[:].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
ax.legend(prop=f,loc='upper left',bbox_to_anchor=(.69,1.15),ncol=2,frameon=False)
ax.set_title('细段的骨架覆盖率最低，放宽匹配距离后仍有差距',fontproperties=f,fontsize=18,loc='left',pad=18)
fig.supxlabel('DeepCrack  ·  106 张测试图  |  分组依据：标注骨架上的局部估计宽度，非整张图分类',fontproperties=f)
plt.tight_layout();fig.savefig('宽度分组.png',dpi=180)
