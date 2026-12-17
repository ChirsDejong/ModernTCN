import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import csv
from datetime import datetime,timedelta
from pathlib import Path
from matplotlib.patches import Patch
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
plt.rcParams['axes.unicode_minus']=False
path=Path(__file__).resolve().parent / 'results'
def read(m):
 with (path/f'dec_{m}.csv').open(encoding='utf-8') as f: return list(csv.DictReader(f))
hi,fu,fr=[read(m) for m in ['hilog','fused','framework']]
start=datetime.fromisoformat('2026-12-01 15:51:52')
ticks=np.arange(8,697,60)
fig,axs=plt.subplots(2,1,figsize=(14,6.1))
fig.subplots_adjust(left=.13,right=.966,top=.777,bottom=.105,hspace=.48)
ink='#182d40'
fig.text(.035,.919,'同一场漫游直播，两台设备的卡顿识别差异明显',fontsize=19,weight='bold',color=ink)
fig.text(.035,.861,'12 月 1 日  ·  华东师大    /    每格 1 秒，向右为时间推进方向',fontsize=11,color='#456379')
colors=['#f1f4f7','#d1d8df','#192f48','#008578','#db7728']
fig.legend(handles=[Patch(color=colors[k],label=v) for k,v in [(2,'播放缓冲'),(3,'报差并命中'),(4,'报差但未标卡顿'),(1,'未计分')]],loc='upper right',bbox_to_anchor=(.98,.919),frameon=False,ncol=4,labelcolor=ink,handlelength=1.1)
for ax,name,phone in zip(axs, ['ecnu_roam_video','ecnu_roam_pm_video'],['Mate90','Mate90 PM']):
 mat=np.ones((4,697),dtype=int)
 for j,src in enumerate([hi,fu,fr],1):
  for r in src:
   if r['session']!=name:continue
   i=int((datetime.fromisoformat(r['second'])-start).total_seconds())
   mat[0,i]=2 if int(r['target']) else 0
   mat[j,i]=(3 if mat[0,i]==2 else 4) if int(r['bad']) else 0
 for j in range(4):
  indices=np.r_[0, np.flatnonzero(np.diff(mat[j])!=0)+1,697]
  ax.broken_barh([(a,b-a) for a,b in zip(indices,indices[1:])],(3-j+.07,.84),facecolors=[colors[mat[j,i]] for i in indices[:-1]],lw=0)
 ax.set_yticks(np.arange(4)+.5,['框架字段','hilog + kmsg','hilog','播放器'])
 ax.set_xticks(ticks,[(start+timedelta(seconds=int(i))).strftime('%H:%M') for i in ticks])
 ax.set_xlim(0,697);ax.set_ylim(0,4)
 ax.grid(axis='x',color='#7f93a5',alpha=.3,lw=.6)
 ax.tick_params(axis='both',length=0,pad=7,labelsize=10,labelcolor=ink)
 for sp in ax.spines.values():sp.set_visible(False)
 with (path/'events_hilog.csv').open() as f:
  ev=[r for r in csv.DictReader(f) if r["session"]==name]
 ax.set_title(f"{phone}     ·     hilog 命中 {sum(int(r['bad_s'])>0 for r in ev)} / {len(ev)} 段",loc='left',fontsize=12,weight='bold',color=ink,pad=9)
fig.savefig(path/'december.png',dpi=138,facecolor='white')
