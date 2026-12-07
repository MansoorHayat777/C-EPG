"""Recreate the three-panel Figure 4 (paired comparison by held-out split) from archived run-level metrics.
Preserves all numerical observations; uses split-level intervals (not pseudo-replication).
"""
from pathlib import Path
import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
P=Path(__file__).resolve().parent
with (P/'paired_results.csv').open(newline='') as f: data=list(csv.DictReader(f))
for r in data:
    r['split']=int(r['split']); r['model_seed']=int(r['model_seed'])
    for k in ('oa','aa','kappa'):r[k]=float(r[k])*100
B='#2070bf'; O='#e46436'; GREY='#8d9299'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.7})
fig=plt.figure(figsize=(10.2,7.6),facecolor='white')
gs=fig.add_gridspec(2,2,height_ratios=[1.06,0.95],left=.087,right=.97,top=.91,bottom=.105,hspace=.48,wspace=.23)
axm=fig.add_subplot(gs[0,0]); axt=fig.add_subplot(gs[0,1]); axe=fig.add_subplot(gs[1,:])

def draw_pairs(ax,ds,splits,ylim):
    diffs=[]; wins=0
    for ix,sp in enumerate(splits):
        sub=[r for r in data if r['dataset']==ds and r['split']==sp]
        b=np.array([r['oa'] for r in sub if r['method']=='PGPL']); c=np.array([r['oa'] for r in sub if r['method']=='C-EPG'])
        assert len(b)==len(c)
        for v in b:ax.scatter(ix-.09,v,color=B,alpha=.32,s=16,zorder=2,edgecolors='none')
        for v in c:ax.scatter(ix+.09,v,color=O,alpha=.32,s=20,marker='^',zorder=2,edgecolors='none')
        bm=b.mean();cm=c.mean();diffs.append(cm-bm);wins+=int(cm>bm)
        ax.plot([ix-.09,ix+.09],[bm,cm],color=GREY,lw=1.45,zorder=2)
        ax.plot(ix-.09,bm,'o',ms=6,color=B,mec='white',mew=.6,zorder=3)
        ax.plot(ix+.09,cm,'^',ms=6.6,color=O,mec='white',mew=.6,zorder=3)
    diffs=np.array(diffs)
    half=t.ppf(.975,len(diffs)-1)*diffs.std(ddof=1)/np.sqrt(len(diffs))
    # table-based exact points and CIs should match paper to rounding
    ax.text(.975,.045,f'ΔOA {diffs.mean():+.2f} pp\n95% CI [{diffs.mean()-half:+.1f}, {diffs.mean()+half:+.1f}]\nwon {wins}/5 splits',transform=ax.transAxes,ha='right',va='bottom',fontsize=8.6,color='#37383b',bbox=dict(boxstyle='round,pad=.35',facecolor='white',edgecolor='#b6b8ba',lw=.7),zorder=7)
    ax.set_xticks(range(5),[str(x) for x in splits]);ax.set_ylim(*ylim)
    ax.set_xlabel('Held-out split');ax.grid(axis='y',color='#dadada',lw=.65);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    return diffs
m=draw_pairs(axm,'MUUFL',[16180,27182,31415,57721,86753],(35,83))
tdiffs=draw_pairs(axt,'Trento',[42,123,2021,3407,9999],(80,101.5))
axm.set_ylabel('Overall accuracy (%)')
axm.set_title('(a) MUUFL',loc='left',fontweight='bold',pad=7)
axt.set_title('(b) Trento',loc='left',fontweight='bold',pad=7)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([0],[0],marker='o',ls='None',color=B,label='PGPL (independent, ρ=10%)',ms=6),Line2D([0],[0],marker='^',ls='None',color=O,label='C-EPG (competitive, ρ=5%; faint: model seeds)',ms=6)],loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.53,.985),fontsize=9.5)
# exact paired metric data from CSV. Group 3 seeds per MUUFL split, CI over five split means.
metrics=[('MUUFL','oa','MUUFL OA'),('MUUFL','aa','MUUFL AA'),('MUUFL','kappa','MUUFL κ'),('Trento','oa','Trento OA'),('Trento','aa','Trento AA'),('Trento','kappa','Trento κ')]
y=np.arange(6)[::-1]
for j,(ds,k,label) in enumerate(metrics):
  splits=sorted(set(r['split'] for r in data if r['dataset']==ds)); delta=[]
  for sp in splits:
    sub=[r for r in data if r['dataset']==ds and r['split']==sp]
    b=np.mean([r[k] for r in sub if r['method']=='PGPL']);c=np.mean([r[k] for r in sub if r['method']=='C-EPG']);delta.append(c-b)
  delta=np.array(delta);avg=delta.mean();half=t.ppf(.975,4)*delta.std(ddof=1)/np.sqrt(5)
  axe.errorbar(avg,y[j],xerr=half,color=O,fmt='o',capsize=3.3,ms=5.5,lw=1.7,zorder=3)
  axe.text(avg+half+.45,y[j],f'{avg:+.2f}',va='center',ha='left',fontsize=9,color='#4c4c4c')
axe.set_yticks(y,[x[2] for x in metrics]);axe.set_xlim(-6.5,23.3);axe.set_ylim(-.5,5.55);axe.axvline(0,color='#777',lw=1)
axe.axhline(2.5,color='#cfcfcf',lw=.9,ls='--')
axe.set_xlabel('Paired change, C-EPG − PGPL (percentage points; 95% CI across 5 splits)')
axe.set_title('(c) Effect across metrics',loc='left',fontweight='bold',pad=9)
axe.grid(axis='x',color='#dfdfdf',lw=.65);axe.set_axisbelow(True);axe.spines[['top','right','left']].set_visible(False);axe.tick_params(axis='y',length=0,pad=12)
for ext in ('pdf','png','svg'):
  fig.savefig(P/f'fig3_split_level.{ext}',dpi=350,facecolor='white')
print('Figure 4 complete. MUUFL OA difference:',np.mean(m),'Trento OA difference:',np.mean(tdiffs))
