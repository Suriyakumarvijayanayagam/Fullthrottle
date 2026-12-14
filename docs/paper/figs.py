import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"serif","font.size":9,"axes.edgecolor":"#666666","axes.labelcolor":"#191919",
    "xtick.color":"#666666","ytick.color":"#666666","axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
BLUE,ORANGE,TXT,TXT2="#257de0","#f47230","#191919","#666666"

# Figure: accuracy by level, 4k vs 8k (56 MATH problems)
levels=[1,2,3,4,5]; n=[6,8,12,15,15]; k4=[6,8,10,11,5]; k8=[6,8,10,13,12]
fig,ax=plt.subplots(figsize=(3.4,2.3))
w=0.36; gap=0.02
for i,(L,nn,a,b) in enumerate(zip(levels,n,k4,k8)):
    for x,v,c in [(i-w/2-gap/2,a,BLUE),(i+w/2+gap/2,b,ORANGE)]:
        ax.bar(x,100*v/nn,width=w,color=c,linewidth=0)
        ax.text(x,100*v/nn+2,f"{v}",ha="center",va="bottom",fontsize=6.5,color=TXT)
ax.set_xticks(range(5)); ax.set_xticklabels([f"Level {l}\n(n = {nn})" for l,nn in zip(levels,n)],fontsize=7)
ax.set_ylabel("Correct (%)"); ax.set_ylim(0,115); ax.set_yticks([0,25,50,75,100])
ax.yaxis.grid(True,color="#e6e6e6",linewidth=0.6); ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE,label="4,096-token limit"),Patch(color=ORANGE,label="8,192-token limit")],
          frameon=False,fontsize=7,loc="upper center",ncol=2,bbox_to_anchor=(0.5,1.12))
fig.tight_layout(); fig.savefig("fig_levels.pdf"); fig.savefig("fig_levels.png",dpi=160)

# Figure: accuracy vs tokens, 4 policies on 20 MATH problems
pts=[("Never think",21407,70),("Always think",51558,60),("Escalate, extend",43458,85),("Escalate, think",78773,80)]
fig,ax=plt.subplots(figsize=(3.4,2.3))
for name,t,a in pts:
    c=ORANGE if name=="Escalate, extend" else BLUE
    ax.scatter(t/1000,a,s=46,color=c,edgecolor="white",linewidth=1.5,zorder=3)
    if name=="Escalate, think":
        ax.text(t/1000,a-2.2,f"{name}\n{a}%, {t/1000:.1f}k tok",fontsize=6.5,va="top",ha="center",color=TXT)
    else:
        ax.text(t/1000+2.5,a,f"{name}\n{a}%, {t/1000:.1f}k tok",fontsize=6.5,va="center",ha="left",color=TXT)
ax.set_xlabel("Tokens generated on 20 problems (thousands)"); ax.set_ylabel("Correct (%)")
ax.set_xlim(0,95); ax.set_ylim(50,95)
ax.grid(True,color="#e6e6e6",linewidth=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("fig_cost.pdf"); fig.savefig("fig_cost.png",dpi=160)
