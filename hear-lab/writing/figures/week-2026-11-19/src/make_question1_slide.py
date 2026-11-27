
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
import sys
out=sys.argv[1]
INK="#222"; BLUE="#2a6fdb"; ORG="#e07b00"; GRY="#888"; GRN="#2e9e5b"

def room(ax, agent, target, visible, title):
    ax.set_xlim(0,10); ax.set_ylim(0,8); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0.2,0.2),9.6,7.6,fill=False,lw=2.5,ec=INK))
    if not visible:
        ax.add_patch(Rectangle((4.6,0.2),0.8,5.2,color="#555"))  # wall
        ax.text(5.0,5.9,"wall",ha="center",fontsize=11,color="#555")
    ax.add_patch(Circle(agent,0.45,color=BLUE)); ax.text(agent[0],agent[1]-1.0,"agent",ha="center",fontsize=12,color=BLUE)
    ax.add_patch(Circle(target,0.45,color=ORG)); ax.text(target[0],target[1]-1.0,"sounding\nobject",ha="center",fontsize=12,color=ORG)
    for r_ in (0.9,1.4,1.9):
        ax.add_patch(Circle(target,r_,fill=False,ec=ORG,lw=1.2,alpha=0.5))
    if visible:
        ax.add_patch(FancyArrowPatch((agent[0]+0.5,agent[1]),(target[0]-0.5,target[1]),arrowstyle="-",ls="--",lw=1.5,color=GRN))
        ax.text(5.0,agent[1]+0.6,"line of sight",ha="center",fontsize=11,color=GRN)
    ax.set_title(title,fontsize=16,fontweight="bold",color=INK,pad=10)

fig=plt.figure(figsize=(19.2,10.8))
fig.suptitle("Question 1: how much does direction add, and when?",fontsize=28,fontweight="bold",y=0.97)

ax1=fig.add_axes([0.03,0.42,0.30,0.45]); room(ax1,(1.5,3.5),(7.4,3.5),True,"Case A: target visible at start")
ax2=fig.add_axes([0.35,0.42,0.30,0.45]); room(ax2,(1.5,3.5),(7.4,3.5),False,"Case B: target hidden at start")

# panel 3: what each version hears
ax3=fig.add_axes([0.68,0.42,0.30,0.45]); ax3.axis("off"); ax3.set_xlim(0,10); ax3.set_ylim(0,8.4)
ax3.set_title("Three versions, same audio encoder",fontsize=16,fontweight="bold",pad=10)
rows=[("No audio","hears nothing",GRY,5.6),("One-channel audio","hears a sound, not where from",ORG,3.2),("Spatial audio","hears which way it came from",GRN,0.8)]
for name,desc,c,y in rows:
    ax3.add_patch(Rectangle((0.2,y),9.6,1.9,fc="white",ec=c,lw=3))
    ax3.text(0.6,y+1.2,name,fontsize=17,fontweight="bold",color=c,va="center")
    ax3.text(0.6,y+0.55,desc,fontsize=14,color=INK,va="center")

# bottom: empty scorecard
ax4=fig.add_axes([0.08,0.05,0.55,0.30]); ax4.axis("off"); ax4.set_xlim(0,12); ax4.set_ylim(0,6)
ax4.set_title("What we would measure: how often it reaches the object",fontsize=16,fontweight="bold",pad=8,loc="left")
cols=["Target visible","Target hidden"]
for j,cn in enumerate(cols): ax4.text(6.2+j*3.0,5.3,cn,ha="center",fontsize=14,fontweight="bold")
for i,(name,_,c,_) in enumerate(rows):
    y=3.6-i*1.6
    ax4.text(0.2,y+0.5,name,fontsize=14,color=c,fontweight="bold",va="center")
    for j in range(2):
        ax4.add_patch(Rectangle((4.9+j*3.0,y),2.6,1.1,fc="#f3f3f3",ec="#bbb",lw=1.5))
        ax4.text(6.2+j*3.0,y+0.55,"not run yet",ha="center",va="center",fontsize=13,color="#999")
ax5=fig.add_axes([0.67,0.05,0.31,0.30]); ax5.axis("off")
ax5.text(0,0.88,"What I expect (a guess, not a result)",fontsize=15,fontweight="bold",va="top")
ax5.text(0,0.66,"Visible target: audio adds little.\nHidden target: spatial audio should help most,\none-channel audio only a little.\nSpatial beating one-channel would not be\nsurprising. The new part is the controlled\ntest and the visible vs hidden split.",fontsize=15,va="top",linespacing=1.5)
fig.savefig(out,dpi=100)
