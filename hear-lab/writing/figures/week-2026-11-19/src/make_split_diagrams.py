
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
import sys
out=sys.argv[1]
INK="#222"; BLUE="#2a6fdb"; ORG="#e07b00"; GRY="#888"; GRN="#2e9e5b"

def room(ax, agent, target, visible, title):
    ax.set_xlim(0,10); ax.set_ylim(0,8); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0.2,0.2),9.6,7.6,fill=False,lw=3,ec=INK))
    if not visible:
        ax.add_patch(Rectangle((4.6,0.2),0.8,5.2,color="#555"))
        ax.text(5.0,5.9,"wall",ha="center",fontsize=18,color="#555")
    ax.add_patch(Circle(agent,0.5,color=BLUE)); ax.text(agent[0],agent[1]-1.1,"agent",ha="center",fontsize=20,color=BLUE)
    ax.add_patch(Circle(target,0.5,color=ORG)); ax.text(target[0],target[1]-1.1,"sounding\nobject",ha="center",fontsize=20,color=ORG)
    for r_ in (1.0,1.5,2.0):
        ax.add_patch(Circle(target,r_,fill=False,ec=ORG,lw=1.6,alpha=0.5))
    if visible:
        ax.add_patch(FancyArrowPatch((agent[0]+0.6,agent[1]),(target[0]-0.6,target[1]),arrowstyle="-",ls="--",lw=2,color=GRN))
        ax.text(4.5,agent[1]+0.7,"line of sight",ha="center",fontsize=18,color=GRN)
    ax.set_title(title,fontsize=26,fontweight="bold",color=INK,pad=14)

# rooms only
fig=plt.figure(figsize=(19.2,10.8))
fig.suptitle("Same room, same sound. Can the agent see the target?",fontsize=32,fontweight="bold",y=0.95)
a1=fig.add_axes([0.03,0.08,0.45,0.75]); room(a1,(1.5,3.5),(7.4,3.5),True,"Target visible at start")
a2=fig.add_axes([0.52,0.08,0.45,0.75]); room(a2,(1.5,3.5),(7.4,3.5),False,"Target hidden at start")
fig.savefig(out+"/10_rooms.png",dpi=100); plt.close(fig)

# versions + scorecard
fig=plt.figure(figsize=(19.2,10.8))
fig.suptitle("Three versions of one model, scored on two kinds of episode",fontsize=32,fontweight="bold",y=0.95)
ax=fig.add_axes([0.03,0.05,0.94,0.80]); ax.set_xlim(0,100); ax.set_ylim(0,60); ax.axis("off")
rows=[("No audio","hears nothing",GRY),("One-channel audio","hears a sound, not where from",ORG),("Spatial audio","hears which way it came from",GRN)]
ax.text(40,53,"Target visible",ha="center",fontsize=24,fontweight="bold"); ax.text(55,53,"Target hidden",ha="center",fontsize=24,fontweight="bold")
ax.text(1,53,"Version",fontsize=24,fontweight="bold")
for i,(n,d,c) in enumerate(rows):
    y=36-i*17
    ax.add_patch(Rectangle((1,y),62,14,fc="white",ec=c,lw=4))
    ax.text(2,y+10,n,fontsize=24,fontweight="bold",color=c,va="center")
    ax.text(2,y+4.5,d,fontsize=19,va="center")
    for j in range(2):
        ax.add_patch(Rectangle((33.5+j*15,y+2),13,10,fc="#f3f3f3",ec="#bbb",lw=2))
        ax.text(40+j*15,y+7,"not run yet",ha="center",va="center",fontsize=17,color="#999")
ax.add_patch(Rectangle((66,10),33,40,fc="#fafafa",ec="#ccc",lw=2))
ax.text(67.5,46,"What we measure",fontsize=24,fontweight="bold",va="top")
ax.text(67.5,40,"How often the model reaches\nthe sounding object.",fontsize=21,va="top",linespacing=1.5)
ax.text(67.5,28,"What I expect (a guess):",fontsize=22,fontweight="bold",va="top")
ax.text(67.5,23,"Visible: audio adds little.\nHidden: spatial best,\none-channel in between,\nno audio worst.",fontsize=21,va="top",linespacing=1.5)
fig.savefig(out+"/11_versions_scorecard.png",dpi=100); plt.close(fig)

# method flow
fig=plt.figure(figsize=(19.2,10.8))
fig.suptitle("How the model would work",fontsize=32,fontweight="bold",y=0.95)
ax=fig.add_axes([0.03,0.05,0.94,0.80]); ax.set_xlim(0,100); ax.set_ylim(0,60); ax.axis("off")
def b(x,y,w,h,t,c,fs=21):
    ax.add_patch(Rectangle((x,y),w,h,fc="white",ec=c,lw=4)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,color=INK,linespacing=1.4)
def ar(a,c2): ax.add_patch(FancyArrowPatch(a,c2,arrowstyle="-|>",mutation_scale=38,lw=3.5,color=INK))
b(1,36,18,12,"Camera view",BLUE); b(1,12,18,12,"Sound",ORG)
b(30,12,20,12,"Audio encoder\n(the part we add)",ORG)
b(58,22,22,16,"Wan 2.2 navigation\nworld action model\n(WNM-3D)",BLUE)
b(88,22,11,16,"Next\nmoves",GRN)
ar((19.5,42),(57.5,32)); ar((19.5,18),(29.5,18)); ar((50.5,18),(57.5,27)); ar((80.5,30),(87.5,30))
ax.text(50,5,"The three versions change only the sound input:\nnone, one channel, or spatial. Everything else stays the same.",ha="center",fontsize=21,linespacing=1.5)
fig.savefig(out+"/12_method.png",dpi=100); plt.close(fig)
