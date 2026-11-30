
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"]=False
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
import sys
out=sys.argv[1]
INK="#222"; BLUE="#1f5fa8"; ORG="#d9480f"; GRN="#2a8a4a"; GRY="#555555"; RED="#c0392b"
def canvas(title):
    fig=plt.figure(figsize=(19.2,10.8)); fig.suptitle(title,fontsize=32,fontweight="bold",y=0.95)
    ax=fig.add_axes([0.03,0.04,0.94,0.82]); ax.set_xlim(0,100); ax.set_ylim(0,60); ax.axis("off"); return fig,ax
def box(ax,x,y,w,h,head,body,c,fs=22,bfs=19,fill="white",ls="-"):
    ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec=c,lw=4,ls=ls))
    ax.text(x+1.2,y+h-1.5,head,fontsize=fs,fontweight="bold",color=c,va="top")
    if body: ax.text(x+1.2,y+h-5.0,body,fontsize=bfs,color=INK,va="top",linespacing=1.45)
def arrow(ax,a,b,c=INK):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=38,lw=3.5,color=c))

# 30 motivation: see vs hear
fig,ax=canvas("Why add ears?")
for k,(x0,title,hear) in enumerate([(1,"Today: eyes only",False),(51,"Our idea: eyes and ears",True)]):
    ax.add_patch(Rectangle((x0,12),48,38,fill=False,ec=INK,lw=4))
    ax.add_patch(Rectangle((x0+22,12),2.2,24,color="#555"))
    ax.add_patch(Circle((x0+7,28),1.8,color=BLUE)); ax.text(x0+7,23,"agent",ha="center",fontsize=20,color=BLUE)
    ax.add_patch(Circle((x0+40,28),1.8,color=ORG)); ax.text(x0+40,23,"sounding\nobject",ha="center",fontsize=20,color=ORG,va="top")
    for r_ in (4,6,8): ax.add_patch(Circle((x0+40,28),r_,fill=False,ec=ORG,lw=1.6,alpha=0.5))
    ax.text(x0+24,54,title,ha="center",fontsize=26,fontweight="bold")
    if hear:
        ax.add_patch(FancyArrowPatch((x0+34,36),(x0+12,36),connectionstyle="arc3,rad=0.35",arrowstyle="-|>",mutation_scale=34,lw=3.5,color=GRN))
        ax.text(x0+24,41,"sound reaches\nover the wall",ha="center",fontsize=19,color=GRN)
    else:
        ax.text(x0+14,18,"cannot see the object",ha="center",fontsize=19,color=GRY)
ax.text(50,5,"Wan 2.2 navigation models we found: no audio. Where audio was tried in navigation, it helped (NaVLA2).",ha="center",fontsize=18,color=GRY)
fig.savefig(out+"/30_motivation.png",dpi=100); plt.close(fig)

# 31 related works
fig,ax=canvas("What others did, and what is missing")
cards=[("NaVLA2","Navigates with audio.\nSpatial beat one-channel,\nbut encoders differ",BLUE),("RMS-AQA","Questions about where\nsounds come from.\nHearing, not acting",GRY),("SAIL","Language model that hears\nspatial audio.\nUnderstanding, not acting",GRY),("DeepASA","Finds and separates\nsounds in a scene.\nAnalysis, not acting",GRY),("WNM-3D","Navigates (a world\naction model).\nNo audio",BLUE)]
for i,(h,b,c) in enumerate(cards):
    box(ax,1+i*20,24,18.5,28,h,b,c,bfs=15.5,fs=21)
box(ax,1,3,98,16,"Missing: our test","Same encoder, three versions (no audio, one-channel, spatial), inside a world action model,\nsplit by whether the target is visible at the start",ORG,fs=24,bfs=21,ls="--")
fig.savefig(out+"/31_related_works.png",dpi=100); plt.close(fig)

# 32 experiments
fig,ax=canvas("The experiment")
steps=[("1  Episodes","A sound plays\nfrom a target",BLUE),("2  Label","Target visible at\nstart, or hidden",BLUE),("3  Train","Three versions:\nnone, one-channel,\nspatial",ORG),("4  Test","Same episodes\non each version",GRN)]
for i,(h,b,c) in enumerate(steps):
    x=1+i*25; box(ax,x,26,22,26,h,b,c,bfs=20)
    if i<3: arrow(ax,(x+22.4,39),(x+24.6,39))
box(ax,1,4,98,16,"Later (question 2)","Swap in other audio encoders and see whether the one that ranks better\non a spatial audio benchmark also navigates better",GRY,fs=22,bfs=20,ls="--")
fig.savefig(out+"/32_experiment.png",dpi=100); plt.close(fig)

# 33 questions
fig,ax=canvas("Questions for you")
qs=[("Cost","Does training fit\nthe 200 dollars?",ORG),("Sound engine","Using it outside Habitat:\nstill not using\nSoundSpaces 2.0?",BLUE),("Long-form","What does it mean\nfor this work?",GRN),("The paper","What does it have\nto show?",GRY),("Our question","Is it the right\nresearch question?",RED)]
for i,(h,b,c) in enumerate(qs):
    box(ax,1+i*20,20,18.5,30,h,b,c,bfs=18,fs=22)
fig.savefig(out+"/33_questions.png",dpi=100); plt.close(fig)
