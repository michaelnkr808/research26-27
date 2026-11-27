
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"]=False
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import sys
out=sys.argv[1]
INK="#222"; BLUE="#1f5fa8"; ORG="#d9480f"; GRN="#2a8a4a"; GRY="#555555"
def canvas(title):
    fig=plt.figure(figsize=(19.2,10.8)); fig.suptitle(title,fontsize=32,fontweight="bold",y=0.95)
    ax=fig.add_axes([0.03,0.04,0.94,0.82]); ax.set_xlim(0,100); ax.set_ylim(0,60); ax.axis("off"); return fig,ax
def box(ax,x,y,w,h,head,body,c,fs=22,bfs=19,fill="white",ls="-"):
    ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec=c,lw=4,ls=ls))
    ax.text(x+1.2,y+h-1.5,head,fontsize=fs,fontweight="bold",color=c,va="top")
    if body: ax.text(x+1.2,y+h-5.2,body,fontsize=bfs,color=INK,va="top",linespacing=1.45)
def arrow(ax,a,b,c=INK,ls="-"):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=38,lw=3.5,color=c,ls=ls))

# 20 route + checks
fig,ax=canvas("The route: WNM-3D's own simulator, plus sound")
box(ax,1,38,26,18,"WNM-3D's own\nsimulator","GN-Bench scenes",BLUE,bfs=18)
box(ax,37,38,26,18,"+ Sound engine","Works out what the\nagent hears at each spot",ORG,bfs=18)
box(ax,73,38,26,18,"+ Measured\nhead recording","So the two ears get\na timing cue",ORG,bfs=18)
arrow(ax,(27.5,47),(36.5,47)); arrow(ax,(63.5,47),(72.5,47))
box(ax,1,27,98,7,"","",GRY,ls="--")
ax.text(50,30.5,"Fallback if this breaks later: Habitat with SoundSpaces 2.0",fontsize=21,ha="center",va="center",color=GRY)
ax.text(1,22,"Three checks behind the decision",fontsize=24,fontweight="bold")
box(ax,1,2,31,17,"Engine runs","On a rented Linux\nmachine, on a real scene",GRN,bfs=18)
box(ax,35,2,31,17,"Timing cue","Default head model: ears differ\nin loudness, barely in timing.\nMeasured recording fixes it",ORG,bfs=17)
box(ax,69,2,30,17,"Target in view","About 1 in 5 test starts\nhas the target in view",BLUE,bfs=18)
fig.savefig(out+"/20_route_and_checks.png",dpi=100); plt.close(fig)

# 21 step 1 bars
fig=plt.figure(figsize=(19.2,10.8)); fig.suptitle("Step 1, reproduce the baseline: released model, no audio, no training",fontsize=32,fontweight="bold",y=0.95)
ax=fig.add_axes([0.1,0.16,0.85,0.62])
labs=["All episodes\n(1000)","Target visible\nat start (220)","Target not visible\nat start (780)"]
sr=[55.0,65.0,52.2]; lo=[51.9,58.5,48.7]; hi=[58.1,71.0,55.7]; cols=[GRY,BLUE,ORG]
for i in range(3):
    ax.bar(i,sr[i],color=cols[i],width=0.55)
    ax.errorbar(i,sr[i],yerr=[[sr[i]-lo[i]],[hi[i]-sr[i]]],color=INK,capsize=12,lw=3)
    ax.text(i,hi[i]+2.2,f"{sr[i]:.1f}",ha="center",fontsize=26,fontweight="bold")
ax.axhline(53.5,color=GRN,lw=3,ls="--"); ax.text(-0.58,54.6,"paper: 53.5",color=GRN,fontsize=21,ha="left",va="bottom")
ax.set_xticks(range(3)); ax.set_xticklabels(labs,fontsize=22); ax.set_ylim(0,85); ax.set_xlim(-0.6,2.6)
ax.set_ylabel("Success rate (%)",fontsize=22); ax.tick_params(axis="y",labelsize=18)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.text(0.5,0.05,"GN-Bench, unseen test split, first 1000 of 5000 episodes. Black lines: 95% interval. Paper number is over all 5000.",ha="center",fontsize=18,color=GRY)
fig.savefig(out+"/21_step1_bars.png",dpi=100); plt.close(fig)

# 22 steps
fig,ax=canvas("The plan: four steps, one at a time")
rungs=[("Step 1","Reproduce the baseline\n(released model,\nno training)","Done",GRN),("Step 2","Make the sound and\ncheck it (small set of\nepisodes, does the cue\npoint at the target)","Next",BLUE),("Step 3","Smallest training run\n(LoRA plus new\naudio modules)","",GRY),("Step 4","The three-version\ncomparison: no audio,\none channel, spatial","",GRY)]
for i,(h,b,st,c) in enumerate(rungs):
    x=1+i*25
    box(ax,x,18,23,36,h,b,c,fill=("#eaf6ee" if st=="Done" else "white"),bfs=18)
    if st: ax.text(x+11.5,20.5,st,fontsize=22,fontweight="bold",color=c,ha="center")
    if i<3: arrow(ax,(x+23.3,36),(x+24.7,36))
ax.text(50,7,"A step starts only when the one before it works.",fontsize=22,ha="center",color=INK)
fig.savefig(out+"/22_steps.png",dpi=100); plt.close(fig)

# 23 training and budget
fig,ax=canvas("Training cost and budget")
box(ax,1,26,46,28,"Full fine-tune","Does not fit one H200 as released.\nThe slow fallback costs too much\nfor our budget.",ORG,bfs=19)
box(ax,53,26,46,28,"LoRA plus new audio modules","The published recipe. Trains a small\nadded part, not the whole model.\nNothing timed for it yet.",GRN,bfs=19)
ax.text(1,20,"Vast.ai budget",fontsize=26,fontweight="bold")
ax.add_patch(Rectangle((1,8),98,8,fc="white",ec=INK,lw=3))
ax.add_patch(Rectangle((1,8),98*54/200,8,fc=BLUE,ec=INK,lw=3))
ax.text(1+98*54/200/2,12,"about 54 spent",ha="center",va="center",fontsize=22,color="white",fontweight="bold")
ax.text(1+98*(54/200+0.5*(1-54/200)),12,"about 146 left of 200 dollars",ha="center",va="center",fontsize=22,color=INK)
fig.savefig(out+"/23_training_budget.png",dpi=100); plt.close(fig)
