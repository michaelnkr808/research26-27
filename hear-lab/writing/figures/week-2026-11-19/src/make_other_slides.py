
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import sys
out=sys.argv[1]
INK="#222"; BLUE="#2a6fdb"; ORG="#e07b00"; GRY="#888"; GRN="#2e9e5b"; RED="#c0392b"

def canvas(title):
    fig=plt.figure(figsize=(19.2,10.8))
    fig.suptitle(title,fontsize=30,fontweight="bold",y=0.96)
    ax=fig.add_axes([0.03,0.04,0.94,0.82]); ax.set_xlim(0,100); ax.set_ylim(0,60); ax.axis("off")
    return fig,ax
def box(ax,x,y,w,h,head,body,c,fs=20,bfs=17,fill="white"):
    ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec=c,lw=3.5))
    ax.text(x+1.2,y+h-1.6,head,fontsize=fs,fontweight="bold",color=c,va="top")
    ax.text(x+1.2,y+h-5.0,body,fontsize=bfs,color=INK,va="top",linespacing=1.5)
def arrow(ax,a,b,c=INK):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=35,lw=3,color=c))
def save(fig,name): fig.savefig(out+"/"+name,dpi=100); plt.close(fig)

# 1 where we are
fig,ax=canvas("Spatial audio for world action models: where we are")
box(ax,2,22,29,30,"Done","Literature survey\nCheck of what is already published\nCheck of the simulator problem",GRN)
box(ax,35,22,29,30,"Not done","No experiment run yet\nNo data rendered\nNo cost measured",RED)
box(ax,68,22,29,30,"Today","Pick one research question\nAgree the base model\nAgree the setting",BLUE)
ax.text(50,10,"This is a decision meeting, not a results meeting.",fontsize=22,ha="center",color=INK)
save(fig,"00_where.png")

# 2 gap
fig,ax=canvas("What is already known, and what is new")
box(ax,2,22,29,30,"Already known","Audio beats no audio in\nnavigation (several papers).\nNaVLA2: spatial beat one-channel,\nbut with different encoders,\nso not a controlled test",GRN,bfs=16)
box(ax,35,22,29,30,"Close, but not this","A small world model with\naudio helped a navigation\nagent. No one-channel\ncomparison.",ORG,bfs=16)
box(ax,68,22,29,30,"Not found","Same encoder: no audio vs\none-channel vs spatial, in a\nbig pretrained video model,\nsplit by whether the target\nis visible at the start",RED,bfs=16)
ax.text(50,10,"'Not found' means our searches did not find it.\nIt is not proof that nobody has done it.",fontsize=20,ha="center",color=INK,linespacing=1.5)
save(fig,"01_gap.png")

# 4 question 2
fig,ax=canvas("Question 2: add an encoder comparison")
for i,(n,c) in enumerate([("Encoder A",BLUE),("Encoder B",ORG),("Encoder C",GRN)]):
    y=44-i*11
    ax.add_patch(Rectangle((2,y),20,8,fc="white",ec=c,lw=3.5)); ax.text(12,y+4,n,fontsize=20,ha="center",va="center",color=c,fontweight="bold")
    arrow(ax,(22.5,y+4),(35,30))
ax.add_patch(Rectangle((35,22),22,16,fc="#eef3fb",ec=INK,lw=3.5)); ax.text(46,30,"Same navigation\nmodel, retrained\nper encoder",fontsize=19,ha="center",va="center")
arrow(ax,(57.5,30),(68,30))
ax.add_patch(Rectangle((68,22),29,16,fc="white",ec=INK,lw=3.5)); ax.text(82.5,30,"Does the encoder that\nranks higher also\nnavigate better?",fontsize=19,ha="center",va="center")
box(ax,2,2,46,12,"Needs","A benchmark to rank the encoders by.\nRMS-AQA was that, and it is parked.",RED,fs=18,bfs=16)
box(ax,52,2,45,12,"Costs","Every extra encoder is another training run.",ORG,fs=18,bfs=16)
save(fig,"02_question2.png")

# 5 where I need the PI
fig,ax=canvas("Where I need your view")
box(ax,2,22,29,30,"RMS-AQA","Parked for now.\nI could not see how the\nbaseline connects to the\nworld action model.\nTell me if you want it back.",ORG)
box(ax,35,22,29,30,"Base model","WNM-3D: a Wan 2.2\nnavigation model.\nAlternative: UniWAM,\nwhich already runs in\nthe audio simulator.",BLUE)
box(ax,68,22,29,30,"Setting","Navigation, not\nrobot-arm manipulation.",GRN)
ax.text(50,10,"None of these is decided yet. These are my positions.",fontsize=22,ha="center")
save(fig,"03_pi.png")

# 6 simulator gap
fig,ax=canvas("The simulator gap")
ax.add_patch(Rectangle((2,30),30,20,fc="white",ec=BLUE,lw=3.5)); ax.text(17,42,"WNM-3D's own simulator",fontsize=20,fontweight="bold",color=BLUE,ha="center"); ax.text(17,36,"(GN-Bench)\nreleased code runs here",fontsize=17,ha="center",va="center")
ax.add_patch(Rectangle((68,30),30,20,fc="white",ec=ORG,lw=3.5)); ax.text(83,42,"Audio simulator",fontsize=20,fontweight="bold",color=ORG,ha="center"); ax.text(83,36,"SoundSpaces 2.0\nruns only inside Habitat",fontsize=17,ha="center",va="center")
ax.text(50,40,"different programs",fontsize=20,ha="center",color=RED,fontweight="bold"); 
ax.add_patch(FancyArrowPatch((33,38),(67,38),arrowstyle="<|-|>",mutation_scale=30,lw=3,color=RED,ls="--"))
ax.text(50,23,"To bridge them, four things would have to be built:",fontsize=19,ha="center")
for i,t in enumerate(["Habitat client\nfor the model","Action\nconverter","Audio-visual\ntraining data","Target-visible\nflag"]):
    x=2+i*24.5; ax.add_patch(Rectangle((x,8),22,12,fc="#f6f6f6",ec=INK,lw=2.5)); ax.text(x+11,14,t,fontsize=18,ha="center",va="center")
ax.text(50,3,"Also unknown: do the released weights work in Habitat scenes? UniWAM already runs in Habitat, but has no audio.",fontsize=16,ha="center")
save(fig,"04_gap.png")

# 7 budget
fig,ax=canvas("Budget and plan")
steps=[("1. Render data","Audio-visual navigation\nepisodes in Habitat"),("2. Train","Start from released\nweights, train the\nadded audio part"),("3. Test","Three versions,\ntarget visible vs hidden")]
for i,(h,b) in enumerate(steps):
    x=2+i*33; box(ax,x,24,28,26,h,b,BLUE)
    if i<2: arrow(ax,(x+28.3,37),(x+32.7,37))
box(ax,2,2,46,14,"$200 available","Goes to a first training run.",GRN,fs=18,bfs=16)
box(ax,52,2,45,14,"Not costed yet","Nothing timed, so I do not know if it fits.\nI would ask for more once I have a timing.",RED,fs=18,bfs=16)
save(fig,"05_budget.png")

# 8 decisions
fig,ax=canvas("Decisions for today")
for i,(h,b,c) in enumerate([("1","Question 1 or Question 2?\n(I would start with Question 1.)",BLUE),("2","WNM-3D or UniWAM\nas the base model?",ORG),("3","Is it fine to park RMS-AQA?",GRN)]):
    x=2+i*33; box(ax,x,20,28,30,h,b,c,fs=34,bfs=20)
save(fig,"06_decisions.png")
