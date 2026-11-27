# Stage 2 first-pass results pictures for the 2026-11-24 "Research Update" section of the user's Research Slides deck.
# Run: /Users/michaelr808/Desktop/research/research26-27/vis-aria-depth/.venv/bin/python make_update_figures.py
# Numbers (checked 2026-11-24 against origin/main 7fa6c00):
#  ours, clean LIBERO (2,000 tries each, one training seed, eval seed 41): none 92.55 (stage 1 README); DINOv3 85.7, C-RADIOv4 76.6, SigLIP 2 72.9
#    (pairings LOG 2026-11-23 entries; read only as a working gate, no verdict)
#  ours, LIBERO-Plus no-encoder model: 50.83 = mean of eval seeds 41/42/43 (50.229, 48.136, 54.128), SD 3.04 (pairings LOG 2026-11-22 "outcome READ"; 30,090 tries)
#    by category: layout 72.15, language 69.66, light 68.97, robot 57.16, noise 38.35, camera 26.16, background 20.57 (same entry)
#  paper, clean LIBERO (App. D.1 Table 8, "LIBERO Avg."): VAE-only 97.9, DINOv3 98.4, SigLIP 2 98.5, C-RADIOv4 98.2
#    (direction LOG.md lines 1863 and 2027, read from the PDF text; the PDF is not in the repo, not re-read today). The pairings LOG 2026-11-23
#    line "The paper reports no clean number to set beside these" disagrees; it is true only for pairs (PLAN line 40).
#  paper, LIBERO-Plus VAE-only: total 74.7 (sd 0.5); camera 51.2, robot 77.8, language 91.1, light 94.3, background 62.0, noise 66.6, layout 82.4
#    (literature/liu2026what-table1-single-source.csv, Table 1, checked cell by cell against arXiv HTML 2026-10-18)
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
HERE = os.path.dirname(os.path.abspath(__file__))
OURS, PAPER, INK, GREY = "#d9480f", "#1f5fa8", "#1a1a1a", "#555555"
plt.rcParams.update({"font.family": "sans-serif", "text.parse_math": False})

# ---------- 1: ours vs paper
fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
fig.text(0.03, 0.955, "Stage 2, first pass: six setups trained once each (one random seed). Our model is the paper's cut to 8 of its 30 layers.", fontsize=16, color=GREY, va="top")
fig.text(0.03, 0.905, "Our model works, but it does not behave like the paper's.", fontsize=27, fontweight="bold", color=INK, va="top")
ax = fig.add_axes((0.06, 0.2, 0.52, 0.55))
names = ["No extra\nencoder", "DINOv3", "C-RADIOv4", "SigLIP 2"]
ours = [92.55, 85.7, 76.6, 72.9]; paper = [97.9, 98.4, 98.2, 98.5]
w = 0.36
for i in range(4):
    ax.bar(i - w/2, ours[i], w*0.94, color=OURS)
    ax.bar(i + w/2, paper[i], w*0.94, color=PAPER)
    ax.text(i - w/2, ours[i] + 1, (f"{ours[i]:.2f}" if i == 0 else f"{ours[i]:.1f}"), ha="center", va="bottom", fontsize=17, fontweight="bold", color=OURS)
    ax.text(i + w/2, paper[i] + 1, f"{paper[i]:.1f}", ha="center", va="bottom", fontsize=17, fontweight="bold", color=PAPER)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=16)
ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.tick_params(axis="y", labelsize=13)
ax.set_ylabel("Tasks finished (%)", fontsize=15)
ax.set_title("Clean scenes (LIBERO)", fontsize=20, fontweight="bold", loc="left", pad=12)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(color=OURS, label="Ours (8 layers)"), Patch(color=PAPER, label="Paper (30 layers)")], fontsize=14, frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0))
ax2 = fig.add_axes((0.69, 0.2, 0.26, 0.55))
ax2.bar(-0.2, 50.83, 0.36, color=OURS); ax2.bar(0.2, 74.7, 0.36, color=PAPER)
ax2.text(-0.2, 51.8, "50.8", ha="center", va="bottom", fontsize=17, fontweight="bold", color=OURS)
ax2.text(0.2, 75.7, "74.7", ha="center", va="bottom", fontsize=17, fontweight="bold", color=PAPER)
ax2.set_xticks([0]); ax2.set_xticklabels(["No extra encoder"], fontsize=16)
ax2.set_xlim(-0.6, 0.6); ax2.set_ylim(0, 112); ax2.set_yticks([0, 25, 50, 75, 100]); ax2.tick_params(axis="y", labelsize=13)
ax2.set_title("Disturbed scenes (LIBERO-Plus)", fontsize=20, fontweight="bold", loc="left", pad=12)
for s in ("top", "right"): ax2.spines[s].set_visible(False)
fig.text(0.69, 0.145, "Encoder models on disturbed scenes: still running.", fontsize=14.5, color=INK, fontweight="bold", va="top")
fig.text(0.03, 0.075, "One training run per setup, so these are descriptions, not conclusions. Clean: 2,000 tries each; the encoder bars are only a working check.\n"
         "Disturbed: 30,090 tries = 3 passes of the same trained model (ours varies +-3.0 between passes, the paper's +-0.5). The two pairs are trained but not tested yet; the paper reports no clean score for pairs.\n"
         "Paper: Liu et al. 2026, App. D Table 8 (clean) and Table 1 (disturbed), one trained model per setup.",
         fontsize=11.5, color=GREY, va="top", linespacing=1.45)
p = os.path.join(HERE, "results-vs-paper.png"); fig.savefig(p, dpi=200, facecolor="white"); plt.close(fig); print("wrote", p)

# ---------- 2: by disturbance type
cats = ["Background textures", "Camera viewpoints", "Sensor noise", "Robot start poses", "Language changes", "Lighting", "Object layout"]
o = [20.57, 26.16, 38.35, 57.16, 69.66, 68.97, 72.15]
pp = [62.0, 51.2, 66.6, 77.8, 91.1, 94.3, 82.4]
order = sorted(range(7), key=lambda i: pp[i] - o[i], reverse=True)
cats = [cats[i] for i in order]; o = [o[i] for i in order]; pp = [pp[i] for i in order]
fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
fig.text(0.03, 0.955, "No-extra-encoder model on LIBERO-Plus, split by what was changed in the scene (sorted by the size of the gap)", fontsize=16, color=GREY, va="top")
fig.text(0.03, 0.905, "The biggest gap is when the background changes.", fontsize=27, fontweight="bold", color=INK, va="top")
ax = fig.add_axes((0.2, 0.16, 0.74, 0.62))
h = 0.36
for k in range(7):
    y = 6 - k
    ax.barh(y + h/2, o[k], h*0.94, color=OURS)
    ax.barh(y - h/2, pp[k], h*0.94, color=PAPER)
    ax.text(o[k] + 0.8, y + h/2, f"{o[k]:.1f}", va="center", fontsize=15, fontweight="bold", color=OURS)
    ax.text(pp[k] + 0.8, y - h/2, f"{pp[k]:.1f}", va="center", fontsize=15, fontweight="bold", color=PAPER)
    ax.text(112, y, f"-{pp[k]-o[k]:.0f}", va="center", ha="right", fontsize=17, fontweight="bold", color=INK)
ax.text(112, 6.85, "gap (points)", ha="right", va="bottom", fontsize=13, color=GREY)
ax.set_yticks(range(7)); ax.set_yticklabels(cats[::-1], fontsize=17)
ax.set_xlim(0, 113); ax.set_ylim(-0.6, 7.1); ax.set_xticks([0, 25, 50, 75, 100]); ax.tick_params(axis="x", labelsize=13)
ax.set_xlabel("Tasks finished (%)", fontsize=15)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(color=OURS, label="Ours (8 layers)"), Patch(color=PAPER, label="Paper (30 layers)")], fontsize=14, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0))
fig.text(0.03, 0.06, "Both are the model with no extra encoder, one trained run each. Ours: 30,090 tries = 3 passes of the same trained model, different random starts; category sizes differ (3,228 to 4,803). Total: ours 50.8, paper 74.7.\n"
         "Camera changes are also very low for us (26.2). Why the gap is largest there is not tested; our guess is that a model with 8 of 30 layers is less robust to those changes. Paper: Liu et al. 2026, Table 1.",
         fontsize=11.5, color=GREY, va="top", linespacing=1.45)
p = os.path.join(HERE, "disturbance-gaps.png"); fig.savefig(p, dpi=200, facecolor="white"); plt.close(fig); print("wrote", p)
