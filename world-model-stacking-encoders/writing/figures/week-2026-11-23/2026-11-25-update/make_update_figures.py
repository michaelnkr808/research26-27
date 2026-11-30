# Stage 2 pictures for the 2026-11-25 addition to the "Research Update" section of the user's Research Slides deck.
# They replace nothing: the 2026-11-24 pictures stay in ../2026-11-24-update/. New here: C-RADIOv4 alone on LIBERO-Plus.
# Run: /opt/homebrew/bin/python3.11 make_update_figures.py
# Numbers (checked 2026-11-25 against main 6bdff16):
#  ours, clean LIBERO (2,000 tries each, one training seed, eval seed 41): none 92.55; DINOv3 85.7, C-RADIOv4 76.6, SigLIP 2 72.9
#    (pairings LOG 2026-11-23 entries and its 2026-11-24 correction; a working gate, no verdict)
#  ours, LIBERO-Plus (30,090 tries, eval seeds 41/42/43, one training seed):
#    none 50.831, SD over eval seeds 3.04 (pairings LOG 2026-11-22 "outcome READ")
#      by category: layout 72.15, language 69.66, light 68.97, robot 57.16, noise 38.35, camera 26.16, background 20.57
#    c-radiov4 44.606, SD 1.245 (pairings LOG 2026-11-25, "Test-set use, outcome read")
#      by category: layout 60.24, light 59.55, language 51.70, robot 42.77, noise 41.72, background 33.21, camera 24.54
#    DINOv3 41.741 (eval seeds 49.970 / 34.536 / 40.718; pairings LOG 2026-11-25 "dinov3 LIBERO-Plus complete", main 75e2bd9; paper 84.0, table 1 CSV line 4). SigLIP 2: still running.
#    Pair DINOv3 + C-RADIOv4 clean LIBERO 83.5 (1,670 / 2,000, same LOG entry); paper has no clean score for pairs. Other pair: not finished.
#  paper, clean LIBERO (App. D.1 Table 8): VAE-only 97.9, DINOv3 98.4, SigLIP 2 98.5, C-RADIOv4 98.2 (direction LOG.md 2026-11-18, from the PDF text)
#  paper, LIBERO-Plus totals (Table 1): VAE-only 74.7, C-RADIOv4 83.5 (literature/liu2026what-table1-single-source.csv; stage 2 PLAN table)
#    by category, same csv: VAE-only background 62.0, noise 66.6, camera 51.2; C-RADIOv4 background 86.2, noise 86.6, camera 62.6
#    (C-RADIOv4 minus VAE-only: background +24.2, noise +20.0, camera +11.4, robot +3.2, light +3.0, layout +1.2, language +1.1; arithmetic)
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
HERE = os.path.dirname(os.path.abspath(__file__))
OURS, PAPER, BASE, INK, GREY = "#d9480f", "#1f5fa8", "#8c8c8c", "#1a1a1a", "#555555"
plt.rcParams.update({"font.family": "sans-serif", "text.parse_math": False})

# ---------- 1: ours vs paper, with C-RADIOv4 on disturbed scenes
fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
fig.text(0.03, 0.955, "Stage 2, first pass: six setups trained once each (one random seed). Our model is the paper's cut to 8 of its 30 layers.", fontsize=16, color=GREY, va="top")
fig.text(0.03, 0.905, "In the paper both encoders help on disturbed scenes. In our first runs they do not.", fontsize=27, fontweight="bold", color=INK, va="top")
ax = fig.add_axes((0.06, 0.2, 0.47, 0.55))
names = ["No extra\nencoder", "DINOv3", "C-RADIOv4", "SigLIP 2", "DINOv3 +\nC-RADIOv4"]
ours = [92.55, 85.7, 76.6, 72.9, 83.5]; paper = [97.9, 98.4, 98.2, 98.5, None]
w = 0.36
for i in range(5):
    ax.bar(i - w/2, ours[i], w*0.94, color=OURS)
    ax.text(i - w/2, ours[i] + 1, (f"{ours[i]:.2f}" if i == 0 else f"{ours[i]:.1f}"), ha="center", va="bottom", fontsize=15, fontweight="bold", color=OURS)
    if paper[i] is None:
        ax.text(i + 0.03, 4, "paper: no\nclean score\nfor pairs", ha="left", va="bottom", fontsize=11.5, color=GREY)
        continue
    ax.bar(i + w/2, paper[i], w*0.94, color=PAPER)
    ax.text(i + w/2, paper[i] + 1, f"{paper[i]:.1f}", ha="center", va="bottom", fontsize=15, fontweight="bold", color=PAPER)
ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=14)
ax.set_xlim(-0.6, 4.75); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.tick_params(axis="y", labelsize=13)
ax.set_ylabel("Tasks finished (%)", fontsize=15)
ax.set_title("Clean scenes (LIBERO)", fontsize=20, fontweight="bold", loc="left", pad=12)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(color=OURS, label="Ours (8 layers)"), Patch(color=PAPER, label="Paper (30 layers)")], fontsize=14, frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0))
ax2 = fig.add_axes((0.62, 0.2, 0.34, 0.55))
o2 = [50.83, 41.74, 44.61]; p2 = [74.7, 84.0, 83.5]
for i in range(3):
    ax2.bar(i - w/2, o2[i], w*0.94, color=OURS)
    ax2.bar(i + w/2, p2[i], w*0.94, color=PAPER)
    ax2.text(i - w/2, o2[i] + 1, f"{o2[i]:.1f}", ha="center", va="bottom", fontsize=16, fontweight="bold", color=OURS)
    ax2.text(i + w/2, p2[i] + 1, f"{p2[i]:.1f}", ha="center", va="bottom", fontsize=16, fontweight="bold", color=PAPER)
ax2.set_xticks([0, 1, 2]); ax2.set_xticklabels(["No extra\nencoder", "DINOv3", "C-RADIOv4"], fontsize=14)
ax2.set_xlim(-0.6, 2.6); ax2.set_ylim(0, 112); ax2.set_yticks([0, 25, 50, 75, 100]); ax2.tick_params(axis="y", labelsize=13)
ax2.set_title("Disturbed scenes (LIBERO-Plus)", fontsize=20, fontweight="bold", loc="left", pad=12)
for s in ("top", "right"): ax2.spines[s].set_visible(False)
fig.text(0.62, 0.115, "Paper: DINOv3 adds 9.3 points, C-RADIOv4 8.8.\nOurs: 9.1 and 6.2 points lower. SigLIP 2: still running.", fontsize=14.5, color=INK, fontweight="bold", va="top", linespacing=1.4)
fig.text(0.03, 0.115, "One training run per setup, so these are descriptions, not conclusions, and not evidence that encoders hurt.\n"
         "Clean: 2,000 tries each; the encoder bars are only a working check. Disturbed: 30,090 tries (3 passes of one trained model).\n"
         "One pair (DINOv3 + C-RADIOv4) is tested on clean scenes only; the other pair, and both pairs on disturbed scenes, are not tested yet.\n"
         "Our model is 8 of the paper's 30 layers, so this is not a failed copy of the paper's model.\n"
         "Paper: Liu et al. 2026, App. D Table 8 (clean) and Table 1 (disturbed), one trained model per setup.",
         fontsize=11.5, color=GREY, va="top", linespacing=1.45)
p = os.path.join(HERE, "results-vs-paper.png"); fig.savefig(p, dpi=200, facecolor="white"); plt.close(fig); print("wrote", p)

# ---------- 2: ours only, no encoder vs C-RADIOv4, by disturbance type
cats = ["Object layout", "Language changes", "Lighting", "Robot start poses", "Sensor noise", "Camera viewpoints", "Background textures"]
none = [72.15, 69.66, 68.97, 57.16, 38.35, 26.16, 20.57]
crad = [60.24, 51.70, 59.55, 42.77, 41.72, 24.54, 33.21]
order = sorted(range(7), key=lambda i: crad[i] - none[i], reverse=True)
cats = [cats[i] for i in order]; none = [none[i] for i in order]; crad = [crad[i] for i in order]
fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
fig.text(0.03, 0.955, "Our model on LIBERO-Plus, with and without C-RADIOv4, split by what was changed in the scene (one training run each)", fontsize=16, color=GREY, va="top")
fig.text(0.03, 0.905, "C-RADIOv4 helps when the background changes and costs elsewhere.", fontsize=27, fontweight="bold", color=INK, va="top")
ax = fig.add_axes((0.2, 0.17, 0.74, 0.61))
h = 0.36
for k in range(7):
    y = 6 - k
    ax.barh(y + h/2, none[k], h*0.94, color=BASE)
    ax.barh(y - h/2, crad[k], h*0.94, color=OURS)
    ax.text(none[k] + 0.8, y + h/2, f"{none[k]:.1f}", va="center", fontsize=15, fontweight="bold", color=GREY)
    ax.text(crad[k] + 0.8, y - h/2, f"{crad[k]:.1f}", va="center", fontsize=15, fontweight="bold", color=OURS)
    dlt = crad[k] - none[k]
    ax.text(100, y, f"{dlt:+.0f}", va="center", ha="right", fontsize=17, fontweight="bold", color=("#2a8a4a" if dlt > 0 else INK))
ax.text(100, 6.85, "change (points)", ha="right", va="bottom", fontsize=13, color=GREY)
ax.set_yticks(range(7)); ax.set_yticklabels(cats[::-1], fontsize=17)
ax.set_xlim(0, 101); ax.set_ylim(-0.6, 7.1); ax.set_xticks([0, 25, 50, 75, 100]); ax.tick_params(axis="x", labelsize=13)
ax.set_xlabel("Tasks finished (%)", fontsize=15)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(color=BASE, label="Ours, no extra encoder"), Patch(color=OURS, label="Ours, with C-RADIOv4")], fontsize=14, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0))
fig.text(0.03, 0.085, "Both are our 8-layer model, one training run each. 30,090 tries = 3 passes of the same trained model, different random starts; category sizes differ (3,228 to 4,803). Totals: no encoder 50.8, C-RADIOv4 44.6 (paper: 74.7, 83.5).\n"
         "In the paper too, C-RADIOv4's two largest gains are on backgrounds (+24) and sensor noise (+20). With one run per setup we cannot say how much of any bar's change is the encoder\n"
         "and how much is run-to-run luck. Why the encoder models score lower is being checked; nothing here shows that encoders hurt. Paper: Liu et al. 2026, Table 1.",
         fontsize=11.5, color=GREY, va="top", linespacing=1.45)
p = os.path.join(HERE, "c-radiov4-by-disturbance.png"); fig.savefig(p, dpi=200, facecolor="white"); plt.close(fig); print("wrote", p)
