# Recap picture ("where we were last week") for the 2026-11-24 "Research Update" section of the user's Research Slides deck.
# Run: /Users/michaelr808/Desktop/research/research26-27/vis-aria-depth/.venv/bin/python make_recap_figure.py
# Numbers (checked 2026-11-24):
#  from-scratch 8-layer proxy, 2 training seeds: clean LIBERO 7/40 = 17.5% and 8/40 = 20.0%; LIBERO-Plus 7.16% and 8.32% (30,090 tries each)
#    (make_proxy_results_figure.py header, recounted 2026-11-17 from rollouts jsonl)
#  pretrained start (first 8 layers of Wan 2.2 TI2V-5B), no extra encoder, 1 seed: 92.55% clean LIBERO (1,851 of 2,000), bar 90 locked before training;
#    paper VAE-only 97.9 (make_baseline_result_figure.py header)
#  plan on the 11/18 slides (41, 42): 6 setups, 3 runs each, "17 more runs"; since then one run per setup on the mentor's advice (brief.md; PR #63 merged 2026-11-18), 5 new runs
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GREEN, INK, GREY = "#1f5fa8", "#d9480f", "#2a8a4a", "#1a1a1a", "#555555"
plt.rcParams.update({"font.family": "sans-serif", "text.parse_math": False})
fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
ax = fig.add_axes((0, 0, 1, 1)); ax.set_xlim(0, 192); ax.set_ylim(0, 108); ax.axis("off")
def rbox(x, y, w, h, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=ec, lw=2.5))
ax.text(2, 105, "Where we were last week (the 11/18 update)", fontsize=27, fontweight="bold", color=INK, va="top")
ax.text(2, 97.5, "Each step answered one question and raised the next.", fontsize=16, color=GREY, va="top")
cols = [
 ("1. Copy it from scratch", ORANGE, "#fdf1ea", "Did not work",
  ["Our 8-layer copy of the paper's model,", "trained from random weights.", "", "Clean scenes: 18% and 20% of tasks", "(two runs, 40 tries each)", "Disturbed scenes: 7% and 8%"]),
 ("2. Start from a pretrained model", BLUE, "#eef4fb", "Worked",
  ["First 8 layers of Wan 2.2, the big", "pretrained video model the paper uses.", "", "No extra encoder, one run:", "92.55% on clean scenes", "(bar set before training: 90)"]),
 ("3. The plan: six setups", GREEN, "#eef7f1", "Planned",
  ["No encoder, DINOv3, SigLIP 2, C-RADIOv4,", "DINOv3 + SigLIP 2, DINOv3 + C-RADIOv4.", "", "Clean scenes first, then disturbed.", "Slides said 3 runs each (17 more).", "Since then: 1 run each (5 more)."]),
]
W, G, X0 = 57, 8, 2
for i, (title, col, bg, tag, lines) in enumerate(cols):
    x = X0 + i * (W + G)
    rbox(x, 20, W, 70, bg, col)
    ax.text(x + W/2, 86, title, ha="center", va="top", fontsize=19, fontweight="bold", color=col)
    ax.text(x + W/2, 76.5, tag, ha="center", va="top", fontsize=26, fontweight="bold", color=INK)
    y = 65
    for t in lines:
        ax.text(x + 4, y, t, fontsize=16, color=INK, va="top")
        y -= 5.6
    if i < 2:
        ax.add_patch(FancyArrowPatch((x + W + 1, 55), (x + W + G - 1, 55), arrowstyle="-|>", mutation_scale=34, lw=3.5, color=GREY))
ax.text(2, 13, "This week: all six setups are trained, one run each. The next two slides are what we found.", fontsize=19, fontweight="bold", color=INK, va="center")
ax.text(2, 5.5, "Our model is the paper's cut to 8 of its 30 layers. Paper's no-encoder model scores 97.9 on clean scenes. Steps 1 and 2 are small runs, not conclusions.", fontsize=11.5, color=GREY, va="center")
p = os.path.join(HERE, "recap-last-week.png"); fig.savefig(p, dpi=200, facecolor="white"); plt.close(fig); print("wrote", p)
