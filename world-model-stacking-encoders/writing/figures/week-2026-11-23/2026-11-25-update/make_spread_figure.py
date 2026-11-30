# Spread of LIBERO-Plus success across the three evaluation passes, for the 2026-11-25 addition to the user's deck.
# Run: /opt/homebrew/bin/python3.11 make_spread_figure.py
# Numbers (checked 2026-11-25 against main 75e2bd9, stage 2 LOG.md; one training seed each, 30,090 tries = 3 passes x 10,030):
#  none: 50.229 / 48.136 / 54.128 (eval seeds 41 / 42 / 43), SD 3.041 ("none seed 0 LIBERO-Plus outcome read", 2026-11-22 entry)
#  c-radiov4: 43.559 / 44.277 / 45.982, SD 1.245 (2026-11-25 entry)
#  dinov3: 49.970 / 34.536 / 40.718, SD 7.768 (2026-11-25 entry "dinov3 LIBERO-Plus complete")
#  Clean LIBERO was run under eval seed 41 only (stage 2 LOG test-set-use lines). Reading in the footer is the planning lead's, speculative.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
OURS, INK, GREY = "#d9480f", "#1a1a1a", "#555555"
plt.rcParams.update({"font.family": "sans-serif", "text.parse_math": False})
rows = [("No extra encoder", [50.229, 48.136, 54.128]), ("C-RADIOv4", [43.559, 44.277, 45.982]), ("DINOv3", [49.970, 34.536, 40.718])]
cols = ["#1f5fa8", "#2a8a4a", "#8c3fa0"]
fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
fig.text(0.03, 0.955, "Our model on LIBERO-Plus: each trained model run through the whole benchmark three times, with different random starts (one training run each)", fontsize=16, color=GREY, va="top")
fig.text(0.03, 0.905, "DINOv3's score moves a lot between the three passes. The others move less.", fontsize=27, fontweight="bold", color=INK, va="top")
ax = fig.add_axes((0.2, 0.2, 0.74, 0.55))
for k, (name, vals) in enumerate(rows):
    y = len(rows) - 1 - k
    ax.plot([min(vals), max(vals)], [y, y], color="#cccccc", linewidth=6, zorder=1, solid_capstyle="round")
    for j, v in enumerate(vals):
        ax.scatter(v, y, s=420, color=cols[j], zorder=3)
        if j == 1: ax.text(v, y - 0.2, f"{v:.1f}", ha="center", va="top", fontsize=15, fontweight="bold", color=cols[j])
        else: ax.text(v, y + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=15, fontweight="bold", color=cols[j])
    ax.text(60, y, f"spread {max(vals)-min(vals):.0f} points", ha="right", va="center", fontsize=15, color=INK)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=18)
ax.set_xlim(30, 60); ax.set_ylim(-0.6, 2.7); ax.tick_params(axis="x", labelsize=13)
ax.set_xlabel("Tasks finished (%)", fontsize=15)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for j, (lab, c) in enumerate(zip(["pass 1 (seed 41)", "pass 2 (seed 42)", "pass 3 (seed 43)"], cols)):
    fig.text(0.2 + 0.2 * j, 0.80, lab, fontsize=15, color=c, fontweight="bold", va="center")
fig.text(0.03, 0.115, "An observation, not a finding: one training run per setup. DINOv3's passes: 41 best, 42 worst, 43 in between.\n"
         "In our rollout code a pass fixes one starting-noise draw that every policy call reuses, so the three passes are three noise draws (src/rollout.py, checked by the planning lead).\n"
         "Clean LIBERO was run under pass 1 only, which is DINOv3's best of the three. Whether the clean numbers would move under passes 2 and 3 is not measured.\n"
         "Possible reading (a guess): actions lean on what the model imagines from noise, which would fit DINOv3. C-RADIOv4 falls about as far with little spread, so it is not the whole story.",
         fontsize=11.5, color=GREY, va="top", linespacing=1.45)
p = os.path.join(HERE, "eval-pass-spread.png"); fig.savefig(p, dpi=200, facecolor="white"); plt.close(fig); print("wrote", p)
