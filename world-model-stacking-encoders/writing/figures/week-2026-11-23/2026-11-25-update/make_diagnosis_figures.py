# Diagnosis pictures for the 2026-11-25 addition to the "Research Update" section of the user's deck (made after PR #91 and PR #92 merged).
# Run: /opt/homebrew/bin/python3.11 make_diagnosis_figures.py
# Sources (checked 2026-11-25 against main b7dbf19):
#  experiments/2026-11-15-pretrained-start-pairings/diagnosis/2026-11-25-feature-path.md (PR #91, merge 3fafc43):
#    answer C "cannot tell yet"; failing to fit "not supported" (section 1: final action loss none 0.02638, dinov3 0.02804, c-radiov4 0.02828, siglip2 0.02608);
#    feature code matches item by item apart from two small unmeasured items (13: batch-size rounding on the L4; 19: DINOv3 channel 757);
#    open: pixel source (512 x 512 AV1 dataset video in training, 256 x 256 simulator renders in rollouts; items 4 and 5, shared with none),
#    generalization off the demonstrations (no validation split), training-seed variance (one seed each).
#  .../diagnosis/2026-11-25-first-frame-check-plan.md (PR #92, merge 200fa4e): 200 live first frames (40 tasks x init states 0 to 4), VAE as yardstick,
#    not run, script not written; stated limit: cannot separate the pixel path from scene differences; says nothing about A against seed variance.
#  PER_TASK below: output of .../diagnosis/per_task.py, run 2026-11-25 on the committed clean records
#    (2,000 rollouts per model, the same 40 tasks x 50 init states, eval seed 41, one training seed). Successes out of 50.
#    Its summary (asserted below): tasks at 50/50 none 16, dinov3 15, c-radiov4 8, siglip2 18; tasks below 25/50: 0, 5, 7, 10.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
HERE = os.path.dirname(os.path.abspath(__file__))
OURS, PAPER, GREEN, INK, GREY = "#d9480f", "#1f5fa8", "#2a8a4a", "#1a1a1a", "#555555"
plt.rcParams.update({"font.family": "sans-serif", "text.parse_math": False})

# ---------- 1: what was checked, what is still open, what the next check is
fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
ax = fig.add_axes((0, 0, 1, 1)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
fig.text(0.03, 0.955, "Why does every single-encoder model score below our no-encoder model? A reading-only check of the training logs and the code (no new runs).", fontsize=16, color=GREY, va="top")
fig.text(0.03, 0.905, "We cannot tell yet. Two explanations are not supported, three are left.", fontsize=27, fontweight="bold", color=INK, va="top")
cols = [
    (3.0, GREEN, "Checked: not supported", [
        ("The encoder models failed to learn\nthe task.",
         "At the end of training their action error is about\nthe same as the no-encoder model's. SigLIP 2,\nthe lowest on clean scenes, ends with the lowest\nerror of the four."),
        ("A bug in how the features are\ncomputed at inference time.",
         "From the encoder weights to the model input,\ntraining and inference use the same code, weights,\nsettings and normalization. Two small items are\nnot measured yet."),
    ]),
    (35.0, OURS, "Still open: none tested yet", [
        ("The pictures differ.",
         "Training: compressed 512 x 512 dataset video.\nInference: 256 x 256 simulator renders. The\nno-encoder model sees this too. Nobody has\nmeasured whether the encoders react to it more."),
        ("The model copes worse once the\nrobot leaves the demonstrations.",
         "Could come from our fusion choices where the\npaper is silent, or from the 8 layers. The training\nlogs cannot show it: we held out no data."),
        ("Run-to-run luck.",
         "One training run per setup, so the spread\nbetween runs is unknown."),
    ]),
    (67.0, PAPER, "Next check: designed, not run", [
        ("At the first frame of a rollout, are\nan encoder's features farther from\ntraining than the VAE's are?",
         "200 first frames (40 tasks x 5 starts),\ncompared with the training frames of the same task."),
        ("How it will be read\n(fixed before the run)",
         "Clearly farther: the picture difference becomes\nthe lead. About as far: it counts against it."),
        ("Its limit",
         "It cannot separate picture differences from scene\ndifferences, and it says nothing about the other\ntwo open explanations."),
    ]),
]
W, TOP, BOT = 30.0, 81.0, 11.0
for x, col, title, items in cols:
    ax.add_patch(FancyBboxPatch((x, BOT), W, TOP - BOT, boxstyle="round,pad=0,rounding_size=1.0", facecolor="#fafafa", edgecolor=col, linewidth=2.5))
    ax.add_patch(FancyBboxPatch((x, TOP - 7.5), W, 7.5, boxstyle="round,pad=0,rounding_size=1.0", facecolor=col, edgecolor=col, linewidth=2.5))
    ax.text(x + 1.5, TOP - 3.75, title, fontsize=21, fontweight="bold", color="white", va="center")
    y = TOP - 11.5
    for head, body in items:
        ax.text(x + 1.5, y, head, fontsize=17, fontweight="bold", color=INK, va="top", linespacing=1.25)
        y -= 2.75 * (head.count("\n") + 1) + 1.5
        ax.text(x + 1.5, y, body, fontsize=14.5, color=GREY, va="top", linespacing=1.35)
        y -= 2.55 * (body.count("\n") + 1) + 4.2
fig.text(0.03, 0.085, "One training run per setup, so nothing here is a conclusion. Our model is the paper's cut to 8 of its 30 layers. \"Not supported\" for the feature bug rests on reading both code paths item by item\n"
         "and two earlier numeric checks; it is not a new measurement. Sources: the stage 2 diagnosis note and the first-frame check plan (both 2026-11-25, in the experiment folder).",
         fontsize=11.5, color=GREY, va="top", linespacing=1.45)
p = os.path.join(HERE, "why-lower-what-we-checked.png"); fig.savefig(p, dpi=200, facecolor="white"); plt.close(fig); print("wrote", p)

# ---------- 2: clean LIBERO successes per task, four models
PER_TASK = [
    ("libero_spatial", 0, "pick up the black bowl between the plate and the ramekin and place it on the plate", 49, 48, 49, 50),
    ("libero_spatial", 1, "pick up the black bowl from table center and place it on the plate", 50, 50, 49, 50),
    ("libero_spatial", 2, "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate", 35, 49, 4, 25),
    ("libero_spatial", 3, "pick up the black bowl next to the cookie box and place it on the plate", 50, 50, 49, 36),
    ("libero_spatial", 4, "pick up the black bowl next to the plate and place it on the plate", 46, 49, 47, 34),
    ("libero_spatial", 5, "pick up the black bowl next to the ramekin and place it on the plate", 50, 50, 48, 40),
    ("libero_spatial", 6, "pick up the black bowl on the cookie box and place it on the plate", 50, 50, 47, 48),
    ("libero_spatial", 7, "pick up the black bowl on the ramekin and place it on the plate", 43, 29, 48, 20),
    ("libero_spatial", 8, "pick up the black bowl on the stove and place it on the plate", 47, 49, 1, 31),
    ("libero_spatial", 9, "pick up the black bowl on the wooden cabinet and place it on the plate", 45, 49, 48, 46),
    ("libero_object", 0, "pick up the alphabet soup and place it in the basket", 50, 48, 28, 50),
    ("libero_object", 1, "pick up the bbq sauce and place it in the basket", 45, 20, 50, 50),
    ("libero_object", 2, "pick up the butter and place it in the basket", 50, 49, 50, 50),
    ("libero_object", 3, "pick up the chocolate pudding and place it in the basket", 50, 50, 50, 50),
    ("libero_object", 4, "pick up the cream cheese and place it in the basket", 47, 14, 50, 50),
    ("libero_object", 5, "pick up the ketchup and place it in the basket", 50, 50, 50, 50),
    ("libero_object", 6, "pick up the milk and place it in the basket", 50, 49, 50, 50),
    ("libero_object", 7, "pick up the orange juice and place it in the basket", 50, 50, 45, 50),
    ("libero_object", 8, "pick up the salad dressing and place it in the basket", 50, 50, 50, 50),
    ("libero_object", 9, "pick up the tomato sauce and place it in the basket", 47, 50, 45, 50),
    ("libero_goal", 0, "open the middle drawer of the cabinet", 49, 38, 23, 0),
    ("libero_goal", 1, "open the top drawer and put the bowl inside", 48, 46, 9, 14),
    ("libero_goal", 2, "push the plate to the front of the stove", 46, 44, 32, 50),
    ("libero_goal", 3, "put the bowl on the plate", 49, 50, 47, 50),
    ("libero_goal", 4, "put the bowl on the stove", 49, 50, 35, 39),
    ("libero_goal", 5, "put the bowl on top of the cabinet", 50, 49, 48, 50),
    ("libero_goal", 6, "put the cream cheese in the bowl", 50, 50, 49, 50),
    ("libero_goal", 7, "put the wine bottle on the rack", 33, 39, 26, 13),
    ("libero_goal", 8, "put the wine bottle on top of the cabinet", 47, 42, 42, 38),
    ("libero_goal", 9, "turn on the stove", 50, 50, 28, 40),
    ("libero_10", 0, "turn on the stove and put the moka pot on it", 28, 36, 23, 18),
    ("libero_10", 1, "put the black bowl in the bottom drawer of the cabinet and close it", 46, 48, 37, 50),
    ("libero_10", 2, "put the yellow and white mug in the microwave and close it", 35, 18, 23, 4),
    ("libero_10", 3, "put both moka pots on the stove", 43, 32, 19, 28),
    ("libero_10", 4, "put both the alphabet soup and the cream cheese box in the basket", 46, 46, 34, 8),
    ("libero_10", 5, "put both the alphabet soup and the tomato sauce in the basket", 48, 33, 32, 15),
    ("libero_10", 6, "put both the cream cheese box and the butter in the basket", 50, 50, 47, 44),
    ("libero_10", 7, "put the white mug on the left plate and put the yellow and white mug on the right plate", 46, 20, 37, 17),
    ("libero_10", 8, "put the white mug on the plate and put the chocolate pudding to the right of the plate", 34, 20, 34, 0),
    ("libero_10", 9, "pick up the book and place it in the back compartment of the caddy", 50, 50, 50, 50),
]
assert len(PER_TASK) == 40
MODELS = ["No extra encoder", "DINOv3", "C-RADIOv4", "SigLIP 2"]
vals = [[r[3 + m] for r in PER_TASK] for m in range(4)]
at50 = [sum(v == 50 for v in row) for row in vals]; under25 = [sum(v < 25 for v in row) for row in vals]
assert at50 == [16, 15, 8, 18] and under25 == [0, 5, 7, 10], (at50, under25)
assert [round(sum(row) / 2000, 4) for row in vals] == [0.9255, 0.857, 0.7665, 0.729]
def val(suite, task, m): return [r for r in PER_TASK if r[0] == suite and r[1] == task][0][3 + m]
assert (val("libero_spatial", 8, 0), val("libero_spatial", 8, 1), val("libero_spatial", 8, 2)) == (47, 49, 1)
assert (val("libero_object", 4, 1), val("libero_object", 4, 2), val("libero_object", 4, 3)) == (14, 50, 50)
assert (val("libero_goal", 0, 0), val("libero_goal", 0, 3)) == (49, 0)
cmap = LinearSegmentedColormap.from_list("fail", ["#7a2606", "#d9480f", "#f6c9a8", "#ffffff"])
fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
fig.text(0.03, 0.955, "Our four models on clean LIBERO: tasks finished out of 50 tries, for each of the 40 tasks (one training run each; the same 50 starting states for every model)", fontsize=16, color=GREY, va="top")
fig.text(0.03, 0.905, "The drop on clean scenes sits in a few tasks, and they differ by encoder.", fontsize=27, fontweight="bold", color=INK, va="top")
ax = fig.add_axes((0.02, 0.39, 0.96, 0.42))
GAP = 0.5
def xof(c): return c + (c // 10) * GAP
for m in range(4):
    for c in range(40):
        v = vals[m][c]
        ax.add_patch(Rectangle((xof(c), 3 - m), 1, 1, facecolor=cmap(v / 50), edgecolor="#bbbbbb", linewidth=0.8))
        ax.text(xof(c) + 0.5, 3 - m + 0.5, str(v), ha="center", va="center", fontsize=13, fontweight="bold", color=("white" if v < 22 else INK))
    ax.text(-0.4, 3 - m + 0.5, MODELS[m], ha="right", va="center", fontsize=17, fontweight="bold", color=INK)
    ax.text(xof(39) + 3.0, 3 - m + 0.5, str(at50[m]), ha="center", va="center", fontsize=17, fontweight="bold", color=INK)
    ax.text(xof(39) + 6.8, 3 - m + 0.5, str(under25[m]), ha="center", va="center", fontsize=17, fontweight="bold", color=OURS if under25[m] else INK)
ax.text(xof(39) + 3.0, 4.25, "tasks at\n50 of 50", ha="center", va="bottom", fontsize=12.5, color=GREY, linespacing=1.2)
ax.text(xof(39) + 6.8, 4.25, "tasks under\n25 of 50", ha="center", va="bottom", fontsize=12.5, color=GREY, linespacing=1.2)
for s, nm in enumerate(["LIBERO-Spatial", "LIBERO-Object", "LIBERO-Goal", "LIBERO-Long"]):
    ax.text(xof(s * 10) + 5, 4.25, nm, ha="center", va="bottom", fontsize=17, fontweight="bold", color=INK)
marks = [("a", 8), ("b", 14), ("c", 20)]
for lab, c in marks:
    ax.add_patch(Rectangle((xof(c), 0), 1, 4, facecolor="none", edgecolor=INK, linewidth=2.6))
    ax.text(xof(c) + 0.5, -0.2, lab, ha="center", va="top", fontsize=17, fontweight="bold", color=INK)
ax.set_xlim(-8.2, xof(39) + 8.6); ax.set_ylim(-0.9, 5.1); ax.axis("off")
fig.text(0.03, 0.335, "Each column is one task. Three examples (boxed):", fontsize=16, fontweight="bold", color=INK, va="top")
fig.text(0.03, 0.295,
         "a   \"Pick up the black bowl on the stove and place it on the plate\": C-RADIOv4 finishes 1 of 50. DINOv3 finishes 49 and the no-encoder model 47.\n"
         "b   \"Pick up the cream cheese and place it in the basket\": DINOv3 finishes 14 of 50. C-RADIOv4 and SigLIP 2 finish all 50.\n"
         "c   \"Open the middle drawer of the cabinet\": SigLIP 2 finishes 0 of 50. The no-encoder model finishes 49.",
         fontsize=15, color=INK, va="top", linespacing=1.6)
fig.text(0.03, 0.125, "Our reading, not tested: a feature path that was broken everywhere would be expected to hurt nearly every task, and many tasks stay at or near 50 of 50 for every model.\n"
         "Task-level collapses fit all three open explanations (picture differences, coping worse off the demonstrations, run-to-run luck), so this does not pick between them.\n"
         "One training run per setup; our model is 8 of the paper's 30 layers. Source: per-task count of the saved clean-LIBERO records (stage 2 diagnosis note, 2026-11-25).",
         fontsize=11.5, color=GREY, va="top", linespacing=1.45)
p = os.path.join(HERE, "clean-drop-by-task.png"); fig.savefig(p, dpi=200, facecolor="white"); plt.close(fig); print("wrote", p)
