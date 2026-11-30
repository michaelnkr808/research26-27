# Hypotheses and coming-week plan pictures for the 2026-11-25 addition to the "Research Update" section of the user's deck.
# Run: /opt/homebrew/bin/python3.11 make_plan_figures.py
# Sources (checked 2026-11-25 against main 47c0c04):
#  direction LOG.md 2026-11-25 entries: "the mentor's Slack reply" (her three categories: code bug, insufficient replication, conceptual error; her theories:
#    order, right information, alignment, normalization, ranges), "hypotheses for why performance fell" (candidates 1 crowding out, 2 imagined future,
#    3 choices where the paper is silent, 4 pixel source; the user's pick of 1 and 2 and "single run luck also can't explain this large of a drop"),
#    "the mentor's range question" (predict-zero loss ratios encoder to VAE 1.10, 1.13, 1.03: overall scale about level, an inference, not a measurement).
#  stage 2 diagnosis note experiments/2026-11-15-pretrained-start-pairings/diagnosis/2026-11-25-feature-path.md: items 8, 20 (order), 1, 11 (tokens),
#    12, 14 (alignment), 17 to 19 (normalization; DINOv3 channel 757 open), 4, 5 (pixel source unmeasured); feature terms are most of the training loss.
#  stage 2 PLAN fusion table rows 1 to 3: encoder checkpoints not named by the paper; DINOv3 at 224 with no grid resize; SigLIP 2 at 384, 27 x 27 to 14 x 14;
#    C-RADIOv4 at 448, 28 x 28 to 14 x 14. Clean LIBERO: DINOv3 85.7, C-RADIOv4 76.65, SigLIP 2 72.9 against none 92.55.
#  plan for the week: the planning lead's message of 2026-11-25 (on the user's word). First-frame check: diagnosis/2026-11-25-first-frame-check-plan.md
#    (PRs #92, #93 merged). Imagined-future test: diagnosis/2026-11-25-imagined-future-test-plan.md on branch
#    stacking-encoders-pairings-imagined-future-test-design-2026-11-25 (PR #94, open when this was made). Timing is the lead's estimate.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
HERE = os.path.dirname(os.path.abspath(__file__))
OURS, PAPER, GREEN, INK, GREY, HOLD = "#d9480f", "#1f5fa8", "#2a8a4a", "#1a1a1a", "#555555", "#8c8c8c"
plt.rcParams.update({"font.family": "sans-serif", "text.parse_math": False})

# ---------- 1: hypotheses in the mentor's three categories
fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
ax = fig.add_axes((0, 0, 1, 1)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
fig.text(0.03, 0.955, "Why might performance have fallen when an encoder is added? Hypotheses, grouped as: code bug, insufficient replication, conceptual error.", fontsize=16, color=GREY, va="top")
fig.text(0.03, 0.905, "A bug looks unlikely. Our two main guesses are conceptual.", fontsize=27, fontweight="bold", color=INK, va="top")
cols = [
    (3.0, GREEN, "1. Code bug: mostly ruled out", [
        ("Channel order and alignment",
         "Order, position on the grid and time step are the\nsame in training and at inference time (code read\nitem by item)."),
        ("Right information from the encoders?",
         "Same on both of our sides. Cannot be checked\nagainst the paper without its code."),
        ("Normalization",
         "Done on both sides. One near-constant\nDINOv3 channel is still to check."),
        ("Very different ranges?",
         "Overall scale looks about level with the VAE's\n(read from the training logs, not measured).\nChannel by channel: measured in the next check."),
        ("Still unmeasured",
         "The pictures: dataset video in training,\nsimulator renders at inference time."),
    ]),
    (35.0, PAPER, "2. Insufficient replication: open", [
        ("8 of the paper's 30 layers",
         "Our plain model is already far below the\npaper's on disturbed scenes, before any\nencoder is added."),
        ("Choices the paper does not state",
         "Which encoder checkpoint, what input size,\nhow the feature grid is resized. DINOv3 needed\nthe fewest such choices and fell least. SigLIP 2\nand C-RADIOv4 needed the most and fell most."),
        ("No code to compare against",
         "So none of these can be checked directly."),
    ]),
    (67.0, OURS, "3. Conceptual: two main guesses", [
        ("Crowding out",
         "The model must predict future pictures, future\nencoder features and actions. The encoder\nfeatures are the largest part of the training\nsignal, and an 8-layer model may spend\nitself on them."),
        ("Acting on an imagined future",
         "In a rollout the model imagines the future from\nnoise and the action part looks at it. If it\nimagines encoder features badly, actions suffer,\nand the training numbers would not show it."),
        ("Luck from one run each?",
         "Unlikely to be the whole story: three separately\ntrained encoder models all fell. The spread\nbetween runs is still unmeasured."),
    ]),
]
W, TOP, BOT = 30.0, 81.0, 9.5
for x, col, title, items in cols:
    ax.add_patch(FancyBboxPatch((x, BOT), W, TOP - BOT, boxstyle="round,pad=0,rounding_size=1.0", facecolor="#fafafa", edgecolor=col, linewidth=2.5))
    ax.add_patch(FancyBboxPatch((x, TOP - 7.5), W, 7.5, boxstyle="round,pad=0,rounding_size=1.0", facecolor=col, edgecolor=col, linewidth=2.5))
    ax.text(x + 1.5, TOP - 3.75, title, fontsize=19.5, fontweight="bold", color="white", va="center")
    y = TOP - 10.6
    for head, body in items:
        ax.text(x + 1.5, y, head, fontsize=16, fontweight="bold", color=INK, va="top", linespacing=1.25)
        y -= 2.6 * (head.count("\n") + 1) + 1.1
        ax.text(x + 1.5, y, body, fontsize=14, color=GREY, va="top", linespacing=1.35)
        y -= 2.45 * (body.count("\n") + 1) + 2.9
fig.text(0.03, 0.075, "All of these are guesses, not findings: one training run per setup, on a model with 8 of the paper's 30 layers. \"Mostly ruled out\" rests on reading the code on both sides, not on a new measurement.\n"
         "Sources: project log, 2026-11-25 (hypotheses; the range question) and the stage 2 diagnosis note.",
         fontsize=11.5, color=GREY, va="top", linespacing=1.45)
p = os.path.join(HERE, "hypotheses-three-groups.png"); fig.savefig(p, dpi=200, facecolor="white"); plt.close(fig); print("wrote", p)

# ---------- 2: the coming week
fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
ax = fig.add_axes((0, 0, 1, 1)); ax.set_xlim(0, 192); ax.set_ylim(0, 108); ax.axis("off")
fig.text(0.03, 0.955, "Plan for the coming week, in order. No new training until the two checks are read.", fontsize=16, color=GREY, va="top")
fig.text(0.03, 0.905, "Finish the evaluations, then two small checks of why the encoders cost us.", fontsize=27, fontweight="bold", color=INK, va="top")
rows = [
    (GREEN, "Finish the evaluations already queued", "Running / waiting for GPUs",
     "DINOv3 and SigLIP 2 on disturbed scenes, then the two pairs (DINOv3 + SigLIP 2, DINOv3 + C-RADIOv4)\non clean scenes. These are the first pair results.", 15.5),
    (PAPER, "First-frame check", "Designed, not run",
     "At the first frame of a rollout, do the encoder features sit farther from training than the VAE's do?\nAlso reports value ranges channel by channel. Tests the picture difference (group 1 on the last slide).", 15.5),
    (OURS, "Imagined-future test", "Design in review, not run",
     "Run each trained model the way a rollout runs it, on training clips, and compare its actions with the demonstration's.\nThen do it again with the true future handed to it. If the encoder models act clearly worse on their own imagination\nand recover with the true future, the imagined-future guess is supported. No simulator, no retraining, no test data.", 19.0),
    (HOLD, "On hold until those are read", "On hold",
     "Fusion variants, a deeper model, extra training runs.", 12.0),
]
y = 88.0
for k, (col, title, tag, body, hgt) in enumerate(rows):
    ax.add_patch(FancyBboxPatch((6, y - hgt), 180, hgt, boxstyle="round,pad=0,rounding_size=1.0", facecolor="#fafafa", edgecolor=col, linewidth=2.5))
    ax.add_patch(Circle((14, y - hgt / 2), 4.2, facecolor=col, edgecolor=col))
    ax.text(14, y - hgt / 2, str(k + 1), ha="center", va="center", fontsize=24, fontweight="bold", color="white")
    ax.text(23, y - 2.6, title, fontsize=20, fontweight="bold", color=INK, va="top")
    ax.text(183, y - 2.9, tag, fontsize=15, fontweight="bold", color=col, va="top", ha="right")
    ax.text(23, y - 7.4, body, fontsize=14.5, color=GREY, va="top", linespacing=1.35)
    y -= hgt + 3.0
fig.text(0.03, 0.135, "Limits, stated before either check runs: the first-frame check cannot separate picture differences from scene differences. In the imagined-future test the clips are ones the model\n"
         "was trained on, so \"no difference\" would only rule out the simple form of that guess. Crowding out has no test with a pass bar yet; the imagined-future test reports one side number on it.\n"
         "Checks 2 and 3: about one to two days each once started, most of it waiting for a GPU (our estimate). Nothing here is a result. One training run per setup; 8 of the paper's 30 layers.",
         fontsize=11.5, color=GREY, va="top", linespacing=1.45)
p = os.path.join(HERE, "plan-coming-week.png"); fig.savefig(p, dpi=200, facecolor="white"); plt.close(fig); print("wrote", p)
