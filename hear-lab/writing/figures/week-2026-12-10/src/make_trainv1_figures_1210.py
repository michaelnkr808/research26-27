# Pictures added 2026-12-08 for the 2026-12-10 meeting (hear-lab): the first training run (train-v1) and the slides it makes stale.
# Run: /opt/homebrew/bin/python3.11 make_trainv1_figures_1210.py <outdir> <path to results/train-v1/m0/losses.jsonl>
# Numbers: M0 means and intervals from experiments/2026-12-05-audio-into-wnm3d/LOG.md 2026-12-08 (PR #196, branch hear-lab-train-v1) and hear-lab/LOG.md 2026-12-08 on main (382a0b7); they agree.
# The per-sample plot (10) is drawn from the local, git-ignored losses.jsonl; no ids are drawn or printed.
import sys, os, io, json, textwrap
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image
out, losses = sys.argv[1], sys.argv[2]
INK = "#222"; BLUE = "#1f5fa8"; ORG = "#d9480f"; GRN = "#2a8a4a"; GRY = "#555555"; LGRY = "#bbbbbb"
FW, FH = 19.2, 9.2
def save(fig, name):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100); plt.close(fig); buf.seek(0)
    im = Image.open(buf).convert("RGB"); can = Image.new("RGB", (1920, 1080), "white"); can.paste(im, (0, 0)); can.save(os.path.join(out, name))
def foot(fig, text): fig.text(0.03, 0.045, "\n".join(textwrap.wrap(text, 190)), fontsize=13, color=GRY, ha="left", va="center", linespacing=1.5)
def canvas(title, fs=28):
    fig = plt.figure(figsize=(FW, FH)); fig.suptitle(title, fontsize=fs, fontweight="bold", y=0.955)
    ax = fig.add_axes([0.03, 0.06, 0.94, 0.80]); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off"); return fig, ax
def box(ax, x, y, w, h, head, body, c, fs=21, bfs=18, fill="white", ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=c, lw=4, ls=ls))
    nl = head.count("\n") + 1
    ax.text(x + 1.2, y + h - 1.5, head, fontsize=fs, fontweight="bold", color=c, va="top")
    if body: ax.text(x + 1.2, y + h - 1.5 - 4.0 * nl - 1.6, body, fontsize=bfs, color=INK, va="top", linespacing=1.45)
def arrow(ax, a, b, c=INK, ls="-", ms=34, lw=3.5):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, ls=ls))

# 06 (v2) Part 2 checks, all done
fig, ax = canvas("Part 2: checks before training, all done")
box(ax, 1, 16, 30, 34, "Timed training step", "A batch of 12 fits one\n80 GB card, not a 48 GB one\nAbout 22 s a step\nSaved trainable weights\nabout 1.2 GB", GRN, bfs=18)
box(ax, 35, 16, 30, 34, "Per-step encoder check", "Does the encoder's output\nname the target's side at\neach step of an episode?\nResult on the next slide", GRN, bfs=18)
box(ax, 69, 16, 30, 34, "Ten-episode run,\nend to end", "The whole chain works;\nsilent audio modules change\nnothing. A tiny numeric change\nflips 1 of 10 outcomes, so\nresults are read over many\nepisodes, never one", GRN, bfs=16.5)
for x in (16, 50, 84): ax.text(x, 11.5, "Done", fontsize=22, fontweight="bold", color=GRN, ha="center")
ax.text(1, 4.5, "The first training run followed (slides 49 and 50).", fontsize=19, color=INK, va="center")
foot(fig, "Source: experiments/2026-12-05-audio-into-wnm3d/README.md and LOG.md (timed step, per-step check); hear-lab/LOG.md 2026-12-06, fourth entry (ten-episode run, PR #184).")
save(fig, "06_part2_checks_v2.png")

# 08 (v2) why: front end drops phase; the added features are now chosen
fig, ax = canvas("Why: the encoder's front end keeps level per ear and drops phase")
box(ax, 1, 30, 20, 16, "Left ear\nsignal", "", GRY, fs=18)
box(ax, 1, 8, 20, 16, "Right ear\nsignal", "", GRY, fs=18)
box(ax, 28, 30, 22, 16, "Log-mel power", "level kept,\nphase dropped", ORG, fs=19, bfs=17)
box(ax, 28, 8, 22, 16, "Log-mel power", "level kept,\nphase dropped", ORG, fs=19, bfs=17)
box(ax, 57, 15, 18, 24, "Spatial\nbranch (T1)", "level per ear over\ntime and frequency", ORG, fs=18, bfs=16)
for y in (38, 16): arrow(ax, (21.3, y), (27.7, y), ms=24)
for y in (38, 16): arrow(ax, (50.3, y), (56.7, 27 + (4 if y > 27 else -4)), ms=24)
box(ax, 81, 30, 18, 16, "Chosen", "T1 plus hand-\ncomputed level-and-\nphase features", GRN, fs=16, bfs=14.5)
ax.text(1, 3.5, "Ours: the link between the dropped phase and the weak out-of-sight reading is a reading, not tested. The front end: from the released code (literature note).", fontsize=15, color=GRY, va="center")
foot(fig, "Source: hear-lab/literature/survey/2026-12-06-hand-crafted-binaural-cues-and-spatial-encoder-inputs.md (PR #180, merged); hear-lab/LOG.md 2026-12-07, first entry (the choice).")
save(fig, "08_front_end_drops_phase_v2.png")

# 09 first training run: what was trained and the gate
fig = plt.figure(figsize=(FW, FH)); fig.suptitle("Part 2, first training run: no effect of the sound at this size", fontsize=28, fontweight="bold", y=0.955)
ax0 = fig.add_axes([0.02, 0.14, 0.27, 0.72]); ax0.set_xlim(0, 30); ax0.set_ylim(0, 60); ax0.axis("off")
box(ax0, 0.5, 2, 29, 56, "What was trained", "WNM-3D plus audio, by the\nplanned recipe\n\nAudio: the encoder's tokens (T1)\nplus hand-computed level-\nand-phase features\n\nAbout two passes over\n377 training episodes\nOne seed, a go or no-go\n\nCost about 25 USD", BLUE, fs=21, bfs=16.5)
ax = fig.add_axes([0.47, 0.22, 0.50, 0.58])
# action loss differences, x 1e-3: (label, mean, lo, hi, gate?)
rows = [("Correct ears minus\nexchanged ears", -0.000383564, -0.000921956, 5.53716e-06, True),
        ("Correct ears minus\naudio off", -0.000317604, -0.000785261, 1.08636e-05, True),
        ("Correct ears minus\nlevel-and-phase zeroed", -0.000316193, -0.000796952, 1.91695e-05, False),
        ("Correct ears minus\nencoder tokens zeroed", -3.93787e-06, -1.32304e-05, 2.16946e-06, False)]
for i, (lab, m, lo, hi, g) in enumerate(rows):
    y = len(rows) - 1 - i; c = BLUE if g else LGRY
    ax.plot([lo * 1e3, hi * 1e3], [y, y], color=c, lw=6, solid_capstyle="butt")
    ax.plot([m * 1e3], [y], "o", color=c if g else GRY, ms=16)
ax.axvline(0, color=INK, lw=2.5); ax.text(0.03, 3.55, "no difference", fontsize=14, color=INK, ha="left")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=16)
ax.set_ylim(-0.6, 3.8); ax.set_xlim(-1.1, 0.25); ax.tick_params(axis="x", labelsize=14)
ax.set_xlabel("Change in action-prediction error (x 0.001); left of the line = better with correct ears", fontsize=15)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.text(0.47, 0.84, "On 14 rooms held out of this training run. Blue: the gate, both ranges contain zero.\nGrey: reported only, these inputs were never seen in training.", fontsize=15, color=GRY, va="center")
foot(fig, "Dot: mean over 340 samples (85 episodes, 4 frames each); bar: 95% range from resampling the 14 rooms. Rule written before the run: a range containing 0 reads 'no effect at this size', and the navigation test is not asked for. Source: experiments/2026-12-05-audio-into-wnm3d/LOG.md 2026-12-08 (PR #196); hear-lab/LOG.md 2026-12-08.")
save(fig, "09_train_v1_gate.png")

# 10 one sample carries the mean
d = {}
for line in open(losses):
    r = json.loads(line); k = (r["episode"], r["index"], r["step"]); d.setdefault(k, {})[r["condition"]] = r["action_loss"]
diffs = sorted(v["intact"] - v["swapped"] for v in d.values())
n = len(diffs); tot = sum(diffs); big = diffs[0]
med = (diffs[n // 2 - 1] + diffs[n // 2]) / 2 if n % 2 == 0 else diffs[n // 2]
print("samples", n, "share of sum from largest", round(big / tot, 4), "median", med, "mean without", (tot - big) / (n - 1), "negative", sum(x < 0 for x in diffs))
fig = plt.figure(figsize=(FW, FH)); fig.suptitle("Reading the gate: one sample makes the average", fontsize=28, fontweight="bold", y=0.955)
ax = fig.add_axes([0.07, 0.24, 0.55, 0.58])
ax.plot(range(n), [x * 1e3 for x in diffs], "o", color=BLUE, ms=6)
ax.plot([0], [big * 1e3], "o", color=ORG, ms=16)
ax.annotate("one sample: about nine tenths\nof the whole average difference", (0, big * 1e3), (40, big * 1e3 * 0.75), fontsize=17, color=ORG, arrowprops=dict(arrowstyle="->", color=ORG, lw=2.5))
ax.text(n * 0.55, 8, "the other 339: close to zero,\nabout half each way", fontsize=17, color=BLUE, ha="center")
ax.axhline(0, color=INK, lw=1.5)
ax.set_xlabel("The 340 held-out samples, sorted", fontsize=16); ax.set_ylabel("Correct ears minus exchanged ears\n(action error, x 0.001)", fontsize=15)
ax.tick_params(labelsize=13); ax.set_xticks([])
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax2 = fig.add_axes([0.66, 0.14, 0.31, 0.72]); ax2.set_xlim(0, 30); ax2.set_ylim(0, 60); ax2.axis("off")
box(ax2, 0.5, 31, 29, 27, "Which audio it uses", "Zeroing the level-and-phase\nfeatures looks like audio off;\nzeroing the encoder tokens\nchanges almost nothing.\nReported only: inputs never\nseen in training", GRY, fs=19, bfs=15)
box(ax2, 0.5, 2, 29, 27, "What it does not show", "Not 'spatial audio cannot help'.\nThe check cannot separate:\ntoo little training or data,\nweak cues behind obstacles,\nrooms the released model\nalready trained on", ORG, fs=19, bfs=15)
foot(fig, "Post hoc description, not a change of the gate. Per-sample action losses from the run's saved file (losses.jsonl, local); what the one sample is, is not known. Source: hear-lab/LOG.md 2026-12-08; experiments/2026-12-05-audio-into-wnm3d/LOG.md 2026-12-08 (PR #196).")
save(fig, "10_train_v1_one_sample.png")

# 05 (v3) open decisions, after the first training run
fig = plt.figure(figsize=(FW, FH)); fig.suptitle("Open decisions", fontsize=28, fontweight="bold", y=0.955)
ax = fig.add_axes([0.03, 0.06, 0.94, 0.80]); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
cards = [("After a first run with no effect", ["Train longer or on more data", "Change how the features enter", "First test vision alone"]),
         ("Navigation test on this run", ["Run it anyway", "Not now (the rule)"]),
         ("First-arrival cue in the simulator", ["Measure it properly\nas part of the work", "Note it as a limit only"]),
         ("Engine settings", ["Stay with SoundSpaces 2.0's", "May leave them"]),
         ("Paper target", ["Interspeech 2027\n(deadline 2027-02-09)", "Another venue or date"]),
         ("Sound classes", ["Speech", "Animals", "Objects"]),
         ("Training money", ["The current credit", "More"])]
cw, ch = 30.5, 19.0
pos = [(1, 41), (34.75, 41), (68.5, 41), (1, 21), (34.75, 21), (68.5, 21), (1, 1)]
for (x, y), (title, opts) in zip(pos, cards):
    ax.add_patch(Rectangle((x, y), cw, ch, fc="white", ec=ORG, lw=3.5, ls="--"))
    ax.text(x + 1.2, y + ch - 1.0, "OPEN DECISION", fontsize=12, fontweight="bold", color=ORG, va="top")
    ax.text(x + 1.2, y + ch - 3.6, title, fontsize=17, fontweight="bold", color=INK, va="top")
    k = len(opts); top = y + ch - 6.6; bh = 3.0 if k == 3 else 3.7; gap = 0.5 if k == 3 else 0.8
    for i, o in enumerate(opts):
        by = top - (i + 1) * bh - i * gap
        ax.add_patch(Rectangle((x + 1.5, by), cw - 3, bh, fc="#fff4ec", ec=ORG, lw=2.5))
        ax.text(x + cw / 2, by + bh / 2, o, fontsize=13 if "\n" in o else 15, color=INK, ha="center", va="center", linespacing=1.1)
foot(fig, "Source: hear-lab/PLAN.md, LOG 2026-12-06 to 2026-12-08 and the findings on the previous slides.")
save(fig, "05_open_decisions_v3.png")
