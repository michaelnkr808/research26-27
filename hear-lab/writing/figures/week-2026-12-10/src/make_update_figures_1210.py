# Pictures for the 2026-12-10 meeting update (hear-lab). Run: python make_update_figures_1210.py <outdir>
# Same layout as week-2026-12-03: each picture is drawn on 19.2 x 9.2 in and padded onto a white 1920 x 1080 canvas, white strip left under it for the slide's text box.
# Numbers (all from origin/main files, read 2026-12-05, none recomputed here):
#  02, 03: experiments/2026-12-03-encoder-check/README.md "Results (main-v1)" items 1 to 3 and 5 (set A = unseen rooms and unseen clips, 10 s, 300 scenes; R4 per-frame table)
#  04: experiments/2026-12-05-audio-into-wnm3d/LOG.md, stop C entry (stopc-v1: 11,270 occluded steps over 143 episodes) and render noise test entry (noise-v1: 1,169 occluded and 271 line-of-sight steps)
import sys, os, io
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image
out = sys.argv[1]
INK = "#222"; BLUE = "#1f5fa8"; ORG = "#d9480f"; GRN = "#2a8a4a"; GRY = "#555555"; LGRY = "#bbbbbb"
FW, FH = 19.2, 9.2
def save(fig, name):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100); plt.close(fig); buf.seek(0)
    im = Image.open(buf).convert("RGB"); can = Image.new("RGB", (1920, 1080), "white"); can.paste(im, (0, 0)); can.save(os.path.join(out, name))
import textwrap, math
def r2(v): return f"{math.floor(v * 100 + 0.5) / 100:.2f}"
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

# 01 the plan since 12/03: one task, four parts
fig, ax = canvas("Plan: one task, navigation, in four parts")
xs = [1, 25.75, 50.5, 75.25]; w = 23.5
parts = [("Part 1\nEncoder check", "Does the audio encoder's\noutput carry which side\neach sound is on?", "Answered", GRN, "-"),
         ("Part 2\nAudio into WNM-3D", "Add the encoder's output\nto the navigation model.\nOne training run, a go\nor no-go", "Checks before training", BLUE, "-"),
         ("Part 3\nThree navigation tests", "Target goes silent\nA distractor sound\nA same-class sound", "After Part 2", GRY, "--"),
         ("Part 4\nA fix", "Only if Part 3 shows\na failure worth fixing", "Not planned yet", GRY, "--")]
for x, (h_, b_, st, c, ls) in zip(xs, parts):
    box(ax, x, 18, w, 32, h_, b_, c, fs=21, bfs=17.5, ls=ls)
    ax.text(x + w / 2, 13, st, fontsize=21, fontweight="bold", color=c, ha="center", va="center")
for i in range(3): arrow(ax, (xs[i] + w + 0.2, 34), (xs[i + 1] - 0.2, 34), INK, ms=26)
ax.text(1, 4.5, "Same simulator as before: WNM-3D's rooms, the RLR sound engine, two ears with the MIT KEMAR head.", fontsize=17, color=GRY, va="center")
foot(fig, "Source: hear-lab/decisions/004-wam-navigation-with-source-tracking.md and PLAN.md (Now).")
save(fig, "01_plan_four_parts.png")

# 02 encoder check: which point in the model
fig = plt.figure(figsize=(FW, FH)); fig.suptitle("Part 1: the spatial branch passes the bar; the last point does not", fontsize=28, fontweight="bold", y=0.955)
ax = fig.add_axes([0.30, 0.20, 0.66, 0.59])
names = ["MiDashengLM-Spatial T1\nspatial branch output", "MiDashengLM-Spatial T2\nafter joining the meaning branch", "MiDashengLM-Spatial T3\nwhat the language model receives", "Hand-built reference\nlevel and phase differences"]
two = [0.965, 0.931, 0.811, 0.942]; low = [0.938, 0.902, 0.783, 0.915]; one = [0.514, 0.526, 0.490, 0.490]
cols = [GRN, ORG, ORG, GRY]
ys = list(range(len(names)))[::-1]
for y, v, l, o, c in zip(ys, two, low, one, cols):
    ax.barh(y, v, height=0.52, color=c, alpha=0.9)
    ax.plot([l, l], [y - 0.26, y + 0.26], color="white", lw=3)
    ax.plot([o], [y], marker="D", color="white", mec=INK, mew=2, ms=11, zorder=5)
    ax.text(v + 0.012, y, r2(v), fontsize=21, fontweight="bold", va="center", color=INK)
ax.axvline(0.90, color=INK, ls="--", lw=2.5)
ax.text(0.90, len(names) - 0.42, "pass bar 0.90\n(on the low end of the range)", fontsize=15, ha="center", va="bottom", color=INK)
ax.axvline(0.5, color=LGRY, ls=":", lw=2.5)
ax.set_yticks(ys); ax.set_yticklabels(names, fontsize=17)
ax.set_xlim(0.4, 1.05); ax.set_ylim(-0.6, len(names) - 0.1)
ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.tick_params(axis="x", labelsize=16)
ax.set_xlabel("Share of test sounds placed on the correct side", fontsize=18)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.text(0.30, 0.088, "Bar = two-ear input. White tick = low end of the 95% range. White diamond = same clips on one channel (chance is 0.5).", fontsize=14.5, color=GRY)
foot(fig, "One still sound, unseen rooms and unseen clips (set A, 300 scenes, 10 s). Source: experiments/2026-12-03-encoder-check/README.md, Results (main-v1), items 1 to 3 and 5. Spatial-AST failed the known-answer check and was parked.")
save(fig, "02_encoder_check_taps.png")

# 03 encoder check: what T1 carries and where it weakens
fig = plt.figure(figsize=(FW, FH)); fig.suptitle("Part 1: what the spatial branch (T1) carries, and where it weakens", fontsize=28, fontweight="bold", y=0.955)
ax = fig.add_axes([0.32, 0.20, 0.64, 0.59])
rows = ["Left or right\none still sound", "Left or right, each of\ntwo still sounds", "Left or right, each of\nthree sounds (two asked)", "Front or back\none still sound", "Left or right, per moment\none moving sound", "Left or right, per moment\ntwo moving sounds"]
t1 = [0.965, 0.919, 0.917, 0.725, 0.858, 0.717]
ref = [0.942, 0.894, 0.860, None, 0.836, 0.657]
cc = [GRN, GRN, GRN, ORG, ORG, ORG]
ys = list(range(len(rows)))[::-1]
for y, v, rf, c in zip(ys, t1, ref, cc):
    ax.barh(y, v, height=0.52, color=c, alpha=0.9)
    ax.text(v + 0.012, y, r2(v), fontsize=20, fontweight="bold", va="center")
    if rf is not None: ax.plot([rf], [y], marker="D", color="white", mec=INK, mew=2, ms=11, zorder=5)
ax.axvline(0.5, color=LGRY, ls=":", lw=2.5); ax.text(0.5, len(rows) - 0.35, "chance", fontsize=14, ha="center", color=GRY)
ax.set_yticks(ys); ax.set_yticklabels(rows, fontsize=16)
ax.set_xlim(0.4, 1.05); ax.set_ylim(-0.6, len(rows) - 0.1)
ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.tick_params(axis="x", labelsize=16)
ax.set_xlabel("Share correct", fontsize=18)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.text(0.32, 0.088, "White diamond = hand-built level and phase reference, same scenes. Green: carried. Orange: weak.", fontsize=14.5, color=GRY)
foot(fig, "Rows 1 to 4: unseen rooms and unseen clips (set A), 10 s, features averaged over the clip. Rows 5 and 6: the scored run's control scenes, per 0.1 s, rooms and clips seen in training. Source: Results (main-v1), items 1, 5, README.")
save(fig, "03_encoder_check_limits.png")

# 04 render finding
fig = plt.figure(figsize=(FW, FH)); fig.suptitle("Simulator: the first-arrival left/right cue behind obstacles is unstable", fontsize=28, fontweight="bold", y=0.955)
axa = fig.add_axes([0.14, 0.26, 0.34, 0.46]); axb = fig.add_axes([0.60, 0.26, 0.36, 0.46])
fig.text(0.04, 0.80, "Is the first-arrival cue right? (out of sight)", fontsize=20, fontweight="bold")
fig.text(0.56, 0.80, "Same first-arrival side after a 1 mm move?", fontsize=20, fontweight="bold")
labs = ["Planned engine\nsettings", "Indirect sound\nswitched off"]
right = [0.479, 0.998]; wrong = [0.133, 0.0]; nocue = [0.388, 0.002]
yy = [1, 0]
axa.barh(yy, right, height=0.5, color=GRN, label="right side")
axa.barh(yy, wrong, left=right, height=0.5, color=ORG, label="wrong side")
axa.barh(yy, nocue, left=[a + b for a, b in zip(right, wrong)], height=0.5, color=LGRY, label="no cue")
axa.text(0.239, 1, "0.48", fontsize=22, fontweight="bold", color="white", ha="center", va="center")
axa.text(0.499, 0, "1.00", fontsize=22, fontweight="bold", color="white", ha="center", va="center")
axa.set_yticks(yy); axa.set_yticklabels(labs, fontsize=17); axa.set_xlim(0, 1); axa.set_ylim(-0.6, 1.6)
axa.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); axa.tick_params(axis="x", labelsize=15)
axa.set_xlabel("Share of out-of-sight steps", fontsize=17)
axa.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=15, frameon=False)
for s in ["top", "right"]: axa.spines[s].set_visible(False)
rays = ["500 rays\n(planned)", "2,000 rays", "8,000 rays"]
oos = [0.554, 0.616, 0.612]; los = [0.985, 0.970, 0.967]
xx = [0, 1, 2]; bw = 0.36
axb.bar([x - bw / 2 for x in xx], oos, width=bw, color=ORG, label="out of sight")
axb.bar([x + bw / 2 for x in xx], los, width=bw, color=BLUE, label="in sight")
for x, v in zip(xx, oos): axb.text(x - bw / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=18, fontweight="bold")
for x, v in zip(xx, los): axb.text(x + bw / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=18, fontweight="bold")
axb.set_xticks(xx); axb.set_xticklabels(rays, fontsize=17); axb.set_ylim(0, 1.15); axb.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); axb.tick_params(axis="y", labelsize=15)
axb.set_ylabel("Share of steps with the same side", fontsize=17)
axb.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=15, frameon=False)
for s in ["top", "right"]: axb.spines[s].set_visible(False)
foot(fig, "Left: 143 episodes, 11,270 out-of-sight steps, one host (indirect sound: the part that bounces off walls). Right: Step 2's 12 episodes, 1,169 out-of-sight and 271 in-sight steps, one host. Source: experiments/2026-12-05-audio-into-wnm3d/LOG.md, stop C and noise-test entries.")
save(fig, "04_render_cue_out_of_sight.png")

# 05 open decisions
fig = plt.figure(figsize=(FW, FH)); fig.suptitle("Open decisions", fontsize=28, fontweight="bold", y=0.955)
ax = fig.add_axes([0.03, 0.06, 0.94, 0.80]); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
cards = [("First training run's audio input", ["Encoder features alone", "Encoder features plus\nlevel-and-phase features"]),
         ("First-arrival cue in the simulator", ["Measure it properly\nas part of the work", "Note it as a limit only"]),
         ("Engine settings", ["Stay with SoundSpaces 2.0's", "May leave them"]),
         ("Navigation tests", ["The three as planned", "Changed"]),
         ("Paper target", ["Interspeech 2027\n(deadline 2027-02-09)", "Another venue or date"]),
         ("Sound classes", ["Speech", "Animals", "Objects"]),
         ("Training money", ["The current credit", "More"])]
cw, ch = 30.5, 19.0
pos = [(1, 41), (34.75, 41), (68.5, 41), (1, 21), (34.75, 21), (68.5, 21), (1, 1)]
for (x, y), (title, opts) in zip(pos, cards):
    ax.add_patch(Rectangle((x, y), cw, ch, fc="white", ec=ORG, lw=3.5, ls="--"))
    ax.text(x + 1.2, y + ch - 1.0, "OPEN DECISION", fontsize=12, fontweight="bold", color=ORG, va="top")
    ax.text(x + 1.2, y + ch - 3.6, title, fontsize=17, fontweight="bold", color=INK, va="top")
    n = len(opts); top = y + ch - 6.6; bh = 3.0 if n == 3 else 3.7; gap = 0.5 if n == 3 else 0.8
    for i, o in enumerate(opts):
        by = top - (i + 1) * bh - i * gap
        ax.add_patch(Rectangle((x + 1.5, by), cw - 3, bh, fc="#fff4ec", ec=ORG, lw=2.5))
        ax.text(x + cw / 2, by + bh / 2, o, fontsize=13 if "\n" in o else 15, color=INK, ha="center", va="center", linespacing=1.1)
foot(fig, "Source: hear-lab/PLAN.md (For the PI), LOG 2026-12-06 and the findings on the previous slides.")
save(fig, "05_open_decisions.png")

# 06 Part 2: checks before training
fig, ax = canvas("Part 2: checks before any training")
box(ax, 1, 16, 30, 34, "Timed training step", "A batch of 12 fits one\n80 GB card, not a 48 GB one\nAbout 22 s a step\nSaved trainable weights\nabout 1.2 GB", GRN, bfs=18)
box(ax, 35, 16, 30, 34, "Per-step encoder check", "Does the encoder's output\nname the target's side at\neach step of an episode?\nResult on the next slide", GRN, bfs=18)
box(ax, 69, 16, 30, 34, "Ten-episode run,\nend to end", "Running\nNo result yet", BLUE, bfs=20, ls="--")
ax.text(16, 11.5, "Done", fontsize=22, fontweight="bold", color=GRN, ha="center"); ax.text(50, 11.5, "Done", fontsize=22, fontweight="bold", color=GRN, ha="center"); ax.text(84, 11.5, "In progress", fontsize=22, fontweight="bold", color=BLUE, ha="center")
ax.text(1, 4.5, "Nothing is trained yet.", fontsize=19, color=INK, va="center")
foot(fig, "Source: experiments/2026-12-05-audio-into-wnm3d/README.md and LOG.md (timed step, per-step check); hear-lab/LOG.md 2026-12-06 (ten-episode run).")
save(fig, "06_part2_checks.png")

# 07 per-step encoder check
fig = plt.figure(figsize=(FW, FH)); fig.suptitle("Per-step check: the encoder reads the side with line of sight, only weakly without", fontsize=26, fontweight="bold", y=0.955)
ax = fig.add_axes([0.08, 0.22, 0.86, 0.55])
names = ["MiDashengLM-Spatial\nspatial branch (T1)", "Level and phase differences\n(hand-computed)", "Level differences only\n(hand-computed)"]
LOS = [[0.930000985901607,0.908010897365149,0.9493695437097095],[0.9227053140096618,0.9016494183950479,0.9412147303386043],[0.8579315784284728,0.821072053296681,0.887243321392774]]
OCC = [[0.5789671094322615,0.546339564534058,0.6094497603865072],[0.7383190207261439,0.6909107163019449,0.7817317302230732],[0.5383882836139514,0.5063732268980154,0.5682554442871995]]
bw = 0.34
for i, (l, o) in enumerate(zip(LOS, OCC)):
    ax.bar(i - bw / 2, l[0], width=bw, color=BLUE, yerr=[[l[0] - l[1]], [l[2] - l[0]]], capsize=7, ecolor=INK)
    ax.bar(i + bw / 2, o[0], width=bw, color=ORG, yerr=[[o[0] - o[1]], [o[2] - o[0]]], capsize=7, ecolor=INK)
    ax.text(i - bw / 2, l[2] + 0.02, r2(l[0]), ha="center", fontsize=21, fontweight="bold")
    ax.text(i + bw / 2, o[2] + 0.02, r2(o[0]), ha="center", fontsize=21, fontweight="bold")
ax.axhline(0.5, color=LGRY, ls=":", lw=2.5); ax.text(2.55, 0.505, "guessing", fontsize=14, color=GRY, ha="right", va="bottom")
ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=17); ax.set_ylim(0.4, 1.05); ax.tick_params(axis="y", labelsize=15)
ax.set_ylabel("Share of steps with the target's side right", fontsize=17)
ax.bar([0], [0], color=BLUE, label="with line of sight"); ax.bar([0], [0], color=ORG, label="out of sight")
ax.legend(loc="upper right", fontsize=16, frameon=False)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.text(0.08, 0.115, "Bars: newest one-second bin, linear probes only; lines: 95% range. Each panel uses the probe the plan fixed for it. Out of sight, T1 reads 'partly, above guessing'.", fontsize=14.5, color=GRY)
foot(fig, "648 episodes (3,381 steps with line of sight, 12,454 out of sight). Line of sight: plain accuracy, probe trained on all windows. Out of sight: balanced accuracy, probe trained on out-of-sight windows only. Source: experiments/2026-12-05-audio-into-wnm3d/results/stopd-v1/summary.json and README.md (stop D).")
save(fig, "07_per_step_encoder_check.png")

# 08 why: the front end drops phase
fig, ax = canvas("Why: the encoder's front end keeps level per ear and drops phase")
box(ax, 1, 30, 20, 16, "Left ear\nsignal", "", GRY, fs=18)
box(ax, 1, 8, 20, 16, "Right ear\nsignal", "", GRY, fs=18)
box(ax, 28, 30, 22, 16, "Log-mel power", "level kept,\nphase dropped", ORG, fs=19, bfs=17)
box(ax, 28, 8, 22, 16, "Log-mel power", "level kept,\nphase dropped", ORG, fs=19, bfs=17)
box(ax, 57, 15, 18, 24, "Spatial\nbranch (T1)", "level per ear over\ntime and frequency", ORG, fs=18, bfs=16)
for y in (38, 16): arrow(ax, (21.3, y), (27.7, y), ms=24)
for y in (38, 16): arrow(ax, (50.3, y), (56.7, 27 + (4 if y > 27 else -4)), ms=24)
box(ax, 81, 30, 18, 16, "Open choice", "Add hand-computed\nlevel-and-phase\nfeatures?", ORG, fs=16, bfs=14.5, ls="--")
ax.text(1, 3.5, "Ours: link between the dropped phase and the weak out-of-sight reading is a reading, not tested. From the code: the front end (literature note, open PR #180).", fontsize=15, color=GRY, va="center")
foot(fig, "Source: hear-lab/literature/survey/2026-12-06-hand-crafted-binaural-cues-and-spatial-encoder-inputs.md (open pull request #180); hear-lab/LOG.md 2026-12-06, third entry.")
save(fig, "08_front_end_drops_phase.png")
