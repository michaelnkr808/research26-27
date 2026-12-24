# Early stop in closed loop: what published work does

Direction: hear-lab. Requested by the planning lead (hear-planning), 2026-12-23, for the retraining that fixes train-fs1's early stop (LOG 2026-12-24, eighteenth and nineteenth addenda).

**Read depth.** Every paper or code file cited was fetched this session and searched by keyword, with the cited passages and tables read. None was read cover to cover. "Not found" means not found by those searches. All claims are `verified` (read) unless marked `speculative`.

## Short answer

For reaching the goal more often, the best-supported fix is DAgger-style relabelling: run the model in closed loop, have the teacher label the states it reaches, and train on those too. For early stops as such, the one paper that counts them before and after (X-Fly) shows no clear gain from DAgger; they roughly halved only with outcome-based RL afterwards. None of this is on an audio goal.

## 1. How audio-goal agents decide to stop: found

- Most use an explicit STOP action learned with the policy: SoundSpaces AudioGoal (1912.11474, Sec 4 to 5), SAVi (2012.11583, Sec 3), AVLEN (2210.07940, Sec 3), continuous AudioGoal (2206.08312, Sec 5.3), SAVN-CE (2603.19660, Sec 3), NaVLA2 (AAAI-26, Sec 3.1, 5.1), ADAPT (2610.15956, Sec 4.3, 5).
- Other designs: a separate audio stop classifier (1912.11684, Sec III-C); picking the agent's own cell as waypoint (AV-WaN, 2008.09622, Sec 3.4); a fixed rule on a predicted sound field (2405.02821, Sec III-D3); a small-motion or empty-trajectory rule, with stop targets also trained in (OmniEcho, 2609.23407, App. A).
- Loudness as the stop cue has weak support: ADAPT removes STOP for its zero-shot baselines that lack oracle information, calling loudness-based stopping "ill-posed"; AV-WaN guesses its premature stops near the goal come from loudness being hard to tell apart there (Sec 4).
- Stop errors in words only: AV-WaN (Sec 4) and SAVi (Sec 5) mention premature stops close to the goal, with no count.
- Stop errors with numbers: NaVLA2 Table 1, oracle success 0.433 against success 0.272. OmniEcho App. A.5.2, Tables 16 to 17, oracle success 52.89% against 16.22%, which its authors warn is not purely stopping errors. LH-AVLN (2607.03920, Table 2) also reports both and ties the gap partly to submit timing (multi-goal, not comparable). None of the three splits early from late.
- Not found in 17 audio papers: a policy that stops early and far from the source, or an ablation of a fix for the stop.

## 2. Episode ends in action-chunk training: found

There is no single convention.

| Treatment of the tail | Who (code commit read) |
|---|---|
| Pad and mask the padding out of the loss | ACT (tonyzhaozh/act@742c753), LeRobot ACT, pi0, pi0.5, SmolVLA (huggingface/lerobot@e536ac5), Fast-WAM (yuantianyuan01/FastWAM@7faa711) |
| Pad (repeat or hold) and count it | Diffusion Policy (real-stanford/diffusion_policy@5ba07ac), LeRobot Diffusion by default, openpi pi0 (Physical-Intelligence/openpi@215abfb, three files read) |
| Never start a chunk that runs past the end | GR00T default (NVIDIA/Isaac-GR00T@83485ee), OpenVLA-OFT (moojink/openvla-oft@e4287e9), DreamZero with its default `allow_padding_at_end: false` (dreamzero0/dreamzero@ab790c1; WNM-3D turns the same switch on), NoMaD / ViNT (robodhruv/visualnav-transformer@dca7981) |
| Explicit stop or distance output | RT-1 "terminate" (2212.06817), StreamVLN appends a STOP action (InternRobotics/StreamVLN@e48f6ff), NoMaD temporal distance head (2310.07896), Echo (2610.31569), AeroWAM (2612.12981), "Knowing When to Stop" (2612.19947) |

**WNM-3D** (2608.07267; TeleHuman/WNM-3D@7fe2d5f):
- No stop token or progress output found. STOP is read from motion: chunk path under 0.15 m, or a near-zero action (paper App. A.4.4, B.2; TeleHuman/GN0@c927781 `gn0/agents/remote.py`).
- `data/wnm_3d/interiorgs_wan22.yaml` sets `allow_padding_at_end: true`. Past the route's end the last pose and frame repeat, so padded actions are exactly zero motion.
- The action loss masks unused action dimensions only. All 32 time steps count (`wan_flow_matching_action_tf.py`).
- Nothing about padding at route ends found in the paper.
- **Our training used this loss and data pipeline unchanged** (`experiments/2026-12-05-audio-into-wnm3d/src/stopa_patch.py` header; no time mask found in `src/`), so padded steps were counted. The experiment LOG records `allow_padding_at_end: true` in train-fs1's own `conf.yaml`, and counts that 23% of training starts have a first block running past the route's end; 6% of all starts (about a quarter of those) are a full stop. Training routes are about half as long as the evaluation's.

`speculative`: masking the padding would remove the model's main example of stopping. The released model was trained with the same padding and stops near the route's end, so padding alone probably does not explain a stop at 3 m (it also had DAgger and a stop reward that our fine-tune did not repeat).

## 3. Fixes for stopping too early: found, none on audio

| Fix | What it gained | Where |
|---|---|---|
| DAgger on the same backbone (WNM-3D) | Seen: success 56.7 to 80.7, path length 7.0 to 13.9. Unseen: success 43.1 to 49.7, path length 5.9 to 13.2, SPL down 41.6 to 38.2. RL after it: 80.7 to 88.7 (seen), 49.7 to 53.5 (unseen); RL without DAgger first lowers success (56.7 to 47.1, 43.1 to 39.2) | 2608.07267, Table 4; large DAgger set (Table 6) |
| DAgger with STOP disabled in rollouts, STOP labelled at first arrival (X-Fly, aerial) | Test-seen, 8-step execution: success 16.45 to 63.46; never stops 47.78% to 0%; early stops 3.85% to 21.21% (seen), 3.98% to 37.18% (unseen). Single-step execution, where never-stopping is rare: early stops 19.13% to 17.41% (seen), 31.74% to 33.80% (unseen), about flat | 2610.21450, Sec 4.3, Tables 1, 3 |
| Outcome-based RL after DAgger (X-Fly) | Early stops 21.21% to 9.34% (seen), 37.18% to 21.04% (unseen): the clearest measured cut in premature stops | same |
| Progress auxiliary output | Small or mixed: alone it hurt in VLN-CE (success 0.23 to 0.21), helped only with augmentation (0.24, more with DAgger too); R2R unseen 0.42 to 0.44 | 2004.02857, Table 3; 1901.03035, Table 2 |
| Separate stop head, STOP loss weighting | Gains are for stopping too late or missing the stop (L2Stop 12.65 to 19.48 with weighting) | 2009.13112, Table 3; 2608.12308, Table 3 |
| Zero-motion "End labels" near the goal (H2E: chunk policy, small-motion stop, LoRA fine-tune; close to our setting) | With end labels, successful stops among runs that reach the goal 81.9% to 89.9%; overall success mixed (49.5 to 50.6 after two rounds, 46.6 to 44.9 after one). About stopping at the goal, not early stops | 2611.16246, Eq. 4, Table 8 |
| Stop reward and premature-STOP penalty in RL (WNM-3D Stage III) | Not ablated separately | 2608.07267, App. A.4.3 Eq. 40, A.4.4 Eq. 59 |

A ready recipe in the client we already use: in DAgger mode, when the policy stops outside the goal radius the teacher takes over for a step and the episode goes on (`dagger_stop_override`, on by default; TeleHuman/GN0@c927781 `gn0/agents/remote.py`, about lines 814 to 824). The WNM-3D passages read do not say whether its Stage II used it. In manipulation, stop demonstrations placed 20 steps early cost 26.8 points and 40 steps late 0.5 (2612.19947, Sec 1). L2Stop's Figure 3 shows a baseline that stops too early, as an example without a count.

Not found in the papers read: oversampling of terminal steps or longer training routes tested as a cure for premature stop. BabyWalk (2005.04625) shows short-path training transfers badly to long paths, but not through stop timing.

**Limits.** The WNM-3D paper does not say its expert-only model stopped early, and its oracle-success minus success gap grew with DAgger, so the gain is in reach, not shown in stop accuracy. X-Fly expects early stops to remain after DAgger.

To tell "stops too soon" from "would not have got there anyway": the free half, reading the saved rollouts, is largely done (experiment LOG 2026-12-24, "where train-fs1 stops"). The rest needs new closed-loop rollouts with the stop rule disabled (X-Fly's diagnostic), so a GPU, a quote and the owner's yes.

## Papers

- 1912.11474 SoundSpaces: Audio-Visual Navigation in 3D Environments
- 1912.11684 Look, Listen, and Act: Towards Audio-Visual Embodied Navigation
- 2008.09622 Learning to Set Waypoints for Audio-Visual Navigation
- 2012.11583 Semantic Audio-Visual Navigation
- 2210.07940 AVLEN
- 2206.08312 SoundSpaces 2.0
- 2405.02821 Sim2Real Transfer for Audio-Visual Navigation with Frequency-Adaptive Acoustic Field Prediction
- 2603.19660 Semantic Audio-Visual Navigation in Continuous Environments
- NaVLA2, AAAI-26, https://tanmingkui.github.io/files/publications/NaVLA2.pdf
- 2609.23407 OmniEcho
- 2610.15956 ADAPT
- Searched for the stop mechanism only, counted in the 17: 2607.03920 LH-AVLN, 2609.32224 RAO-Nav, 2202.10910 SAAVN, 2306.04047 CAVEN, 2610.14077 two-stage dynamic AVN, 2609.37084 BCNav
- 2410.24164 pi0; 2504.16054 pi0.5; 2503.14734 GR00T N1 (papers for code rows; SmolVLA read as code only)
- 2304.13705 ACT; 2303.04137 Diffusion Policy; 2502.19645 OpenVLA-OFT; 2602.15922 DreamZero; 2603.16666 Fast-WAM; 2212.06817 RT-1
- 2310.07896 NoMaD; 2306.14846 ViNT; 2507.05240 StreamVLN
- 2610.31569 Echo; 2612.12981 AeroWAM; 2612.19947 Knowing When to Stop (abstract area and matching passages)
- 2608.07267 WNM-3D
- 2610.21450 X-Fly; 2009.13112 Learning to Stop (urban VLN); 2004.02857 VLN-CE; 1901.03035 Self-Monitoring; 2608.12308 DreamFly; 2611.16246 (navigation VLA); 2005.04625 BabyWalk
