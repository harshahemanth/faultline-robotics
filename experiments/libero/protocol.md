# Paired ACT experiment, locked before evaluation

Use LIBERO-Object task 0 and the published reset matrix in [design.py](design.py).
Run two frozen, state-only LeRobot ACT policies. Training consumed all 16
successful scripted demonstrations per policy at indices 21–36. The only
teacher parameter varied was the requested carry height. Native success
determined demonstration eligibility. No neighbor observations enter ACT.
Development used 0 and 37–39, including a 0.16 m teacher that struggled
with placement. Keep those results separate. Leave 40–49 unused.

| Policy | Teacher height | Frozen weights and normalization SHA-256 |
| --- | ---: | --- |
| A | 0.19 m | `9d1e80d6572b2dec057ea96e8f7758f4fc6f60509330fe54a9e8e66b74019350` |
| B | 0.21 m | `117a8213f990a891db93ca0de6fd0b63411792fc80a21a0d597df13ba5f4b14c` |

1. Run exactly one closed-loop episode per checkpoint on each reset 1–20,
   using seed 1000 + index. Match initial state hashes, simulator versions
   and settled baseline poses. Use 10 no-op controls, 25 integrations per
   control, 2 ms per integration, up to 280 policy actions. End on the first
   native success or at the horizon.
2. Apply the same [five-neighbor rules](README.md#fixed-protocol) to every
   physics sample. A translation strictly above 10 mm or rotation strictly
   above 0.2 rad relative to the settled start is a violation. Keep any
   missing or interrupted episodes. Withhold a paired result unless all
   20 pairs are complete. Any reruns for reproducibility are separate.
3. Primary outcome is native success with no violation. Report success,
   neighbor violations, combined passes and missing evidence separately.
   Give the change in combined passes (B minus A), counts changing each
   way and a two-sided exact binomial sign test on discordant pairs.
   For a conservative 95% interval on the paired difference, subtract
   the opposite endpoints of two 97.5% Clopper–Pearson intervals on the
   fractions improving and regressing. These calculations assume independent
   sampled pairs. The 20 supplied starts are fixed and may be similar, so
   interpret the counts descriptively. Do not generalize to other tasks,
   physical robots, visual policies or other training seeds.
