# OSF Preregistration (2): rekabet testi, alan metinleri (TASLAK)

[Köşeli parantezli notlar sana; yapıştırma. ⚑ işaretli yerler senin onayını bekleyen kararlar.]

## Title
Ö6 Tier 1, follow-up: competition assay between populations evolved with and without the information–outcome bond

## Description (metadata, short)
[Kısa özet] Follow-up to the preregistered Ö6 Tier 1 experiment (3D artificial pond; conditions 0, İ, S; 30 seeds each). Genomes from the final populations of different conditions compete in a shared standard pond with reproduction on and mutation off (Lenski-style competition assay). Primary predictions: genomes evolved with the information–outcome bond intact (0, İ) outcompete genomes evolved with it broken (S); genomes from 0 and İ are competitively equivalent. Registered after data collection of the main experiment ended and before any of its outcome measures (or any competition data) were viewed.

## Research Questions Or Hypotheses
Unit: one matched pair of runs (same seed number for between-condition pairs). Selection rate r = [ln(nA_end/nA_0) − ln(nB_end/nB_0)] / (steps/1000), averaged over three test ponds; r > 0 means group A outcompetes group B (0.5 continuity correction for an extinct group).

Y1. Genomes from condition 0 outcompete genomes from condition S under the condition-0 rule: r(0 vs S) > 0. One-sided Wilcoxon signed-rank test across 30 pairs.
Y2. Genomes from condition İ outcompete genomes from condition S under the İ rule: r(İ vs S) > 0. One-sided Wilcoxon signed-rank test.
Y1 and Y2 form the primary family (Holm, α = 0.05).

Secondary confirmatory family (separate Holm, α = 0.05), from a 2 × 2 design (pairing × rule) that separates genome effects from rule effects:
Y1b. 0 outcompetes S under the İ rule: r(0 vs S | İ rule) > 0.
Y2b. İ outcompetes S under the 0 rule: r(İ vs S | 0 rule) > 0.
Y5 (home advantage). İ genomes compete better against 0 genomes under their own rule: d = r(0 vs İ | 0 rule) − r(0 vs İ | İ rule) > 0, paired by seed number; one-sided Wilcoxon signed-rank. Support would indicate that the learning-progress signal shaped the evolved genomes (genome × rule interaction).

Y3 (equivalence). Genomes from 0 and İ are competitively equivalent: the 90% bootstrap CI (10,000 resamples, seed 0) of mean r(0 vs İ) lies within ±Δ under both rules, with Δ = 0.02 per 1,000 steps (over 20,000 steps, a shift of the competitor share from 0.50 to at most about 0.60). Entirely outside ±Δ under a rule → different; otherwise inconclusive.

Noise pilot and number of test ponds (k): before registration, a self-competition pilot was run (genomes of one run split at random into two labelled halves; seeds 1–5 of condition 0; 5 test ponds; 0 rule). Such halves cannot differ in fitness, so the pilot measures only demographic noise and gives no information about any hypothesis. k was set by a rule fixed before the pilot: k = ceil[(1.645 · s_pond / Δ)² / 30], bounded to 3 ≤ k ≤ 10, where s_pond is the pooled within-pair SD of r across test ponds. Pilot result (run 20 November 2026, 03:42–03:54): pair means of r = 0.0206, 0.0126, −0.0151, 0.0030, 0.0072 (no excluded pairs); s_pond = 0.0307; required k ≈ 1, so k = 3 (the lower bound). If k = 10 is insufficient, Y3 is reported as "not testable with this design"; Δ is not relaxed.

## Foreknowledge Of Data Or Evidence
[Seçenek: "Authors' limited observation of the data could not influence their analysis decisions."]

## Explanation Of Foreknowledge
The main experiment's data collection was complete (90 runs) when this plan was registered. No outcome measure of the main experiment (M_mem, M_plast, G, d_eta) had been viewed. The only competition data viewed are those of the noise pilot (self-competition of split halves of the same run), which carry no information about any hypothesis. Previously observed (and declared in the first registration): population counts at checkpoints, extinction status (no run went extinct in any condition), salt conservation; condition S had higher and more variable population sizes than 0 and İ, with declines in some runs in the second half. The competition code was tested only on tiny code-test runs (32 × 32 × 8 pond, 4,000 steps) that are not part of any dataset; those numbers were not used for design decisions other than verifying that the code runs. The analysis script and code are locked by sha256 hashes below.

## Study Type
Simulation study.

## Intention For Causal Interpretation
Direct inference on causal relationship(s).

## Blinding
No blinding is involved.

## Study Design
Within each pairing, 100 genomes are sampled (fixed generator) from the final population of each of the two runs, placed at their own final positions in a fixed standard pond (test seeds 777, 778, 779; same 3D pond as the main experiment), randomly interleaved, and run for 20,000 steps with reproduction on and mutation off. Group identity is carried by the genome's neutral gene (set to +1 / −1), which has no effect on the dynamics and is inherited unchanged when mutation is off. The S genome-shuffling rule is not applied. Group counts are recorded every 100 steps.

Pairings: 0–S and İ–S under both the 0 and İ rules (Y1, Y1b, Y2, Y2b); 0–İ under both rules (Y3, Y5); controls 0–0 under the 0 rule and İ–İ under the İ rule (seed i vs seed i+15, i = 1–15; expected r ≈ 0). Test ponds: seeds 777 onwards, k ponds per pair (see Hypotheses).

## Randomization
No random assignment. Genome sampling uses fixed generator seeds (1 for group A, 2 for group B, 3 for interleaving).

## Data Collection Procedures
All 90 runs of the main experiment were complete; no run went extinct. Runs of the locked script o6_rekabet.py on the result files (final genomes and positions) of the main experiment. Same hardware as the main experiment. Estimated duration: about 4 hours with k = 3, up to about 13 hours with k = 10.

## Sample Size
30 pairs for each between-condition pairing and rule; 15 pairs for each control; k test ponds per pair (averaged), k set by the noise pilot.

## Sample Size Rationale
Fixed by the 30 seeds per condition of the main experiment.

## Starting And Stopping Rules
Each competition runs exactly 20,000 steps. All pairings are run once.

## Manipulated Variables
Pairing (0–S, İ–S, 0–İ, controls) and rule (0 or İ).

## Measured Variables
Counts of each group every 100 steps; selection rate r; final share of group A.

## Indices
r as defined above (per 1,000 steps), averaged over the three test ponds per pair.

## Statistical Models
Locked script o6_rekabet_analiz.py. Y1, Y2 (primary) and Y1b, Y2b, Y5 (secondary): one-sided Wilcoxon signed-rank on pair-level values (≥ 6 pairs required), Holm-corrected within each family. Y3: bootstrap equivalence as above, separately under each rule; supported only if equivalent under both. Controls: two-sided Wilcoxon on r; a significant control result (p < 0.05) is reported as a warning of labelling or position bias.

## Transformations
None besides the log-ratio in r.

## Inference Criteria
Holm-adjusted p < 0.05 within each family (primary: Y1, Y2; secondary: Y1b, Y2b, Y5); equivalence rule for Y3.

## Data Inclusion And Exclusion
A pair is excluded if either source run went extinct or has fewer than 100 individuals. Excluded counts are reported.

## Missing Data
No imputation.

## Other Planned Analysis
Exploratory: time course of the S share in 0–S pairs (median share at start, middle, end; fraction of pairs where S share declines).

## Other
AI use disclosed as in the first registration (Claude, Anthropic, Opus 5.5). Locked code (sha256):
o6_rekabet.py b2894b9c11610d3a8058fc5f241a05a1865443dcd76087772b05e7e216b56ecc
o6_rekabet_analiz.py 02e2e273d5ff7cb26f593850d6d740166dfe412a0a6d69966cab28f4a5044004
o6_jax.py 3003edfee6bbb0a0e49982731ca58176375cb85f55e5acec84735c79b9869140 (unchanged main engine)
o6_kademe1.py 1cbec5d3da7f0aa37fee7f2fb136dd67d6db79766c09c72b1f1c1b29de5537c6 (unchanged)
