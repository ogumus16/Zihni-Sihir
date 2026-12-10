# OSF Preregistration: metinler

Her başlık formdaki bir alana karşılık geliyor; alttaki İngilizce metni o alana yapıştır. Formda başlıkların sırası ya da adı biraz farklıysa en yakın alanı kullan. Köşeli parantez içindeki notlar Türkçe ve sana yönelik; onları yapıştırma.

---

## Title

Ö6 Tier 1: Does memory-using behaviour evolve without an intrinsic learning-progress signal, and does it require the bond between an organism's information and its own outcomes? A 3D artificial-life experiment

## Description

We evolve populations of simple agents in a simulated 3D pond (128 × 128 × 32 cells). Each agent is controlled by a small recurrent neural network with evolvable Hebbian plasticity and a signed value output. The pond has:

- a day–night cycle in which temperature lags behind light
- weather noise
- light that weakens with depth
- a closed nutrient-salt cycle
- a rock at the bottom that is the only source of chemical energy
- predation
- waste

The experiment asks three questions:

1. Do agents evolve behaviour that relies on internal memory when no intrinsic learning-progress signal is provided?
2. Does adding such a signal change how much memory is used?
3. Does adaptation need each individual's information to stay tied to that individual's own outcomes?

Memory use is measured by ablation in a standardized test pond: we compare energy gain when memory is intact with energy gain when the recurrent state is reset at every step.

The full design, the pilot history and the decision log are in the attached / linked document o6_deney_tasarimi.md (in Turkish). The file README_OSF.md gives an English summary.

## Hypotheses

Primary hypotheses (Holm correction across H1, H3a, H3b; α = 0.05):

H1. In condition 0, where no learning-progress signal is provided, evolved genomes use memory: M_mem > 0. M_mem is defined under Measured variables.

H3a. When the link between an individual's information and its own outcomes is broken (condition S), more populations go extinct than in condition 0.

H3b. Among populations that survive, energy gain G in the standard test is lower in condition S than in condition 0.

The prediction K1-c is supported if H3a or H3b is supported. It is refuted if neither is supported and G in condition S is not lower than in condition 0.

H2 (equivalence). Memory use does not depend on the learning-progress signal. This is tested with the 90% bootstrap confidence interval of M_mem(İ) − M_mem(0):

- If the interval lies entirely within ±0.05, the two are equivalent and H2 is supported.
- If the interval lies entirely above +0.05 and H1 is not supported, memory use depends on the signal.
- Any other result is inconclusive.

## Study type

Other: computational simulation experiment (artificial life / evolutionary computation).

## Blinding

No blinding is involved. All analysis is done by a script that was locked before data collection, and the outcome measures are computed automatically.

## Study design

The design has three conditions, with 30 independent random seeds per condition. Each run lasts 1,000,000 time steps.

- **Condition 0:** agents have evolvable plasticity and a value output. There is no intrinsic learning-progress signal.
- **Condition İ:** learning progress, meaning the decrease in the agent's own prediction error, increases plasticity and reduces exploration.
- **Condition S:** the same as condition 0, but every 10 steps all genomes are randomly reassigned across individuals. This breaks the link between an individual's information and its own outcomes.

At the end of each run, a standard pond test is carried out (see Measured variables).

## Randomization

Each run uses its own random seed, numbered 1 to 30 in each condition. The test ponds use the fixed seeds 777, 778 and 779. The 200 genomes tested from each run are sampled with a fixed generator (seed 0).

## Existing data

[Formda bir seçim listesi çıkacak. "Registration prior to analysis of the data" seçeneğini seç; adı biraz farklıysa en yakınını seç.]

## Explanation of existing data

Data collection began on 18 November 2026, before this registration was submitted. When the registration was submitted:

- condition 0 (seeds 1–10) and condition İ (seeds 1–10) had finished
- condition S (seeds 1–10) was running

No outcome measure (M_mem, M_plast, G, d_eta) had been computed or looked at. The only things inspected were operational checks: whether a run crashed, population counts at checkpoints, extinction, conservation of the closed salt cycle, and whether the test results had been written.

During the run we noticed that the population in condition S was higher than expected. Before any outcomes were viewed, we recorded this together with the decisions it led to (section 15 of the design document). The hypotheses, analysis script and exclusion rules had been fixed, and the code locked with sha256 hashes, before data collection began (sections 11, 12 and 14).

## Data collection procedures

The simulation is written in JAX and runs on a single NVIDIA GTX 1650 GPU under WSL2, with 10 seeds run in parallel. Results are saved every 50,000 steps, and an interrupted run resumes from the last saved point.

For each seed the following are saved:

- the final genomes, positions, energies and learned weights
- population time series sampled every 10 steps
- summary logs every 1,000 steps
- the results of the standard pond test

## Sample size

30 seeds per condition, giving 90 runs in total.

## Sample size rationale

This number was set by the available computing time: about 0.4 GPU-hours per seed. It is large enough for the one-sample Wilcoxon test (H1) and for the two-sample comparisons. No formal power analysis was done because no prior estimates of effect size were available.

## Stopping rule

Every run lasts exactly 1,000,000 steps unless the population goes extinct first. The number of seeds is fixed in advance, and no decision to stop is based on the data.

## Manipulated variables

Condition: 0, İ or S, as described under Study design.

## Measured variables

In the standard pond test, 200 genomes are sampled from each surviving run. Each genome is placed at its own final position in a fixed pond. Reproduction is switched off and the test runs for 3,000 steps with each of the three test seeds. The test is run in three modes:

- control
- memory reset: the recurrent state is set to zero at every step
- plasticity frozen: weights do not change during the agent's lifetime

From these we compute:

- G = mean energy gain per agent per step in control mode, averaged over the three test seeds
- M_mem = (G_control − G_reset) / G_control
- M_plast = (G_control − G_frozen) / G_control
- d_eta = mean |plasticity gene| − mean |neutral gene| in the final population
- extinction (yes/no) and the step at which it occurred

## Indices

M_mem and M_plast are relative losses of energy gain, defined above.

## Statistical models

- H1: one-sided Wilcoxon signed-rank test of M_mem > 0 in condition 0. This requires at least 6 runs that can be analysed.
- H3a: one-sided Fisher exact test of whether the extinction rate is higher in S than in 0.
- H3b: one-sided Mann–Whitney U test of whether G is lower in S than in 0, among runs that survived.
- H2: bootstrap with 10,000 resamples to obtain the 90% confidence interval of the difference in mean M_mem between İ and 0. The equivalence bounds are ±0.05.

Everything is computed by the locked script o6_analiz.py.

## Transformations

None.

## Inference criteria

- H1, H3a and H3b are corrected together with the Holm method; a hypothesis is supported if its adjusted p < 0.05.
- H2 is decided by the equivalence rule given under Hypotheses.
- Secondary analyses are uncorrected and are reported only as exploratory.

## Data exclusion

A run is excluded from the M measures if:

- its population went extinct
- it has fewer than 20 surviving agents
- its control gain G ≤ 0

The number excluded is reported for each condition. If more than 30% of runs in a condition go extinct, that condition's M results are labelled "unreliable". If more than 30% of runs in a condition reach 98% of the population cap (3,000), that condition's M results are labelled "cap-affected".

## Missing data

Runs that are excluded are reported and not imputed. A run that fails for technical reasons is resumed from its last saved point and is not replaced with a new seed.

## Exploratory analysis

These analyses are exploratory and are not tests of the predictions:

- M_plast > 0 in conditions 0 and İ
- d_eta ≠ 0
- the number of runs in which light-based production appears
- the fraction of time agents are asleep
- added after data collection had started, and therefore labelled post hoc:
  - the amplitude of within-day population oscillation over time, and how it relates to temperature and light
  - why the population in condition S is higher

## Other

The code is locked by its sha256 hashes:

- o6_jax.py: 3003edfee6bbb0a0e49982731ca58176375cb85f55e5acec84735c79b9869140
- o6_kademe1.py: 1cbec5d3da7f0aa37fee7f2fb136dd67d6db79766c09c72b1f1c1b29de5537c6
- o6_colab.py: 4f4348e66e249c8be832cffbca0c1e07677722b1e21b9d726beae4017e41b882
- o6_analiz.py: c0665e01984f2b19a265e1a3cf41a5c2a05dba97c9ab5ee8e1c88d8405ae3057

Use of AI: the simulation code, the statistical analysis plan, the literature review and the document drafts were produced interactively with Claude (Anthropic, Opus 5.5). The author is responsible for the research question, the design decisions and the oversight of all results. Conversation logs are available on request.
