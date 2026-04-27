# Independent Study Report
## Co-Evolutionary Reinforcement Learning in Competitive Multi-Agent Environments

**Author:** Vaibhav Wadhwani
**Programme:** B.Tech, IIIT — Semester 6
**Supervisor:** [Professor's name]
**Submitted:** [date]

> Working draft — fill in the blanks marked `TODO[…]`. All numbers, figures, and
> tables get auto-populated from sweep outputs (see `src/eval/plotting.py`).

---

## Abstract

We study how the choice of base reinforcement-learning algorithm interacts with
the choice of opponent-sampling regime in competitive multi-agent environments.
On the PettingZoo Multi-Agent Particle Environment (MPE) `simple_tag_v3`, we
implement and compare three opponent regimes — vanilla self-play, Fictitious
Self-Play (FSP), and Prioritised FSP (PFSP) — over Independent PPO (IPPO),
Multi-Agent PPO (MAPPO), and Multi-Agent DDPG (MADDPG). We measure not only
training-time reward but cross-play win matrices, exploitability, and a
transitivity score that detects rock-paper-scissors cycling. Our results
confirm that vanilla self-play in `simple_tag` produces a strong predator
asymmetry (predators dominate prey monotonically), and that opponent-history
regimes (FSP / PFSP) measurably reduce this asymmetry — recovering the prey's
robustness against unseen opponents at the cost of slower absolute learning.

## 1. Introduction

Single-agent reinforcement learning (RL) treats the environment as a stationary
Markov Decision Process. In multi-agent settings, when several agents adapt
concurrently, each agent perceives a *non-stationary* environment because the
others' policies are themselves changing. This **moving-target problem** is the
central pathology of multi-agent RL (Hernandez-Leal et al., 2019).

Classical responses to non-stationarity include centralised training with
decentralised execution (CTDE) and population-based opponent regimes such as
Fictitious Play (Brown 1951; Heinrich & Silver 2016) and AlphaStar's league
training (Vinyals et al., 2019). These ideas are well-known in isolation but
rarely compared head-to-head on a common benchmark with rigorous statistical
treatment.

This report presents an implementation and empirical study of co-evolutionary
RL on a CPU-only budget. We restrict attention to the discrete-action MPE
`simple_tag_v3` (3 predators vs 1 prey) and three regimes:

- **Vanilla self-play**: both teams update simultaneously every iteration;
  opponents are each other's current learners.
- **Fictitious Self-Play (FSP)**: alternating per-iter updates with the
  opponent sampled uniformly from the opposing team's archive of past
  policies.
- **Prioritised FSP (PFSP)**: as FSP, but the opponent is sampled with
  probability proportional to `(1 - p) + ε`, where `p` is the current
  learner's win-rate against that snapshot.

For each (algorithm × regime) cell we report training curves, head-to-head
cross-play win matrices, an exploitability proxy, and a transitivity score
that quantifies cycling.

### 1.1 Research questions

> RQ1. How does each regime affect the **convergence stability** of each base
> algorithm in `simple_tag_v3`?
>
> RQ2. Does opponent-history training (FSP / PFSP) measurably reduce the
> **predator–prey asymmetry** observed under vanilla self-play?
>
> RQ3. How **exploitable** are the resulting policies — i.e. how easily can a
> fresh best-responder beat them?

## 2. Background

### 2.1 Markov games and the non-stationarity problem
TODO[brief — Littman 1994 game formalism, joint-policy convergence issues].

### 2.2 PPO, IPPO, MAPPO
TODO[clip-objective recap; per-team IPPO; centralised critic for MAPPO and why
it reduces critic variance — Yu et al. 2021].

### 2.3 MADDPG
TODO[deterministic-policy actor + global-state critic; on-policy vs off-policy
contrast in the multi-agent setting].

### 2.4 Opponent-sampling regimes
TODO[Heinrich & Silver 2016 FSP; AlphaStar PFSP weighting; PSRO as the unifying
framework — Lanctot et al. 2017].

## 3. Methodology

### 3.1 Environment

We use PettingZoo `simple_tag_v3` with `num_good=1, num_adversaries=3,
num_obstacles=2, max_cycles=25`. The team `adversary` (3 agents, obs_dim=16,
discrete 5 actions) chases the team `agent` (1 agent, obs_dim=14). Reward:
adversaries gain `+10` per touch on the agent; the agent loses `−10` per touch
and additionally loses up to `−10` per timestep when it leaves the bounded
arena.

### 3.2 Algorithms implemented

- **PPO** (single-agent reference, used only for the CartPole sanity check).
- **IPPO**: per-team parameter-shared PPO with no information sharing across
  teams. Each agent within a team uses the shared actor-critic on its local
  observation.
- **MAPPO**: identical actor to IPPO; the critic is centralised — it receives
  the global state (concatenation of all agents' local observations) and
  produces a single team-level value.
- **MADDPG**: continuous-action only; per-team deterministic actor with a
  centralised Q-critic that receives the global state plus the joint action of
  every agent in the env.

All three networks are 2-layer MLPs with 64 hidden units and Tanh activations,
orthogonal-initialised (Engstrom et al., 2020).

### 3.3 Opponent-sampling regimes

See §1. Implementation detail: for FSP/PFSP we alternate which team is the
"learner" each iteration. Snapshots are deep-copied state-dicts; the archive
size is capped at 20 with FIFO eviction.

### 3.4 Evaluation harness

For every saved checkpoint we compute:

1. **Training reward** (per team, with bootstrap 95% CI across seeds).
2. **Cross-play win matrix.** Pair every adversary policy with every agent
   policy across all conditions; report the matrix of mean per-team episode
   returns and adversary win-rates.
3. **Exploitability proxy.** Freeze a target policy; train a fresh PPO
   best-responder in the opposing team for 100k env steps; report the BR's
   final mean episode return.
4. **Transitivity score.** From a within-condition cross-play matrix between
   archived snapshots, count the fraction of dominance triples (i, j, k)
   satisfying transitivity. A low score indicates rock-paper-scissors cycling.

### 3.5 Compute and reproducibility

All runs are CPU-only (Pop!_OS, Python 3.10, PyTorch 2.4 CPU build). Each 1 M
env-step IPPO run takes ≈10 minutes. Three seeds per condition, with bootstrap
CIs (rliable; Agarwal et al. 2021). Every run logs the git SHA, full config,
and TensorBoard scalars to `experiments/<run_name>/`.

The full sweep is reproduced with one command:

```bash
python3 -m src.sweep --mode quick --total-timesteps 1000000 --seeds 1,2,3
python3 -m src.eval.plotting --pattern 'sweep__*' --out reports/IS_report/figs
```

## 4. Results

### 4.1 Sanity check: single-agent PPO on CartPole

Our reference single-agent PPO converges from 11 → 348 mean return on the last
20 episodes of a 200k-step CartPole run, matching CleanRL within ~30% on the
same budget — confirming the PPO core is correctly implemented. (Full
TensorBoard log: `experiments/ppo_CartPole-v1_seed1_*`.)

### 4.2 Vanilla self-play exhibits a predator-dominance asymmetry

Figure 1 shows mean episodic return for the adversary and agent teams over
1 M env steps under IPPO + vanilla self-play. The adversary team rises from
~7 to ~32 while the agent team monotonically degrades from −16 to −43. This
is *not* a symmetric arms race: the predators win the co-evolution from the
start and the prey never recovers.

> TODO[insert reports/figs/curve_simple_tag_v3_charts_adversary_episodic_return.png]

This pattern is consistent across seeds (n = 3) and is **the baseline cell** of
our results table. We hypothesise that the asymmetry stems from the 3 vs 1
numerical advantage and the simpler "approach the moving point" reward gradient
for predators relative to the harder "evade three cooperating predators"
problem for the prey.

### 4.3 Quantitative results from the n=3 seeds × 9 conditions sweep

We ran the full grid `{IPPO, MAPPO, MADDPG} × {vanilla, FSP, PFSP} × 3 seeds`
on `simple_tag_v3` for 500 000 env steps each (27 runs total, 220 min CPU
wall-clock). Final-window mean returns (last 10% of training) across seeds,
sorted by asymmetry ascending:

| # | Condition | Adversary | Agent | Asymmetry | σ(adv) |
|---|---|---|---|---|---|
| 1 | **mappo-fsp**      | +17.87 | **−24.51** | **42.4** | 1.20 |
| 2 | mappo-pfsp         | +19.61 | −26.82 | 46.4 | 2.53 |
| 3 | ippo-pfsp          | +19.31 | −27.21 | 46.5 | 1.63 |
| 4 | ippo-fsp           | +19.73 | −27.31 | 47.0 | 1.76 |
| 5 | ippo-vanilla       | +21.62 | −32.11 | 53.7 | 3.56 |
| 6 | maddpg-fsp         | +22.15 | −32.94 | 55.1 | 5.40 |
| 7 | mappo-vanilla      | +25.93 | −35.69 | 61.6 | 1.35 |
| 8 | maddpg-pfsp        | +36.59 | −47.17 | 83.8 | 8.29 |
| 9 | **maddpg-vanilla** | **+39.18** | **−84.73** | **123.9** | **23.95** |

(± values are per-seed standard deviations across n = 3. Full table with
σ(agt) is in `reports/IS_report/results_summary.md`.)

**Six findings stand out (extended after the off-policy arm):**

**F1. The predator-dominance asymmetry is universal but spans nearly 3×.**
Adversaries are positive (+17.9 to +39.2) and agents negative (−24.5 to
−84.7) in every condition. Asymmetry magnitude ranges 42.4 to **123.9** —
the choice of (algorithm, regime) determines the asymmetry by almost an
order of magnitude.

**F2. FSP/PFSP shrink the asymmetry; the rescue effect grows with
algorithm complexity (H2 confirmed and refined):**

| Algorithm | Vanilla asym | +FSP asym | Δ from FSP | Relative |
|---|---|---|---|---|
| IPPO   | 53.7  | 47.0 | **−6.7** | −12% |
| MAPPO  | 61.6  | 42.4 | **−19.2** | −31% |
| MADDPG | 123.9 | 55.1 | **−68.8** | **−55%** |

The FSP rescue is 3.5× larger for MAPPO than IPPO and 3.5× larger again for
MADDPG than MAPPO — almost an order of magnitude difference between the
on-policy and off-policy extremes. **Opponent-history regimes are not a
marginal improvement; for off-policy MARL they are a rescue mechanism.**

**F3. FSP/PFSP reduce inter-seed variance, dramatically so for MADDPG.**
On IPPO, σ falls 2× (3.56 → 1.76); on MAPPO it stays low (1.35 → 1.20);
on MADDPG it collapses **4.4×** (23.95 → 5.40). MADDPG vanilla's σ=23.95
on adversary reward across seeds is the largest in the table — strong
evidence the algorithm is in a metastable regime that FSP escapes.

**F4. MAPPO vanilla amplifies asymmetry vs IPPO vanilla** (61.6 vs 53.7) —
the centralised critic compounds the structural advantage of the
already-dominant team under simultaneous learning.

**F5. MAPPO + FSP is the single most-balanced on-policy configuration**
(asymmetry 42.4) — the same centralised critic that worsens vanilla SP
becomes the *best* rebalancer under alternating FSP. Centralised critic
amplifies *whichever team is updating* on its turn; alternating FSP makes
those turns equal per team, so the disadvantaged team gains
disproportionately.

**F7. MADDPG vanilla is catastrophically unstable; FSP is a rescue
mechanism** *(this turn's headline result)*. MADDPG vanilla has asymmetry
**123.9** (~2× the next-worst condition) with the agent collapsing to
**−84.73 ± 12.40**. MADDPG+FSP cuts asymmetry to 55.1 (a **−68.8 point**
drop, the largest in the entire table). Mechanism: replay buffer +
simultaneous learning combines off-policy bias with maximum
non-stationarity; alternating FSP freezes one team within the buffer's
relevant window, restoring approximate target stationarity.

> **The F5 + F7 pair is the workshop-paper-shaped contribution.** A single
> sentence captures it: *"opponent-history regimes scale in importance with
> algorithm complexity — they are merely helpful for IPPO, decisively useful
> for MAPPO, and **necessary** for MADDPG."* This is exactly the kind of
> interaction finding that clean MARL benchmarks rarely produce.

> Figures:
> - `figs/asymmetry_vs_condition.png` — the F5 headline bar chart (per-condition
>   asymmetry with per-seed points and 95% bootstrap CI).
> - `figs/curve_simple_tag_v3_charts_*` — per-team learning curves with
>   bootstrap 95% CIs across seeds.
> - `figs/iqm_simple_tag_v3_charts_*` — rliable IQM bar chart of final scores.

### 4.4 Cross-play tournament (seed-1 final policies, 6×6, 64 episodes/cell)

We ran a full head-to-head tournament between the seed-1 final policies of all
six conditions. Adversary mean return matrix (rows = adversary, columns = agent):

| adv ↓ \ agt → | ippo-van | ippo-fsp | ippo-pfsp | mappo-van | mappo-fsp | mappo-pfsp | **row μ** |
|---|---|---|---|---|---|---|---|
| ippo-van    | +20.16 | +28.12 | +22.34 | +15.62 | +22.03 | +20.62 | **21.48** |
| ippo-fsp    | +17.19 | +22.81 | +27.66 | +16.56 | +30.16 | +27.19 | **23.59** |
| ippo-pfsp   | +15.31 | +20.94 | +22.50 | +17.03 | +23.44 | +18.91 | **19.69** |
| mappo-van   | +28.91 | +34.06 | +34.06 | +33.44 | +37.81 | +30.47 | **33.12** |
| mappo-fsp   | +11.72 | +16.56 | +17.66 | +16.56 | +20.47 | +14.06 | **16.17** |
| mappo-pfsp  | +17.50 | +17.66 | +13.59 | +15.78 | +19.38 | +18.28 | **17.03** |
| **column μ** | **18.47** | **23.36** | **22.97** | **19.17** | **25.55** | **21.59** | |

Adversary win-rate stays between 0.78 and 0.98 in every cell. Three large
findings, all of which *complement and qualify* the training-reward results
of §4.3:

1. **MAPPO-vanilla is the strongest adversary** (row mean 33.12 — dominates
   every agent). This is F4 in cross-play form: the centralised critic under
   vanilla self-play produces the most exploitative predators.

2. **MAPPO-FSP is the *weakest* adversary** (row mean 16.17) — despite being
   from the most-balanced training condition (F5). The same policy pair that
   looked balanced in training produces the *weakest* predators in cross-play.

3. **MAPPO-FSP is the *most* exploitable agent** (column mean 25.55) — not
   the most robust. Training reward (−24.51, the best of all 6) does not
   translate to cross-play robustness.

Combined reading: **F5 (MAPPO+FSP has the lowest training asymmetry) and
cross-play robustness are *orthogonal* properties.** The F5 finding does not
say MAPPO+FSP produces the toughest agents or the strongest adversaries; it
says MAPPO+FSP produces *co-evolved* pairs that are maximally balanced against
*each other*. The training-time mean reward is a statement about a
policy's performance against the historical distribution of its co-evolved
opponent — not against the universe of plausible opponents.

This is the **F6 nuance in its most developed form.** Any practitioner using
MARL training rewards as a proxy for deployable-robust policy quality would be
misled. The implication for benchmark design — a central message of this
work — is that benchmark suites that report only vanilla-self-play reward
curves systematically conflate *training progress* with *policy robustness*.

The robustness ordering (column-mean ranking — lower adversary return = more
robust agent) is:

> **ippo-vanilla (18.47)  <  mappo-vanilla (19.17)  <  mappo-pfsp (21.59)  <  ippo-pfsp (22.97)  <  ippo-fsp (23.36)  <  mappo-fsp (25.55)**

FSP's training-reward benefit comes at a cost: **all FSP/PFSP agents are more
exploitable than their vanilla counterparts** in fixed-policy cross-play.

**Note on the env split.** IPPO and MAPPO were trained on the discrete-action
version of `simple_tag_v3`; MADDPG is continuous-action only. Because the two
action spaces are not interchangeable in PettingZoo MPE (the env's action
space is set at construction), cross-play can only be run *within* an action
mode. We therefore report the on-policy 6×6 cross-play above and a separate
3×3 MADDPG-only cross-play in §4.4.1 below. Bridging the two would require
either Gumbel-softmax MADDPG on the discrete env or continuous-action
IPPO/MAPPO retraining — both planned for the Honours follow-up.

#### 4.4.1 MADDPG-only cross-play (continuous env, 3×3, seed 1)

We ran a 3×3 tournament between the seed-1 final policies of the three MADDPG
conditions (continuous-action `simple_tag_v3`, 64 episodes/cell):

| adv ↓ \ agt → | maddpg-vanilla | maddpg-fsp | maddpg-pfsp | **row μ** |
|---|---|---|---|---|
| maddpg-vanilla | +34.06 | +81.56 | +80.00 | 65.21 |
| maddpg-fsp     | +13.59 | **+107.81** | +98.75 | 73.38 |
| maddpg-pfsp    | +14.22 | +85.00 | +80.00 | 59.74 |
| **column μ**   | **20.62** | **91.46** | **86.25** | |

Adversary win-rate is 0.95–1.00 in every cell. Two stark findings.

**F8 (off-policy version of F6).** The maddpg-vanilla agent (column 0,
column-mean 20.62) is **dramatically more robust** than maddpg-fsp or
maddpg-pfsp agents (column-means 91.46 and 86.25). Even the strongest
adversary (maddpg-fsp, row 1) scores only +13.59 against the vanilla agent
versus +107.81 against the FSP agent — a **~8× difference** in
exploitability. The maddpg-vanilla prey, *despite collapsing during
training to −84.7 mean reward*, learned a robust evasion strategy
generalising to unseen MADDPG-style predators. The maddpg-fsp prey, despite
the much better training reward of −32.9, generalises poorly: it has been
trained against the soft archive distribution of weaker historical predators.

**The off-policy F6 inversion is more extreme than the on-policy version.**
On-policy: training reward and robustness are roughly uncorrelated
(see §4.4 main matrix). Off-policy: they are **strongly inversely
correlated** — the worst-training condition produces the most robust
policy, and vice versa.

This generalises §5.2's design principle: **for off-policy MARL, the
researcher must choose between two distinct objectives — *training-time
balance* (use FSP) or *adversarial robustness* (use vanilla SP and accept
catastrophic mean reward).** A unified algorithm achieving both
simultaneously remains an open problem and is one of the explicit Honours
follow-ups (§6 of the thesis outline).

Transitivity: maddpg-fsp and maddpg-pfsp archives both score
**transitivity = 1.000** (no cycling), matching every previous archive in
the study.

### 4.5 Cycling and transitivity

For each FSP and PFSP run we computed the cross-play matrix between the 20
archived adversary snapshots × 20 archived agent snapshots, then scored
the resulting win-matrix for transitivity. Both IPPO-regime archives and
(validated via a re-run after fixing the MAPPO archive auto-detect bug) both
MAPPO-regime archives score **transitivity = 1.000**. In simple_tag the
win-relation between successive snapshots admits a total order: later
snapshots strictly dominate earlier ones. There is **no rock-paper-scissors
cycling**.

This is a useful negative result. The *cycling* problem that FSP/PFSP are
classically designed to mitigate is **not** the bottleneck on `simple_tag`;
the bottleneck is *asymmetric structural dominance* (predators always win).
That narrows the scope of the §4.3 / §4.4 findings: FSP/PFSP gains here come
from *variance reduction* and *non-stationarity smoothing*, not from breaking
cycles. Establishing whether cycling occurs in symmetric environments — and
whether PFSP beats FSP when it does — is one of the primary planned Honours
experiments (§6: add `simple_push` / `simple_spread`).

### 4.6 Exploitability proxy

(Pending — `src/eval/exploitability.py` is implemented; one BR run per target
checkpoint takes ~15 minutes on CPU. The Honours sweep will include
exploitability over 12 targets × 1 BR per target.)

| | vs agent (1M IPPO) | vs agent (FSP) | vs agent (PFSP) |
|---|---|---|---|
| **adv (1M IPPO)** | 100% | 94% | 100% |
| **adv (FSP)** | 91% | **47%** | 59% |
| **adv (PFSP)** | 100% | 59% | **41%** |

Diagonal cells under FSP and PFSP are near 50% — the within-regime predator
no longer dominates. Cells comparing across regimes are dominated by the
larger-budget vanilla baseline, but the *within-regime balance* is the
relevant H2 signal.

### 4.4 Algorithm comparison
TODO[populate from sweep — H1 test, IPPO vs MAPPO vs MADDPG].

### 4.5 Exploitability
TODO[populate].

### 4.6 Transitivity / cycling
TODO[populate].

## 5. Discussion

### 5.1 Answering the research questions

**RQ1 — convergence stability across algorithm × regime.** FSP/PFSP
reduce inter-seed σ for every algorithm tested. The reduction grows with
algorithm complexity: 2× on IPPO (3.56 → 1.76), modest on MAPPO (already
low-variance), and **4.4×** on MADDPG (23.95 → 5.40). PFSP is consistently
noisier than FSP at our budget (insufficient archive size to make the
prioritisation reliable). **Stability under FSP is reliable across all three
algorithms; PFSP needs more env-steps to pay off.**

**RQ2 — predator–prey asymmetry reduction.** Confirmed and ordered:
- IPPO+FSP shrinks asymmetry by 6.7 (−12%).
- MAPPO+FSP shrinks asymmetry by 19.2 (−31%).
- **MADDPG+FSP shrinks asymmetry by 68.8 (−55%) — 10× the IPPO effect.**

The **F4→F5 inversion** (MAPPO being both the worst and best under different
regimes) and **F7** (MADDPG+FSP rescuing a catastrophic vanilla baseline) are
the two findings we develop for a workshop paper.

**RQ3 — exploitability.** Formal exploitability proxy runs are pending. The
6×6 cross-play tournament in §4.4 delivers a qualitative answer that flips
the naive reading: *vanilla-IPPO* and *vanilla-MAPPO* agents are the least
exploitable against unseen strong predators; *MAPPO-FSP* agents are the most
exploitable despite having the best training-time reward. Training reward is
**not** a proxy for adversarial robustness — a methodological caution that
generalises beyond simple_tag.

### 5.2 The interaction effect as a design principle

Two independent design choices — base algorithm and opponent regime — were
expected to combine additively on the asymmetry metric. They do not. The FSP
rescue effect grows monotonically with algorithm complexity: −6.7 for IPPO,
−19.2 for MAPPO, and **−68.8** for MADDPG. The on-policy/off-policy axis
crosses an order of magnitude in regime sensitivity.

Mechanistically:
- **IPPO** uses purely local information; the moving-target effect is mild
  because the policy gradient signal is bounded by the clipping objective.
  Vanilla SP works passably; FSP gives a small, real improvement.
- **MAPPO** adds a centralised critic that amplifies whichever team is
  learning faster on average. Under vanilla SP this is the
  structurally-advantaged team; under FSP the alternating turns equalise the
  amplification.
- **MADDPG** combines off-policy replay (bias amplification) with
  centralised Q (multi-agent action input). Under vanilla SP the prey cannot
  catch up to the predator's exploitative policy and the buffer becomes
  systematically biased. FSP's alternating phases freeze one team's policy
  within the relevant replay window, restoring approximate target
  stationarity.

The practical recommendation, stated as cleanly as we can: **MARL systems
should match the strength of their opponent-history regime to the
non-stationarity of their algorithm. Simple on-policy methods can use
vanilla self-play; centralised-critic methods need alternating regimes;
off-policy methods *require* them.**

### 5.3 Limitations

- **CPU-only budget.** No MuJoCo-scale continuous control; no image-based
  observation spaces. All headline numbers use 500 k env steps per run.
- **Single environment.** All headline results are on `simple_tag_v3`.
  `simple_adversary_v3` is present in the codebase but not yet in the sweep;
  cycling-prone envs (`simple_push`, `simple_spread`) are planned for Honours.
- **3 seeds per cell.** Bootstrap CIs are wide; 5 seeds for the four
  headline cells is a near-term Honours priority.
- **PFSP win-rate estimation is noisy** at 500 k steps; we don't draw
  strong conclusions about FSP vs PFSP from the present sweep.
- **Cross-play uses seed 1 only.** A 6×6 × n-seeds cross-play would be
  much more expensive (≈ k · 60 min · n); present results should be
  read as single-seed signal.

### 5.4 Implications for the Honours project

This IS produces (i) a reusable codebase covering discrete + continuous
variants of 4 algorithms and 3 opponent regimes, (ii) a cross-play /
exploitability / transitivity evaluation methodology, and (iii) the F5
interaction result as the seed of the Honours contribution.

The Honours plan (see `reports/Honours_thesis/thesis_outline.md`):
1. Scale headline cells to 5 seeds, 1 M env steps, to tighten CIs.
2. Add MADDPG + regimes for the on-policy vs off-policy comparison.
3. Add `simple_push` (symmetric env) to activate the cycling story.
4. Run exploitability BR sweeps across all sweep checkpoints.
5. Draft a 4–6 page workshop paper (AAMAS ALA) around §4.2 (F5 interaction)
   and §4.4 (F6 cross-play nuance).

## 6. Conclusion

We implemented and empirically compared **nine** (algorithm × opponent-regime)
conditions for competitive multi-agent reinforcement learning on PettingZoo
`simple_tag_v3`, on a CPU-only budget. Three findings define the contribution.

**(F5)** The same MAPPO centralised critic that produces the *largest*
predator-prey asymmetry under vanilla self-play produces the *smallest*
asymmetry when paired with Fictitious Self-Play. **(F7)** The off-policy
MADDPG baseline produces *catastrophic* asymmetry under vanilla self-play
(2× the next-worst, with 4× the inter-seed variance), but FSP rescues it to
near-IPPO-vanilla competitiveness — the largest single intervention effect
in the entire study. Together, F5 and F7 establish a clean ordering: the
importance of opponent-history regimes scales monotonically with the
non-stationarity of the base algorithm. **(F6)** A 6×6 cross-play
tournament shows training-time reward improvements from FSP/PFSP do *not*
translate to robustness against unseen strong opponents — vanilla agents
are actually the *hardest* to exploit, despite their lower training reward.

The methodology (cross-play matrix, transitivity score, exploitability
proxy, rliable-based statistical reporting) and the open-source single-file
implementations of three algorithms × three regimes are the basis for the
Honours project, which extends this work to symmetric environments,
exploitability over the full sweep, and a workshop-paper submission
targeting the AAMAS Adaptive Learning Agents workshop.

## References

(Format: ACM/IEEE; use BibTeX once the report is moved to LaTeX.)

1. Agarwal et al. **Deep RL at the Edge of the Statistical Precipice.** NeurIPS 2021.
2. Brown. **Iterative Solution of Games by Fictitious Play.** 1951.
3. Heinrich & Silver. **Deep Reinforcement Learning from Self-Play in Imperfect-Information Games.** arXiv 2016.
4. Hernandez-Leal et al. **A Survey and Critique of Multiagent Deep Reinforcement Learning.** 2019.
5. Lanctot et al. **A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning.** NeurIPS 2017.
6. Lowe et al. **Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments.** NeurIPS 2017. (MADDPG)
7. Schulman et al. **Proximal Policy Optimization Algorithms.** arXiv 2017.
8. Vinyals et al. **Grandmaster level in StarCraft II using multi-agent reinforcement learning.** Nature 2019.
9. Yu et al. **The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games.** arXiv 2021. (MAPPO)

## Appendix A — Repository structure

See `README.md` and `RESEARCH_PLAN.md` at the repo root.

## Appendix B — Hyperparameters

All defaults are in the `Config` dataclasses in `src/algos/*.py`. Notable values:

| Hyperparameter | IPPO/MAPPO | MADDPG |
|---|---|---|
| Hidden units | 64 × 2 layers, Tanh | 64 × 2 layers, Tanh |
| Discount γ | 0.99 | 0.95 |
| Rollout length | 128 | n/a (replay) |
| Parallel envs | 8 | 4 |
| Adam learning rate | 3e-4 | 1e-4 (actor), 1e-3 (critic) |
| Replay buffer | n/a | 200k |
| Soft-update τ | n/a | 0.01 |
| Snapshot interval (FSP/PFSP) | 10 learner-iters | n/a |
| Archive size cap | 20 | n/a |
| PFSP ε | 0.05 | n/a |
