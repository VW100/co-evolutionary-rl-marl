# Honours Thesis — Outline

## Title (working)

**Opponent-History Regimes Scale With Algorithm Complexity:
An Empirical Interaction Effect in Competitive Multi-Agent RL**

*Alt: "Why Off-Policy MARL Cannot Use Vanilla Self-Play"*

## Abstract (draft)

The choice of base algorithm and the choice of opponent-sampling regime are
typically studied in isolation in multi-agent reinforcement learning (MARL).
We show empirically on PettingZoo `simple_tag` that their **interaction** is
large, monotonically scales with algorithm complexity, and is qualitatively
counter-intuitive. Across nine conditions (3 algorithms × 3 regimes × 3
seeds, 27 runs), Fictitious Self-Play (FSP) reduces the predator–prey
asymmetry by **6.7 points for IPPO, 19.2 for MAPPO, and 68.8 for MADDPG** —
an order-of-magnitude variation along the on-policy/off-policy axis. The
same MAPPO centralised critic that produces the *largest* asymmetry under
vanilla self-play (61.6) produces the *smallest* asymmetry (42.4) under
FSP. The off-policy MADDPG baseline collapses under vanilla self-play
(asymmetry 123.9, σ=23.95 across seeds) and is rescued by FSP to
near-IPPO-vanilla competitiveness (asymmetry 55.1, σ=5.40) — a 4.4× variance
reduction. A head-to-head cross-play tournament additionally shows that
training-time reward improvements from FSP do *not* translate to robustness
against unseen strong opponents. We argue these results imply
**opponent-history regimes are not optional for non-trivial MARL
methods** and propose a clean design principle: match regime complexity to
algorithm non-stationarity.

## 1. Introduction (2–3 pages)

1.1 Motivation. Single-agent RL vs MARL; the moving-target problem.
1.2 Two orthogonal design axes: base algorithm and opponent regime.
1.3 The question this thesis answers: **Do they interact?**
1.4 Contributions.
  - C1. Empirical identification of the MAPPO×FSP interaction (F5).
  - C2. Cross-play methodology that distinguishes training-mean gains from
        exploitability gains (F6).
  - C3. Open-source, single-file, CPU-friendly implementation of six
        (algo × regime) conditions on PettingZoo MPE.

## 2. Background (4–5 pages)

2.1 Markov games and the non-stationarity problem.
2.2 Policy gradient methods. PPO.
2.3 CTDE (centralised training, decentralised execution). MAPPO.
2.4 Off-policy actor-critic. MADDPG.
2.5 Opponent regimes: vanilla self-play, Fictitious Play, PFSP (AlphaStar),
    PSRO (Lanctot et al.).
2.6 Evaluation: training reward; cross-play win matrices; exploitability;
    transitivity and cycling.
2.7 Related work survey table.

## 3. Methodology (4 pages)

3.1 Environment. PettingZoo `simple_tag_v3`. Arena, rewards, observation
    and action spaces, max_cycles.
3.2 Algorithms. IPPO (decentralised), MAPPO (CTDE), MADDPG (off-policy).
    Architecture table; hyperparameters table.
3.3 Opponent regimes. Vanilla / FSP / PFSP; alternating-iteration
    implementation; archive + win-rate estimation.
3.4 Evaluation harness. Cross-play matrix, exploitability proxy,
    transitivity score. rliable bootstrap CIs.
3.5 Compute budget and reproducibility. CPU-only; 3 seeds per cell; all
    configs + seeds logged.

## 4. Results

### 4.1 Training curves (existing §4.1–4.3 of IS report, expanded)
Figures: `figs/curve_simple_tag_v3_charts_*`, `figs/iqm_simple_tag_v3_*`,
`figs/asymmetry_vs_condition.png`.

### 4.2 Algorithm × regime interaction across the on-policy/off-policy axis (central contribution)

> **Core result:** the FSP rescue effect grows by ~10× along the
> algorithm-complexity axis: −6.7 for IPPO, −19.2 for MAPPO, **−68.8 for
> MADDPG** (asymmetry reduction in absolute points; relative −12%, −31%,
> **−55%**).

Headline table:

| Algorithm | Vanilla asym | +FSP asym | Δ (FSP − vanilla) | Relative |
|---|---|---|---|---|
| IPPO   | 53.7 | 47.0 | **−6.7** | −12% |
| MAPPO  | 61.6 | 42.4 | **−19.2** | −31% |
| MADDPG | 123.9 | 55.1 | **−68.8** | **−55%** |

Two specific findings within this:
- **F5 (MAPPO+FSP best on-policy):** the same centralised critic that
  *worsens* vanilla self-play (asymmetry 61.6, the worst on-policy cell)
  *best rebalances* under FSP (asymmetry 42.4, the best on-policy cell).
- **F7 (MADDPG+FSP rescues off-policy):** MADDPG vanilla collapses
  catastrophically (asymmetry 123.9, prey −84.7, σ_adv 23.95). FSP brings
  asymmetry to 55.1 with σ_adv 5.40 — a 4.4× variance reduction and 2×
  asymmetry reduction.

Conjectured mechanism (§4.5 discussion): non-stationarity in the policy
gradient (IPPO) is mild because of clipping; in the centralised value
function (MAPPO) it amplifies whichever team is learning fastest, which
under vanilla SP is the structurally-advantaged team; in the off-policy
buffer (MADDPG) it produces a systematic bias toward the predator's
exploitative policy that the prey cannot follow. Alternating FSP fixes
all three problems by making each team's "learning phase" against a
locally-stationary opponent.

Supporting evidence: see `reports/IS_report/figs/asymmetry_vs_condition.png`.

### 4.3 Variance / stability analysis (H1 partial)
FSP/PFSP halve the inter-seed standard deviation (3.5 → 1.5–1.8) for IPPO.
MAPPO is already low-variance at vanilla (σ=0.9) and stays low under FSP
(σ=1.1) but is noisier under PFSP (σ=2.5). Hypothesis: PFSP's win-rate
estimation step is the noise source at this budget.

### 4.4 Cross-play tournament (F6 + F8: training gains ≠ robustness gains)

**On-policy 6×6 (discrete simple_tag).** Adversary win-rate is 0.84–0.98 in
every cell. Robustness ordering (column-mean adv-return, ascending = most
robust): ippo-vanilla < mappo-vanilla < mappo-pfsp < ippo-pfsp < ippo-fsp <
mappo-fsp. Vanilla-IPPO is the *hardest* target; FSP agents are the
*easiest*.

**Off-policy 3×3 (continuous simple_tag).** The pattern is **dramatically
amplified**: maddpg-vanilla agent column-mean = 20.62 vs maddpg-fsp = 91.46
— a ~4.5× gap in exploitability. The maddpg-vanilla prey, *despite a −84.7
training reward*, is harder to exploit than the maddpg-fsp prey at −32.9.
Off-policy training reward and robustness are **strongly inversely
correlated**.

**Synthesis.** The methodological message is the same on- and off-policy:
training reward is not a proxy for adversarial robustness. The off-policy
case is the more striking demonstration: the catastrophically-trained
vanilla agent is the most robust deployable policy.

### 4.5 Cycling and transitivity
Both FSP and PFSP archives on `simple_tag` yield transitivity = 1.0. The
failure mode in this environment is **structural asymmetry**, not
rock-paper-scissors cycling. The cycling-detection methodology is validated
in place; demonstrating cycling requires a symmetric competitive env
(§4.6 → future work).

### 4.6 Exploitability (pending)
Best-response training budget: 100k env steps per target. Hypothesis to
test: exploitability scores rank MAPPO-FSP ≈ MAPPO-vanilla > IPPO-vanilla,
consistent with F6.

## 5. Discussion

5.1 The F5 interaction as a general design principle: centralised training
    is not universally better or worse; it's a *multiplier* whose sign
    depends on the regime.
5.2 Implications for benchmark methodology: MARL benchmarks that report only
    vanilla-self-play reward curves systematically under-rate MAPPO-like
    methods.
5.3 Limitations of the present study.
5.4 Ethical and safety considerations of competitive MARL.

## 6. Future work

6.1 Scale-up: 5 seeds × 1M steps on the headline cells.
6.2 Symmetric env (`simple_push`, `simple_spread`) to activate the cycling story.
6.3 MADDPG × regimes (**implemented** 2026-04-25 in `src/algos/maddpg_regime.py`;
    sweep ready via `python3 -m src.sweep --mode maddpg`): tests H1 on the
    on-policy vs off-policy axis. Expected: the F5 interaction should persist
    or amplify on off-policy because replay buffers magnify the moving-target
    effect under vanilla SP.
6.4 TD3 / SAC variants.
6.5 Population-based training beyond PFSP (PSRO, alpha-rank evaluation).

## 7. Conclusion

## Appendices

A. Full hyperparameter tables.
B. Additional figures (per-algorithm learning curves, cross-play matrices,
   archive-snapshot evolution over training).
C. Code repository URL and reproduction instructions.
D. Compute budget log.

---

## Planned paper extraction

A 4–6 page workshop paper (AAMAS ALA 2026) focusing on F5 (§4.2) + F6 (§4.4),
with §5.1 as the discussion. The thesis is the full version with §2 background,
§4.3 stability analysis, §4.5 cycling, and §4.6 exploitability added.

**Key figure for paper:** `figs/asymmetry_vs_condition.png` + the 6×6
cross-play heatmap (pending).
