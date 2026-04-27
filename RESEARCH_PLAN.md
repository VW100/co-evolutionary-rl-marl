# Master Research Plan
## Co-Evolutionary Reinforcement Learning under Non-Stationarity

**Author:** Vaibhav Wadhwani — IIIT, Semester 6
**Date drafted:** 2026-04-24
**Covers:** Independent Study (IS) + Honours, single shared codebase, single research pipeline

---

## 1. Distilling the two problem statements

The IS asks: *implement co-evolutionary RL systems where agents adapt simultaneously, with reward maximisation and (where appropriate) reward minimisation for opposing agents.* That is the **building** half.

The Honours asks: *deepen theoretical and experimental understanding of RL in interacting, non-stationary environments — analyse stability, convergence, robustness, and learning efficiency of DDPG, TD3, SAC, PPO under co-evolutionary dynamics.* That is the **analysing** half.

So the IS produces the **artefact** (code + baseline results) and the Honours produces the **science** (controlled comparison, formal analysis, write-up). I will not build them as two separate projects — one codebase, two reports.

## 2. The one research question

> **In competitive multi-agent environments, how do the choice of base RL algorithm and the choice of opponent-sampling regime jointly determine convergence stability, exploitability, and policy diversity under co-evolutionary training?**

Stripped down: *which combination of (algorithm × opponent regime) actually escapes the moving-target / cycling problem on a CPU budget?*

This is sharp enough to test, broad enough to span both deliverables, and small enough to fit on a CPU.

### Why this question
- It maps **directly** onto both problem statements (algorithms + co-evolution + non-stationarity + stability/convergence).
- The dominant failure mode of co-evolutionary RL is **policy cycling** — A beats B, B adapts to beat A, A adapts back, and neither improves in absolute strength. This is well-documented and under-measured outside top labs. A clean empirical characterisation across 4 algorithms × 4 regimes is a real contribution at workshop level.
- The metrics (exploitability, win-matrix, transitivity) are well-defined and reproducible.

### Hypotheses (registered before running anything)
1. **H1 (algorithm).** On-policy methods (PPO, MAPPO) with KL/clipping will cycle less than off-policy methods (MADDPG) at equal sample budgets, because off-policy replay amplifies the moving-target effect.
2. **H2 (regime).** Vanilla self-play will produce the most cycling; fictitious self-play (PFSP) will reduce it; PSRO-lite / population-based training will further reduce it but at higher wall-clock cost.
3. **H3 (interaction).** The benefit of better opponent regimes is **larger** for off-policy algorithms — i.e. MADDPG + PFSP closes most of the gap to MAPPO + PFSP, but MADDPG + vanilla self-play does not.

If H3 holds, that's the publishable headline.

## 3. Scope decisions, justified against constraints

| Decision | Choice | Why |
|---|---|---|
| Environment | **PettingZoo MPE** (`simple_tag_v3`, `simple_adversary_v3`, `simple_push_v3`, `simple_spread_v3` for cooperative control) | CPU-fast, low-dim observations, well-documented competitive scenarios, used as benchmark in recent MARL papers |
| Algorithms (primary) | **IPPO, MAPPO, MADDPG** | The canonical on-policy / centralised on-policy / off-policy trio for MARL; all three appear in the Honours brief |
| Algorithms (stretch) | **MATD3, MASAC** | Add only if Phase 2 finishes ahead of schedule. SAC/TD3 in MA setting are CPU-expensive |
| Opponent regimes | **Vanilla self-play, Fictitious Self-Play (FSP), Prioritised FSP, PSRO-lite (population of 4)** | Spans the spectrum from naive to principled; PSRO-lite is the cheap compromise that fits CPU |
| Reward shaping (IS objective) | One controlled experiment: **adaptive curriculum reward** that scales the prey's penalty by predator strength | Touches the IS phrase "reward minimisation for opposing agents" + "adaptive reward functions" |
| Network size | 2-layer MLP, 64 units | CPU-friendly; matches MAPPO paper's MPE configs |
| Seeds | 3 per condition (5 for headline) | Realistic statistical power on CPU; we'll use bootstrap CIs (Agarwal et al. 2021) not just mean ± std |
| Steps per run | 1–2M env steps for MPE | Matches published configs; ~30–60 min/run on CPU |

**What I'm explicitly NOT doing**, and why I'll justify it in the report:
- No MuJoCo (HalfCheetah, Humanoid) — CPU-impractical at the seeds-and-sweeps scale needed for credible analysis. We trade environment richness for statistical rigor.
- No image-based observations.
- No LLM/foundation-model components — out of scope and wasteful here.

## 4. Code architecture

```
hons_is_marl/
├── README.md
├── pyproject.toml                # uv/pip-installable
├── requirements.txt
├── configs/                      # Hydra-style YAML; one config per experiment
│   ├── env/
│   ├── algo/
│   ├── regime/                   # opponent-sampling regimes
│   └── experiment/               # full sweeps
├── src/
│   ├── envs/
│   │   ├── pettingzoo_wrappers.py   # parallel API + RecordEpisodeStats + reward-shaping hooks
│   │   └── reward_shaping.py
│   ├── algos/
│   │   ├── ippo.py               # CleanRL-style single-file
│   │   ├── mappo.py              # centralised critic
│   │   ├── maddpg.py
│   │   └── common/               # buffers, networks, schedules
│   ├── regimes/
│   │   ├── self_play.py
│   │   ├── fsp.py                # fictitious self-play
│   │   ├── pfsp.py               # prioritised
│   │   └── psro_lite.py
│   ├── eval/
│   │   ├── cross_play.py         # win matrix between checkpoints
│   │   ├── exploitability.py     # train a "best-response" agent for K steps, measure gain
│   │   ├── cycling.py            # transitivity / Nash gap proxies
│   │   └── plotting.py           # Agarwal-style IQM, bootstrap CIs
│   └── train.py                  # entry point: python -m src.train experiment=...
├── experiments/                  # output dir (gitignored): logs, checkpoints, plots
├── notebooks/                    # final-figure rendering
├── reports/
│   ├── IS_report/                # mid-semester deliverable
│   └── Honours_thesis/           # end-semester deliverable + paper draft
└── tests/                        # pytest: env wrappers, buffers, sample-efficiency smoke tests
```

The single-file algo style (CleanRL convention) is chosen on purpose: the professor can read one self-contained `ippo.py` and see exactly what the algorithm does. No magic framework calls.

## 5. Metrics — the part most students get wrong

Reward curves alone are misleading in co-evolution (a flat curve can mean either "stuck" or "perfectly balanced"). We measure five quantities:

1. **Self-play training reward** (per agent, per episode). Standard, but reported with bootstrap 95% CIs over seeds, not std-error bars.
2. **Cross-play win matrix.** Take checkpoints {C₀, C₁, …, Cₙ} along training; play each pair head-to-head for E episodes; report the n×n win-rate matrix. Off-diagonal entries reveal cycling.
3. **Exploitability proxy.** Freeze the final policy; train a fresh "best-response" PPO against it for B steps (B = 10% of training budget); report the BR's reward gain. Lower = less exploitable = more robust.
4. **Transitivity score.** From the cross-play matrix, fraction of triples (i, j, k) satisfying win-relation transitivity. Low transitivity = rock-paper-scissors cycling.
5. **Sample efficiency.** Steps to threshold reward (or to threshold cross-play win rate vs. a fixed reference opponent).

For statistical reporting we use the **rliable** library (Agarwal et al., NeurIPS 2021): IQM, performance profiles, probability-of-improvement plots. This is the current standard in honest RL benchmarking and will impress the reviewer/professor.

## 6. Phased timeline (anchored to today, 2026-04-24)

### Phase 0 — Setup (Week 1: Apr 24 – May 1)
- Repo scaffold, env install (`pettingzoo[mpe]`, `torch` cpu, `rliable`, `wandb` or local TB).
- Smoke-test single-agent PPO on `CartPole-v1` matches CleanRL reference within 10%.
- Write the env wrapper + parallel API + episode logger.
- **Deliverable:** working `python -m src.train env=cartpole algo=ppo` producing a TB plot.

### Phase 1 — Single-algorithm self-play baseline (Weeks 2–3: May 2 – May 15)
- IPPO on `simple_tag_v3` with vanilla self-play.
- MAPPO (centralised critic) on the same env.
- MADDPG on the same env.
- Verify each learns *something* (predator catches more often than random) over 1M steps × 3 seeds.
- **Deliverable:** `reports/phase1_baselines.md` with reward curves and a sanity-check cross-play matrix.

### Phase 2 — Opponent regimes + cross-play eval (Weeks 4–5: May 16 – May 29)
- Implement FSP, PFSP, PSRO-lite as pluggable opponent samplers.
- Implement the cross-play / exploitability / transitivity evaluation harness.
- Run small (1 seed) pilots to confirm each regime works.
- **IS deliverable freeze: ~May 29.** IS report covers: implementation of co-evolutionary system (algorithms + regimes), baseline results on `simple_tag`, one reward-shaping ablation. This satisfies the IS rubric (implementation + experimental study).

### Phase 3 — Honours main sweep (Weeks 6–9: May 30 – Jun 26)
- Full 3 algorithms × 4 regimes × 3 seeds × 2 envs (`simple_tag`, `simple_adversary`) = 72 runs.
- Compute exploitability proxy on every final checkpoint.
- Produce all plots via `rliable`.
- **Deliverable:** results dump + first draft of analysis chapter.

### Phase 4 — Analysis, ablations, writeup (Weeks 10–14: Jun 27 – Jul 31)
- One ablation per hypothesis (e.g. PFSP temperature sweep; replay-buffer size sweep for MADDPG).
- Stretch: add MATD3 / MASAC if budget allows.
- Honours thesis chapters: Introduction, Background, Methodology, Experiments, Analysis, Discussion.
- **Honours deliverable freeze: ~Jul 31.** If H3 holds with statistical significance, prepare a 6-page short paper aimed at AAMAS ALA workshop or similar.

### Buffer (Aug)
Polish + paper submission if applicable.

## 7. What "Grade A" looks like for each deliverable

**IS (early June):**
- Working code that the professor can clone, `pip install -e .`, and reproduce a result with one command.
- Report (~12–15 pages) covering: motivation, brief background on co-evolution, implementation details, baseline results on one MPE env across 3 algorithms, one reward-shaping ablation, honest discussion of what worked and what didn't.
- Bonus: a clean per-algorithm self-play training video (matplotlib animation is fine).

**Honours (late July):**
- Thesis (~40–60 pages) with the full 3×4×3×2 sweep, statistically rigorous comparison, the cross-play / exploitability analysis, and a formal discussion linking results back to the non-stationarity literature.
- A defensible answer to the research question: *"Algorithm X under regime Y is the best CPU-budget choice for competitive MPE because …"*.
- Stretch: workshop paper draft (LaTeX + arxiv-ready), even if unsubmitted.

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| MADDPG fails to learn at all (it often does on `simple_tag`) | Reduce to `simple_adversary`; document the failure as a finding (matches recent literature) |
| CPU runs too slow → can't finish sweep | Pre-budget every run; if a single seed > 90 min, drop to 1M steps; use `vec_envs` to parallelise |
| Cycling not visible at our scale | Switch to `simple_push` (more strategic interaction); already in the back-pocket |
| Statistical power insufficient with 3 seeds | Use bootstrap CIs and IQM (rliable); honestly report uncertainty rather than overclaim |
| Scope creep (SAC/TD3/MATD3 temptations) | Hard rule: only after the 3×4×3×2 main sweep is in the can |

## 9. Reading list — minimum needed, prioritised

Read in this order; each line gives the reason. Don't read everything in the ChatGPT export — most of it is canon you already know in outline.

1. **Sutton & Barto Ch. 5–6, 13.** TD + policy gradient foundation. Skim if confident.
2. **PPO** (Schulman et al. 2017, arXiv:1707.06347). Workhorse. Read carefully.
3. **MAPPO** (Yu et al. 2021, arXiv:2103.01955). Shows PPO + centralised critic is hard to beat on MARL benchmarks; gives the recipe we'll follow.
4. **MADDPG** (Lowe et al. 2017, arXiv:1706.02275). The off-policy MARL baseline.
5. **Hernandez-Leal et al., "A Survey and Critique of Multiagent Deep Reinforcement Learning"** (2019). The canonical non-stationarity survey.
6. **PSRO** (Lanctot et al. 2017, arXiv:1711.00832). The opponent-regime framework we'll use a stripped-down version of.
7. **AlphaStar league training** (Vinyals et al. 2019, Nature). For the league/PFSP intuition; skim the supplement.
8. **Agarwal et al. "Deep RL at the Edge of the Statistical Precipice"** (NeurIPS 2021). The reason we use IQM + rliable. Critical methodology.
9. **OpenAI Hide-and-Seek** (Baker et al. 2019, arXiv:1909.07528). Inspiration for emergent behaviour from co-evolution.
10. **LOLA** (Foerster et al. 2017, arXiv:1709.04326). Optional — the opponent-shaping idea. Cite, don't necessarily implement.

That's 10 papers + 1 textbook chapter. Anything beyond this should be added only if a specific result demands it.

## 10. Tooling decisions

- **Language/framework:** Python 3.11, PyTorch CPU, PettingZoo + SuperSuit.
- **Experiment tracking:** TensorBoard locally + Weights & Biases free tier (anonymous mode if no account).
- **Code style:** single-file algorithms (CleanRL convention), Hydra for configs, `pytest` for the env wrapper and buffer logic.
- **Reproducibility:** every run logs git SHA + full config + numpy/torch seeds. Random seeds are part of the config, not buried in code.
- **Compute manifest:** every reported number has an associated `wall_clock_seconds` and `env_steps` in the logs.

## 11. The publication path (only if results support it)

Target venues, in order of fit and reachability:
1. **AAMAS Adaptive and Learning Agents (ALA) workshop** — perfect fit, lower bar than main track, deadline historically Feb–Mar.
2. **NeurIPS Cooperative AI workshop** — Sept deadline.
3. **AAAI student abstract track** — 2 pages, easier acceptance, looks great on a CV.

Decision rule: *if H3 (interaction effect) holds with statistical significance on both envs, write the workshop paper; if only H1 or H2 holds, target the AAAI student abstract; if neither, the Honours thesis stands on its own and we don't force a submission.*

---

## What I need from you next

Before I scaffold the repo and start coding, two decisions:

1. **Confirm the research question and hypothesis set above** — or push back and we re-aim. This is the single most important decision; everything else flows from it.
2. **Pick the experiment-tracking tool** — local TensorBoard only (zero setup, zero account), or W&B (better plots, free for academic, needs signup). I'll default to TensorBoard if you have no preference.

Once those are nailed down I'll move to Phase 0 and produce the repo skeleton + a working CartPole PPO smoke test.
