# Co-Evolutionary RL under Non-Stationarity

Independent Study + Honours project, IIIT Semester 6 (2026).
Research plan: [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v

# Phase 0: single-agent PPO on CartPole (CPU, ~2 min; reaches ~350+ return)
python3 -m src.train --algo ppo --env CartPole-v1 --total-timesteps 200000

# Phase 1: IPPO self-play on PettingZoo simple_tag_v3 (CPU, ~20 min)
python3 -m src.train --algo ippo --env simple_tag_v3 --total-timesteps 1000000

# View results
tensorboard --logdir experiments/
```

## Layout

```
src/
  envs/        PettingZoo wrappers + reward shaping
  algos/       Single-file algorithm implementations (CleanRL style)
  regimes/     Opponent-sampling regimes (self-play, FSP, PFSP, PSRO-lite)
  eval/        Cross-play matrix, exploitability, cycling metrics
  train.py     Entry point
configs/       YAML configs per env / algo / regime / experiment
experiments/   Run outputs (git-ignored)
reports/       IS report + Honours thesis + paper draft
tests/         pytest
```

## Sweep + plots

```bash
# 18-run honours sweep: IPPO+MAPPO × {vanilla, FSP, PFSP} × 3 seeds, ~170 min CPU at 500k steps
python3 -m src.sweep --mode honours --total-timesteps 500000 --seeds 1,2,3

# 9-run MADDPG arm (off-policy regime contrast for H1), ~100 min CPU
python3 -m src.sweep --mode maddpg --total-timesteps 500000 --seeds 1,2,3

# 18-run symmetric-env arm (simple_push, for cycling diagnostics), ~60-90 min CPU
python3 -m src.sweep --mode push --total-timesteps 500000 --seeds 1,2,3

# full 27-run main grid = honours + maddpg in one command
python3 -m src.sweep --mode honours_all --total-timesteps 500000 --seeds 1,2,3

# print a sorted asymmetry table from any sweep pattern
python3 -m src.eval.summarize_sweep --pattern 'sweep__*'                # all
python3 -m src.eval.summarize_sweep --pattern 'sweep__*simple_push*'    # one env

# exploitability proxy: train fresh BR vs each target policy
python3 -m src.eval.run_exploitability \
    --runs experiments/sweep__ippo_vanilla_simple_tag_v3_seed1 \
           experiments/sweep__ippo_fsp_simple_tag_v3_seed1 \
    --target-team adversary --br-steps 100000 \
    --out experiments/_exploitability_adv.csv

# learning curves + rliable IQM bar charts + F5 headline figure
python3 -m src.eval.plotting --pattern 'sweep__*' --out reports/IS_report/figs
python3 -m src.eval.plot_asymmetry

# 6x6 cross-play tournament
python3 -m src.eval.run_cross_play \
    --env simple_tag_v3 --episodes 64 --use-archive \
    --runs experiments/sweep__ippo_vanilla_simple_tag_v3_seed1 \
           experiments/sweep__ippo_fsp_simple_tag_v3_seed1 \
           experiments/sweep__ippo_pfsp_simple_tag_v3_seed1 \
           experiments/sweep__mappo_vanilla_simple_tag_v3_seed1 \
           experiments/sweep__mappo_fsp_simple_tag_v3_seed1 \
           experiments/sweep__mappo_pfsp_simple_tag_v3_seed1 \
    | tee experiments/_crossplay6_seed1.log
python3 -m src.eval.plot_crossplay --log experiments/_crossplay6_seed1.log --out-dir reports/IS_report/figs
```

## Status

- [x] Phase 0: repo scaffold + single-agent PPO smoke (CartPole 11 → 348 return)
- [x] Phase 1a: IPPO discrete + verified 1M-step convergence on `simple_tag_v3`
- [x] Phase 1b: MAPPO (centralised critic), continuous variants of IPPO/MAPPO, MADDPG
- [x] Phase 2: opponent regimes (vanilla / FSP / PFSP), cross-play matrix, exploitability proxy, transitivity score
- [x] Phase 3: honours sweep — 18 runs (IPPO × MAPPO) × (vanilla × FSP × PFSP) × 3 seeds
- [x] Phase 4a: IS report at [reports/IS_report/IS_report.md](reports/IS_report/IS_report.md)
- [x] Phase 4b: Honours thesis outline at [reports/Honours_thesis/thesis_outline.md](reports/Honours_thesis/thesis_outline.md)
- [x] Phase 5a: MADDPG + regime support ([src/algos/maddpg_regime.py](src/algos/maddpg_regime.py)) with `--mode maddpg` sweep
- [x] Phase 5b: 27-run honours_all sweep done; F7 (MADDPG vanilla collapse + FSP rescue) and F8 (off-policy training≠robustness inversion) confirmed
- [x] Phase 5c: workshop paper draft at [reports/paper_draft/paper.tex](reports/paper_draft/paper.tex) (8 pages, compiles)
- [ ] Phase 6: exploitability sweep, symmetric env (simple_push), 5-seed scale-up, TD3/SAC stretch

### Headline empirical finding (F5)

**MAPPO + FSP is the single most-balanced configuration of 6 tested.**
- MAPPO + vanilla self-play: asymmetry 61.6 (worst)
- MAPPO + FSP: asymmetry 42.4 (best)

The same centralised critic that makes MAPPO the *worst* choice under vanilla
self-play makes it the *best* choice under alternating FSP — a strong
algorithm × regime *interaction* effect. See
[reports/IS_report/results_summary.md](reports/IS_report/results_summary.md)
and [reports/IS_report/figs/asymmetry_vs_condition.png](reports/IS_report/figs/asymmetry_vs_condition.png).
