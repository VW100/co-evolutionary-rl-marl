# Co-Evolutionary RL in Competitive Multi-Agent Games

[![CI](https://github.com/VW100/co-evolutionary-rl-marl/actions/workflows/ci.yml/badge.svg)](https://github.com/VW100/co-evolutionary-rl-marl/actions/workflows/ci.yml)

When two teams learn at the same time, each one keeps changing the problem the other is trying to solve. A common remedy is to train against a history of past opponents instead of only the latest one. This project tests how much that helps, and whether the answer depends on the learning algorithm.

It does. Training against past opponents helped every algorithm tested, but it helped MADDPG about ten times as much as IPPO.

**Read more:** [paper draft (PDF)](reports/paper_draft/paper.pdf) · [Honours thesis (PDF)](reports/Honours_thesis/Honours_thesis.pdf) · [full results](reports/IS_report/results_summary.md)

## Results

Predators chase prey in PettingZoo's `simple_tag_v3`. The table shows the gap between predator and prey returns at the end of training. **Lower means a more even match.**

<p align="center">
  <img src="reports/asymmetry_summary.png" width="720" alt="Bar chart of the predator-prey gap for IPPO, MAPPO and MADDPG with each opponent regime">
</p>

| Algorithm | Latest opponent only | Past opponents, sampled evenly (FSP) | Past opponents, harder ones more often (PFSP) |
|---|---|---|---|
| IPPO | 53.7 | 47.0 | 46.5 |
| MAPPO | 61.6 | **42.4** | 46.4 |
| MADDPG | 123.9 | 55.1 | 83.8 |

Each cell is the mean of 3 seeds at 500,000 steps: 27 runs, about 220 CPU-minutes in total. MADDPG used continuous actions and the other two used discrete ones.

- **The best algorithm depends on the opponents.** MAPPO was more lopsided than IPPO against the latest opponent only, but the most even of all with FSP.
- **Opponent history steadied MADDPG.** The spread in predator returns across seeds fell from 23.95 to 5.40 with FSP.
- **An even match is not the same as a robust agent.** When MADDPG agents faced opponents from other runs, the FSP-trained prey gave up 91.5 on average against 20.6 for prey trained on the latest opponent only. This test used one seed.

Three seeds is a small sample, so treat these as early results. Runs with five seeds and one million steps are the next step.

## Try it

You need Python 3.11. Everything runs on a CPU.

```bash
git clone https://github.com/VW100/co-evolutionary-rl-marl.git
cd co-evolutionary-rl-marl
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/

# Single-agent check: PPO on CartPole, about 2 minutes
python3 -m src.train --algo ppo --env CartPole-v1 --total-timesteps 200000

# Predators against prey with MAPPO and FSP
python3 -m src.train --algo mappo --regime fsp --env simple_tag_v3 --total-timesteps 500000

tensorboard --logdir experiments/
```

<details>
<summary><b>Reproduce the full study</b></summary>

```bash
# All 27 runs in the table
python3 -m src.sweep --mode honours_all --total-timesteps 500000 --seeds 1,2,3

# Summary table and figures
python3 -m src.eval.summarize_sweep --pattern 'sweep__*'
python3 -m src.eval.plotting --pattern 'sweep__*' --out reports/IS_report/figs
python3 -m src.eval.plot_asymmetry

# Play agents from different runs against each other
python3 -m src.eval.run_cross_play --env simple_tag_v3 --episodes 64 --use-archive \
    --runs experiments/sweep__ippo_vanilla_simple_tag_v3_seed1 \
           experiments/sweep__mappo_fsp_simple_tag_v3_seed1

# Train a fresh opponent to exploit a finished policy
python3 -m src.eval.run_exploitability \
    --runs experiments/sweep__ippo_fsp_simple_tag_v3_seed1 \
    --target-team adversary --br-steps 100000 --out experiments/_exploitability_adv.csv
```

</details>

## Code layout

| Path | Contents |
|---|---|
| `src/algos/` | PPO, IPPO, MAPPO, MADDPG, MATD3 and MASAC, one file each in the style of CleanRL |
| `src/regimes/` | Archive of past opponents and how they are sampled |
| `src/eval/` | Cross-play, exploitability, summary tables and plots |
| `src/envs/` | PettingZoo wrappers and reward shaping |
| `src/sweep.py` | Runs whole experiment grids |
| `reports/` | Thesis, Independent Study report and paper draft |

## Background

Independent Study and Honours project at IIIT Hyderabad (2026), advised by Prof. Harikumar Kandath. Code is under the [MIT License](LICENSE).
