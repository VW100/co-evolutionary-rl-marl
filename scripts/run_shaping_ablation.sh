#!/bin/bash
# Reward-shaping ablation: IPPO × {vanilla, fsp} × shaping_alpha={0.1} × 3 seeds.
# The unshaped (alpha=0) runs already exist in the honours sweep.
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate
TS=500000
LOG=experiments
ALPHA=0.1
for seed in 1 2 3; do
  for regime in vanilla fsp; do
    name="shape__ippo_${regime}_a${ALPHA}_simple_tag_v3_seed${seed}"
    out="${LOG}/${name}"
    if [ -e "${out}/policy_agent.pt" ]; then
      echo "SKIP ${name}"
      continue
    fi
    echo ">>> ${name}"
    python3 -m src.train --algo ippo --env simple_tag_v3 --regime "${regime}" \
      --total-timesteps ${TS} --seed ${seed} --shaping-alpha ${ALPHA} \
      --run-name "${name}" --log-dir "${LOG}" \
      > "${LOG}/${name}.log" 2>&1
    echo "    done"
  done
done
echo "=== shaping ablation done ==="
