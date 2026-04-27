"""Smoke test for MADDPG regime — just verify import + factory work, and that
a tiny training run completes without crash."""
from __future__ import annotations

from src.algos.maddpg_regime import MADDPGRegimeConfig, train_maddpg_regime


def test_maddpg_regime_config_defaults():
    cfg = MADDPGRegimeConfig()
    assert cfg.regime == "vanilla"
    assert cfg.alternating_interval_env_steps >= 1_000
    assert cfg.snapshot_interval_phases >= 1
    assert cfg.archive_size >= 1


def test_maddpg_regime_fsp_tiny_run(tmp_path):
    cfg = MADDPGRegimeConfig(
        total_timesteps=5_000,
        num_envs=2,
        buffer_size=5_000,
        batch_size=32,
        learning_starts=1_000,
        train_freq=64,
        gradient_steps=1,
        alternating_interval_env_steps=1_000,
        snapshot_interval_phases=2,
        archive_size=3,
        regime="fsp",
        log_interval_env_steps=10_000,
        run_name="test_tmp",
        log_dir=str(tmp_path),
    )
    run_dir = train_maddpg_regime(cfg)
    assert run_dir.exists()
    assert (run_dir / "policy_adversary.pt").exists()
    assert (run_dir / "archive_adversary.pt").exists()
