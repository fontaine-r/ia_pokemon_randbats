from pathlib import Path

if __package__:
    from . import train8
else:
    import train8


MODEL_PATH9 = Path(__file__).with_name("trained_agent9.zip")
SNAP_DIR9 = Path(__file__).with_name("snapshots9")
N_PHASES = 10
N_ENVS = 10
TOTAL_TRAINING_STEPS = 1_000_000
STEPS_PER_PHASE = TOTAL_TRAINING_STEPS // N_PHASES


def train_q(
    model_path: str | Path = MODEL_PATH9,
    n_phases: int = N_PHASES,
    steps_per_phase: int = STEPS_PER_PHASE,
    n_envs: int = N_ENVS,
    eval_battles: int = 60,
):
    return train8.train_q(
        model_path=model_path,
        n_phases=n_phases,
        steps_per_phase=steps_per_phase,
        n_envs=n_envs,
        eval_battles=eval_battles,
        snap_dir=SNAP_DIR9,
    )


if __name__ == "__main__":
    train_q()
