# Repository Guidelines

Guidelines for contributing to the MCM-FDRL reproduction project (multi-agent vehicular task offloading via federated DRL, IEEE TMC 2025).

## Project Status & Source of Truth

- `REPRODUCTION_PLAN.md` is the authoritative spec (targets L1–L3, hyperparameters, phase acceptance criteria).
- `README.md` is the current status report and records deviations and datasets.
- Last verified: 2026-12-20. The environment, single-agent DQN, runtime decision, and FedAvg pipeline are implemented. `python -m pytest` passes 77 tests.
- Phase 0 and Phase 1 are complete. Phase 2's aggregation pipeline exists, but the paper's “federation accelerates convergence” result is **not** reproduced at small scale (M=4–12, 1000 episodes); see the README diagnosis. Phase 3 (six baselines) and Phase 4 (15-scenario matrix) have not started.
- Next: run the experiments in `NEXT_EXPERIMENTS.md` to determine whether the FedAvg negative result is a small-scale / short-training artifact at paper scale. Do not add online/continual RL complexity before that check.
- The observed PyTorch build in this workspace is CPU-only (`torch.cuda.is_available() == False`). Install a CUDA-enabled PyTorch wheel before large training runs on the RTX 4060; keep the CPU build usable for tests.

## Project Structure & Module Organization

```
mcmfdrl/
  env/        # queueing.py (M/M/1, M/M/n, Erlang-C), channel.py, density.py,
              # scenario.py, vec_env.py
  models/     # qnet.py (18→128→128→6 for c=3)
  agents/     # dqn.py (DQN + target network + replay), replay.py
  train/      # local.py (Algorithm 3), federated.py (FedAvg)
  runtime/    # decision.py (Algorithm 4)
  metrics.py
config/default.yaml   # all hyperparameters
scripts/              # sanity_check, demo_greedy, train_small, scale_experiment,
                      # compare_federated, convergence_long, ...
tests/                # unit tests, currently 77 tests
results/              # raw JSON + summary tables
figures/              # generated plots
reports/              # progress notes and presentation material
```

Planned but not yet implemented: `mcmfdrl/baselines/` with a shared `offload(env) -> O` interface for the six baselines. All baselines must share the same `env` and `metrics`, or comparisons are meaningless.

## Build, Test, and Development Commands

- `python -m pip install -r requirements.txt` — install numpy / pyyaml / matplotlib / pytest.
- `python -m pip install torch` — choose a CPU or CUDA wheel from the PyTorch site that matches the machine; do not assume the existing wheel uses the GPU.
- `python -m pytest` — run all unit tests; currently 77 must pass before advancing phases.
- `python -m scripts.sanity_check` — single-task magnitude check.
- `python -m scripts.demo_greedy` — greedy best-response on a 1000 m scenario.
- `python -m scripts.train_small` — micro-scenario training and exhaustive-optimality comparison.
- `python -m scripts.scale_experiment` — existing small-scale experiment (M=4/8/12, 200 episodes).
- `python -m scripts.compare_federated` / `python -m scripts.convergence_long` — existing federation diagnostics.
- `python -m scripts.run_all` / `make all` are **not** implemented yet; avoid documenting or invoking them until Phase 4 exists.

## Coding Style & Naming Conventions

- Python 3.10+, numpy, and PyTorch; pure functions for queueing math, a `VECEnv` class for the environment.
- `snake_case` for modules/functions, `PascalCase` for classes (`VECEnv`, `QNet`).
- Keep all hyperparameters in `config/default.yaml`; do not hardcode them in scripts. Use CLI/config overrides for experiments.
- Prefer vectorized agent forward passes in performance-critical paths. The current code uses per-agent loops in places; optimize only after measuring, and keep the old behavior behind tests.
- Fix random seeds for scenarios, task sizes, exploration, and initialization.
- Do not silently change default algorithm behavior for a diagnostic experiment; add a config flag or a separate script and document the deviation.

## Testing Guidelines

Use pytest; `test_*.py` files live in `tests/`. Required core tests include:

- Erlang-C degenerates to M/M/1 at n=1 (`C = ρ`);
- no numerical overflow as `ρ → 1`;
- moving load from an overloaded to an idle edge decreases T;
- small-scale brute-force optimality check;
- incremental and full response-time recomputation agree.

New code needs tests. Run `python -m pytest` before and after any change. A phase is not complete until all tests pass and the phase acceptance check in `REPRODUCTION_PLAN.md` is met or the deviation is documented.

## Commit & Pull Request Guidelines

Git history exists; use short imperative subjects (e.g. `Add scale/length validation script`), one logical change per commit, and reference the phase when relevant. In the commit/PR description, report tests run, seeds used, device (CPU/CUDA), any dataset substitutions, and deviations such as `response_time_mode` or the episode-terminal choice.

## Agent-Specific Instructions

- Read `README.md`, `REPRODUCTION_PLAN.md`, `NEXT_EXPERIMENTS.md`, `data/README.md`, and `git log` before changing code.
- Real data sources/processing are documented in `data/README.md`; `data/raw/` and `data/processed/` are gitignored. Do not commit raw data, and keep the synthetic fallback working.
- Work incrementally; do not rewrite the working environment/DQN pipeline.
- For long runs, write the script and print the exact command plus a GPU-time estimate. Do **not** launch 7200-episode runs by default; the user runs training locally and explicitly asks for expensive runs.
- Preserve existing results and plots. Add new scripts/results rather than overwriting old ones.
- When the paper omits a detail, make a decision, add a config flag when it matters, and document it in the README and the relevant report.
- Current priority is the scale/length validation in `NEXT_EXPERIMENTS.md`, followed by the six baselines. Online/continual RL method work comes after the baseline result is understood.
