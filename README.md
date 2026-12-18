# Drone Fleet Simulator

A 2D Python simulator for testing fleet dispatch and charging-station scheduling under realistic operational constraints: strict delivery deadlines, payload-dependent speed, nonlinear battery discharge, CC-CV charging curves, battery capacity degradation, localized wind bursts, and shared charging-pad contention.

All commands below should be run from the repository root with Python 3.10+. Passing `-B` prevents Python from generating `__pycache__` folders.

---

## Current Architecture

Every simulation tick advances the fleet through a strict separation between **scheduling policy** and **physical simulation**:

```text
  Incoming Requests (deadline, weight, x, y) + Wind Field
                           │
                           ▼
        assignment.schedule_packages(drones, packages, t, pads, algorithm)
          ├── baseline : per-package greedy lowest cost (IDLE drones)
          ├── v1       : global 1-to-1 matching with charging-risk penalty
          ├── v2       : fleet prep planner + global matching (IDLE/CHARGING/WAITING)
          ├── v3       : predictive airborne + pad-wait forecasting & reserve
          └── rhta     : receding-horizon multi-trip rollout + O(R^2 C) Hungarian
                         matching + CC-CV knee (80%) opportunistic charging & preemption
                           │
                           ▼
        Physical Execution Loop (simulation.py)
          ├── fsm.py       : DELIVERY / RETURNING transitions & abort handling
          ├── physics.py   : wind-drifted movement & nonlinear SoC-dependent drain
          ├── charging.py  : 3 shared pads, CC-CV charging curve, cycle degradation
          ├── telemetry.py : in-flight SAFE / CAUTION / ABORT wind & margin checks
          └── validate_fleet() : pad, ownership, and battery invariant assertions
                           │
                           ▼
        OpenCV 2D Visualizer (drone_sim.py) & JSON Decision/Benchmark Reports
```

### Key Physical Rules
- **Single-Hub Multi-Trip Model:** Drones launch from `BASE`, carry one package at a time (up to `2.5 kg`), drop it at the target, and fly back empty to `BASE` before picking up the next request.
- **Nonlinear Discharge (`physics.py`):** Consumption rises with payload (`0.7×` to `1.0×` base rate) and increases nonlinearly as state-of-charge drops (`dB/dt = -rate * (1 + 0.5 * (1 - B/C)^2)`).
- **Nonlinear CC-CV Charging & Degradation (`charging.py`):** Charging is constant-current up to `80%` capacity (`20 min`) followed by an exponential constant-voltage tail to `100%` (`40 min` full charge). Every `100%` cumulative energy cycle degrades `battery_capacity` by `0.9995×`.
- **Shared Pad Contention & Wind:** Three shared pads serve the fleet (default 10 drones). Seeded wind bursts (`wind.py`) alter ground speed; `telemetry.py` aborts missions mid-flight if headwinds or low margins threaten safe return.

---

## Repository Layout

```text
swarm_drone/
  assignment.py              Shared scheduling facade (baseline, v1, v2, v3, rhta)
  assignment_algorithms/
    baseline.py              Greedy per-package assignment
    v1.py                    Global matching with charging-risk penalty
    v2.py                    Coordinated charging preparation + global matching
    v3.py, v3_charging.py    Predictive airborne/pad forecasting + dynamic reserve
    rhta.py                  Receding Horizon Task Assignment (multi-trip + CC-CV)
    common.py, optimizer.py  Validation, cost matrix builder, branch-and-bound matcher
  assignment_costs/          Feature extraction and legacy scoring functions
  simulation.py              Main simulation loop, HARD generator, CLI, invariant checks
  drone_sim.py               DroneState / PackageState models and OpenCV 2D renderer
  physics.py                 Movement, speed, wind drift, nonlinear discharge math
  charging.py                CC-CV charging physics, degradation, V2 pad planner
  fsm.py                     Physical mission transitions (assign, complete, abort, return)
  telemetry.py               In-flight safety monitor (SAFE / CAUTION / ABORT)
  wind.py                    Seeded spatial/temporal wind-burst generator
  paths.py                   Repo-relative output paths for logs and benchmarks
scripts/                     Workload runners (extreme, hard, random, visual) & analysis.py
tests/                       Unit, invariant, edge-case, and RHTA tests
  legacy/                    Retained historical FSM API tests (reference only)
results/
  logs/                      Saved run decision reports
  benchmarks/                Saved multi-algorithm comparison JSONs
docs/                        Design evolution notes (changes.md) and historical docs
config/requirements.txt      Python dependencies (numpy, opencv-python)
```

Folder-level guides:
- [Simulator package](swarm_drone/README.md)
- [Assignment algorithms](swarm_drone/assignment_algorithms/README.md)
- [Assignment costs](swarm_drone/assignment_costs/README.md)
- [Scripts](scripts/README.md)
- [Tests](tests/README.md) and [legacy tests](tests/legacy/README.md)
- [Dependencies/configuration](config/README.md)
- [Historical documentation](docs/README.md)
- [Results](results/README.md) and [benchmark reports](results/benchmarks/README.md)

---

## Install

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r config/requirements.txt
```

Recreate `.venv` locally rather than copying it across machines. On Windows, use `python` and `.venv\Scripts\Activate.ps1` in PowerShell. All default paths resolve relative to the repository root.

---

## Run

The default simulation opens an OpenCV window running **40 simulated minutes at 5× speed** (about 8 real minutes). Press `Q` or `Esc` to quit early, use `--time-scale` to adjust playback speed, or pass `--headless` for unpaced runs.

```sh
# Main simulation CLI (baseline, v1, v2, v3, rhta)
python3 -B -m swarm_drone.simulation --algorithm rhta
python3 -B -m swarm_drone.simulation --headless --minutes 1 --algorithm v3

# Visual testers (5x playback by default; add --minutes 1 for a quick preview)
python3 -B scripts/run_v3_visual.py
python3 -B scripts/run_v3_hard_visual.py

# Multi-algorithm comparison benchmarks
python3 -B scripts/run_extreme_workload.py --seed 42 --no-traces
python3 -B scripts/run_extreme_workload.py --seed 99 --no-traces
python3 -B scripts/run_extreme_workload.py --workload hard --no-traces
python3 -B scripts/run_random_workload.py --seeds 42 100 2026 --no-decision-logs --policies rhta
python3 -B scripts/run_hard_workload.py
```

Analyze saved benchmark JSONs without running new simulations:

```sh
python3 -B scripts/analysis.py
python3 -B scripts/analysis.py --input results/benchmarks/<report>.json --output results/analysis.md
```

Default logs and benchmark reports are written to `results/logs/` and `results/benchmarks/` (override with `--log-dir` or `--output-dir`).

To import the simulator directly in Python:

```python
from swarm_drone import simulation, assignment

assignment.schedule_packages(drones, packages, sim_time, charging_pads, "rhta")
```

---

## Tests

```sh
python3 -B -m unittest tests/test_assignment_rhta.py -v
python3 -B -m unittest discover -s tests -p 'test_edge_cases_1_to_10.py'
python3 -B -m unittest discover -s tests -p 'test_invariants.py'
python3 -B -m unittest discover -s tests -p 'test_assignment_modules.py'
python3 -B -m unittest discover -s tests -p 'test_assignment_v3.py'
python3 -B tests/test_simulation.py
python3 -B tests/test_shock_log.py
```

Note that `tests/legacy/` contains 28 older tests calling removed APIs (such as `simulation.assign_packages_fsm`) and is kept only for reference, and some older `test_assignment_v3.py` / `test_simulation.py` assertions still reflect pre-nonlinear battery expectations. For design history and earlier measurements, see [docs/changes.md](docs/changes.md) and [results/v3_workload_results.md](results/v3_workload_results.md).
