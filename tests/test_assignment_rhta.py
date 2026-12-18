import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_extreme_workload import generate_extreme_workload, run_single_algorithm
from swarm_drone import assignment, simulation
from swarm_drone.assignment_algorithms import rhta
from swarm_drone.drone_sim import BASE, DroneState, PackageState
from swarm_drone.wind import generate_wind_events


class TestRHTAScheduler(unittest.TestCase):
    def drone(self, drone_id, **kwargs):
        return DroneState(id=drone_id, x=float(BASE[0]), y=float(BASE[1]), **kwargs)

    def package(self, package_id=1, **kwargs):
        values = dict(x=float(BASE[0] + 120), y=float(BASE[1]), deadline=1000.0)
        values.update(kwargs)
        return PackageState(id=package_id, **values)

    def test_hungarian_matches_exhaustive_optimum(self):
        cost_rows = [
            [-1_000_000.0 + 12.0, -1_000_000.0 + 3.0, rhta.INF_COST],
            [-1_000_000.0 + 4.0, -1_000_000.0 + 2.0, -1_000_000.0 + 9.0],
            [rhta.INF_COST, -1_000_000.0 + 8.0, -1_000_000.0 + 1.0],
        ]
        matched = rhta._solve_min_cost_assignment(cost_rows)
        best_score = 0.0
        best_perm = None
        for cols in itertools.permutations(range(4), 3):
            total = 0.0
            valid = True
            for r, c in enumerate(cols):
                if c < 3:
                    w = cost_rows[r][c]
                    if w >= rhta.INF_COST * 0.5:
                        valid = False
                        break
                    total += w
            if valid and total < best_score:
                best_score = total
                best_perm = cols
        chosen_total = sum(cost_rows[r][c] for r, c in enumerate(matched) if c is not None)
        self.assertAlmostEqual(chosen_total, best_score)
        self.assertEqual(tuple(c if c is not None else 3 for c in matched), best_perm)

    def test_opportunistic_charger_stops_at_cc_knee_and_yields_to_planned(self):
        opp = self.drone(1, status="CHARGING", battery=50.0, charging_pad=1, target_battery=100.0)
        planned = self.drone(2, status="IDLE", battery=5.0, preparation_package=1)
        pkg = self.package(1, deadline=2000.0)
        pads = {1: 1}
        rhta._execute_rhta_charging({1: opp, 2: planned}, {1: pkg}, 0.0, pads, 0.11)
        self.assertEqual(opp.status, "IDLE")
        self.assertIsNone(opp.charging_pad)
        self.assertEqual(planned.status, "CHARGING")
        self.assertEqual(pads[1], 2)

    def test_idle_drone_above_20pct_does_not_inflate_waiting_queue(self):
        busy = self.drone(1, status="CHARGING", battery=10.0, charging_pad=1, preparation_package=1)
        idle_ok = self.drone(2, status="IDLE", battery=60.0)
        pkg = self.package(1, deadline=2000.0)
        pads = {1: 1}
        rhta._execute_rhta_charging({1: busy, 2: idle_ok}, {1: pkg}, 0.0, pads, 0.11)
        self.assertEqual(idle_ok.status, "IDLE")
        self.assertIsNone(idle_ok.charging_pad)

    def test_horizon_swap_rescues_tight_package_for_multi_trip(self):
        drone = self.drone(1, battery=90.0)
        # Generous package 1 vs tight package 2: single drone must take 2 first, then 1
        p_gen = self.package(1, x=float(BASE[0] + 120), deadline=200.0)
        p_tight = self.package(2, x=float(BASE[0] + 120), deadline=3.0)
        drones = {1: drone}
        packages = {1: p_gen, 2: p_tight}
        pads = {1: None}
        assignment.schedule_packages(drones, packages, 0.0, pads, "rhta", min_reserve=0)
        self.assertEqual(p_tight.status, "ASSIGNED")
        self.assertEqual(p_tight.assigned_drone, 1)

    def test_parameter_validation(self):
        for reserve in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                assignment.schedule_packages({}, {}, 0.0, {}, "rhta", reserve_fraction=reserve)
        for min_res in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                assignment.schedule_packages({}, {}, 0.0, {}, "rhta", min_reserve=min_res)

    def test_end_to_end_extreme_seed42_delivers_and_keeps_invariants(self):
        manifest = generate_extreme_workload(seed=42, duration=3600.0)
        wind = generate_wind_events(seed=42, max_time=3600.0)
        res = run_single_algorithm("rhta", manifest, wind, 3600.0)
        self.assertEqual(res["failed_drones"], 0)
        self.assertEqual(res["outcomes"]["DELIVERED_LATE"], 0)
        self.assertEqual(res["outcomes"]["DELIVERED_ON_TIME"], 34)


if __name__ == "__main__":
    unittest.main()
