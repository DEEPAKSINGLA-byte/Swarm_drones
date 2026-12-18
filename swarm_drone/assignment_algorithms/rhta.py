"""Receding Horizon Task Assignment (RHTA) scheduler.

Adapted from Song, Park, & Kim (2018), "Persistent UAV delivery logistics:
MILP formulation and efficient heuristic", for a single-depot fleet with
shared charging pads, nonlinear discharge, and CC-CV charging curves.
"""

import math
from ..drone_sim import BASE, DroneState
from ..physics import (
    calculate_delivery_time,
    calculate_mission_distance,
    calculate_mission_time,
    calculate_required_battery,
    calculate_required_target_battery,
    calculate_speed,
    get_base_consumption_rate,
    pixels_to_meters,
    project_battery_drop,
)
from ..charging import FULL_CHARGE_TIME, calculate_charge_time
from ..fsm import assign_package
from .common import build_matrix, log_deferred, validate_packages

ALLOWED_STATES = ("IDLE", "WAITING_FOR_CHARGE", "CHARGING", "DELIVERY", "RETURNING")

HORIZON_SECONDS = 360.0
MAX_HORIZON_PACKAGES = 40
NUM_HORIZON_TRIPS = 3
RESERVE_FRACTION = 0.11
MIN_RESERVE = 2
CRITICAL_SLACK = 15.0
CC_KNEE_FRACTION = 0.80
LOW_BATTERY_FRACTION = 0.20
RECOVERY_WAIT_THRESHOLD = 300.0
COVERAGE_REWARD = 1_000_000.0
INF_COST = 1e12


def _reserve_fraction(value):
    value = RESERVE_FRACTION if value is None else value
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("reserve_fraction must be finite and between 0 and 1")
    return value


def _package_charge_target(drone, package, reserve_fraction):
    end_battery = reserve_fraction * drone.battery_capacity
    required_target = calculate_required_target_battery(
        package, drone.battery_capacity, end_battery
    )
    return min(drone.battery_capacity, required_target)


def _project_state_at_base(drone, all_packages, reasons):
    """Project when a drone next reaches BASE and its remaining battery."""
    time_to_base = 0.0
    battery_at_base = drone.battery

    if drone.status == "DELIVERY":
        current_package = None if all_packages is None else all_packages.get(drone.current_package)
        if current_package is None:
            reasons.append("Missing current package info for DELIVERY drone")
        else:
            dist_out_m = pixels_to_meters(
                math.hypot(current_package.x - drone.x, current_package.y - drone.y)
            )
            dist_ret_m = pixels_to_meters(
                math.hypot(BASE[0] - current_package.x, BASE[1] - current_package.y)
            )
            t_out = dist_out_m / calculate_speed(current_package.weight)
            t_ret = dist_ret_m / calculate_speed(0.0)
            time_to_base = t_out + t_ret
            b_after_out = project_battery_drop(
                drone.battery, drone.battery_capacity, t_out,
                get_base_consumption_rate(current_package.weight),
            )
            battery_at_base = project_battery_drop(
                b_after_out, drone.battery_capacity, t_ret,
                get_base_consumption_rate(0.0),
            )
            if b_after_out <= 0.0 or battery_at_base <= 0.0:
                battery_at_base = -1.0
    elif drone.status == "RETURNING":
        dist_to_base = math.hypot(BASE[0] - drone.x, BASE[1] - drone.y)
        time_to_base = pixels_to_meters(dist_to_base) / calculate_speed(drone.payload)
        battery_at_base = project_battery_drop(
            drone.battery, drone.battery_capacity, time_to_base,
            get_base_consumption_rate(drone.payload),
        )
        if battery_at_base <= 0.0 and dist_to_base > 1e-6:
            battery_at_base = -1.0
    elif drone.status not in ("IDLE", "CHARGING", "WAITING_FOR_CHARGE", "FAILED", "QUARANTINED"):
        reasons.append(f"Unhandled drone status: {drone.status}")

    return time_to_base, battery_at_base


def _is_opportunistic_charger(drone):
    return (
        drone.status == "CHARGING"
        and drone.preparation_package is None
        and drone.battery >= LOW_BATTERY_FRACTION * drone.battery_capacity - 1e-9
    )


def _init_pad_calendar(drones, charging_pads, sim_time):
    """Shared pad release timeline; opportunistic chargers are preemptible at sim_time."""
    pad_free = {
        pad_id: (sim_time if owner is None else float("inf"))
        for pad_id, owner in (charging_pads or {}).items()
    }
    for drone in (drones or {}).values():
        if drone.status != "CHARGING" or drone.charging_pad not in pad_free:
            continue
        if _is_opportunistic_charger(drone):
            pad_free[drone.charging_pad] = sim_time
        else:
            target = min(drone.target_battery, drone.battery_capacity)
            dur = calculate_charge_time(drone.battery_capacity, drone.battery, target)
            pad_free[drone.charging_pad] = sim_time + dur
    return pad_free


def _reserve_pad_slot(pad_free, ready_time, charge_time, preferred_pad=None):
    """Find earliest pad slot for a charging session without mutating pad_free."""
    if charge_time <= 1e-9:
        return None, ready_time, ready_time
    if not pad_free:
        return None, float("inf"), float("inf")
    best_pad = min(
        pad_free,
        key=lambda pad: (
            max(ready_time, pad_free[pad]),
            0 if pad == preferred_pad else 1,
            pad,
        ),
    )
    start = max(ready_time, pad_free[best_pad])
    end = start + charge_time
    return best_pad, start, end


def _evaluate_trip(drone_id, capacity, avail_time, avail_battery, status,
                   charging_pad, is_opportunistic, package, sim_time,
                   pad_free, reserve_fraction, total_flight_time=0.0,
                   cycle_count=0, current_prep_pkg=None):
    """Evaluate assigning `package` as the next trip from `(avail_time, avail_battery)`."""
    reasons = []
    if status not in ALLOWED_STATES:
        reasons.append("Drone unavailable: " + status)
    if status in ("FAILED", "QUARANTINED"):
        reasons.append(f"Drone is {status}")
    if package.weight > 2.5:
        reasons.append("Payload exceeds capacity")

    ideal = DroneState(id=0, x=float(BASE[0]), y=float(BASE[1]), battery_capacity=capacity)
    delivery_time = calculate_delivery_time(ideal, package)
    mission_time = calculate_mission_time(ideal, package)
    required_energy = calculate_required_battery(ideal, package)

    end_reserve = reserve_fraction * capacity
    target_battery = min(
        capacity,
        calculate_required_target_battery(package, capacity, end_reserve),
    )
    if required_energy > capacity + 1e-9 or target_battery > capacity + 1e-9:
        if avail_battery < target_battery - 1e-9:
            reasons.append("Round trip exceeds drone's usable capacity")

    if avail_battery < 0.0:
        reasons.append("Drone will fail before reaching base")

    charge_time = (
        0.0
        if avail_battery >= target_battery - 1e-9
        else calculate_charge_time(capacity, max(0.0, avail_battery), target_battery)
    )

    if charge_time <= 1e-9:
        pad_id = None
        pad_wait = 0.0
        charge_start = avail_time
        dispatch_time = avail_time
    elif status == "CHARGING" and charging_pad in pad_free and not is_opportunistic and avail_time <= sim_time + 1e-9:
        pad_id = charging_pad
        pad_wait = 0.0
        charge_start = avail_time
        dispatch_time = avail_time + charge_time
    else:
        pad_id, charge_start, dispatch_time = _reserve_pad_slot(
            pad_free, avail_time, charge_time, preferred_pad=charging_pad
        )
        pad_wait = max(0.0, charge_start - avail_time)

    arrival_time = dispatch_time + delivery_time
    if not math.isfinite(arrival_time) or arrival_time > package.deadline + 1e-9:
        reasons.append("Predicted arrival after deadline")

    launch_battery = min(capacity, max(avail_battery, target_battery))
    b_after_del = project_battery_drop(
        launch_battery, capacity, delivery_time, get_base_consumption_rate(package.weight)
    )
    return_time_dur = mission_time - delivery_time
    return_battery = project_battery_drop(
        b_after_del, capacity, return_time_dur, get_base_consumption_rate(0.0)
    )
    return_time = dispatch_time + mission_time
    slack = package.deadline - arrival_time

    return {
        "drone_id": drone_id,
        "status": status,
        "battery": avail_battery,
        "capacity": capacity,
        "arrival": arrival_time,
        "required_energy": required_energy,
        "reasons": reasons,
        "slack": slack,
        "time_to_base": max(0.0, avail_time - sim_time),
        "battery_at_base": avail_battery,
        "waiting_for_pad": pad_wait,
        "charge_time": charge_time,
        "charge_start": charge_start,
        "pad_id": pad_id,
        "dispatch_time": dispatch_time,
        "target_battery": target_battery,
        "predicted_launch_battery": launch_battery,
        "predicted_return_time": return_time,
        "predicted_return_battery": return_battery,
        "urgent": slack <= CRITICAL_SLACK,
        "requires_dispatch": dispatch_time <= sim_time + 1e-9,
        "raw_distance": calculate_mission_distance(ideal, package),
        "total_flight_time": total_flight_time,
        "cycle_count": cycle_count,
        "is_current_prep": current_prep_pkg == package.id,
    }


def _solve_min_cost_assignment(cost_rows):
    """Exact Hungarian O(R^2 * C) solver for rectangular matrices with dummy skip cols.

    `cost_rows` is a list of R lists of length P. Each row i can either match a
    real package j in [0, P) at cost `cost_rows[i][j]` or take its own dummy
    unassigned column `P + i` at cost 0.0.
    """
    n_rows = len(cost_rows)
    if n_rows == 0:
        return []
    n_pkgs = len(cost_rows[0])
    n_cols = n_pkgs + n_rows

    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        row = cost_rows[i - 1]
        p[0] = i
        j0 = 0
        minv = [INF_COST] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF_COST
            j1 = 0
            r_row = cost_rows[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, n_cols + 1):
                if used[j]:
                    continue
                if j <= n_pkgs:
                    w = r_row[j - 1]
                elif j == n_pkgs + i0:
                    w = 0.0
                else:
                    w = INF_COST
                cur = w - u_i0 - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [None] * n_rows
    for j in range(1, n_pkgs + 1):
        if p[j] > 0:
            assignment[p[j] - 1] = j - 1
    return assignment


def _score_rhta_candidate(candidate, sim_time, scarcity_weight=0.0):
    """Lower is better; always negative when feasible so coverage dominates."""
    wait_total = candidate["time_to_base"] + candidate["waiting_for_pad"] + candidate["charge_time"]
    arrival_delay = max(0.0, candidate["arrival"] - sim_time)
    soc_frac = candidate["predicted_launch_battery"] / max(candidate["capacity"], 1e-6)
    low_soc_penalty = max(0.0, 0.50 - soc_frac) * 20.0
    cv_tail_penalty = (
        max(0.0, candidate["target_battery"] / max(candidate["capacity"], 1e-6) - CC_KNEE_FRACTION) * 80.0
        if candidate["charge_time"] > 0 else 0.0
    )
    balance_term = 0.002 * candidate["total_flight_time"] + 0.5 * candidate["cycle_count"]
    stability_bonus = -5.0 if candidate["is_current_prep"] else 0.0
    urgency_bonus = -250.0 if candidate["urgent"] else 0.0
    scarcity_bonus = -scarcity_weight

    edge_cost = (
        0.5 * arrival_delay
        + 1.0 * wait_total
        + 0.25 * candidate["charge_time"]
        + low_soc_penalty
        + cv_tail_penalty
        + balance_term
        + stability_bonus
        + urgency_bonus
        + scarcity_bonus
    )
    return -COVERAGE_REWARD + edge_cost


def candidate_details(drone, package, sim_time, allowed, plan=None, algorithm="rhta",
                      all_packages=None, drones=None, charging_pads=None,
                      reserve_fraction=None):
    reserve_fraction = _reserve_fraction(reserve_fraction)
    reasons = []
    if drone.status not in allowed:
        reasons.append("Drone unavailable: " + drone.status)
    if drone.status in ("FAILED", "QUARANTINED"):
        reasons.append(f"Drone is {drone.status}")
    time_to_base, battery_at_base = _project_state_at_base(drone, all_packages, reasons)
    pad_free = _init_pad_calendar(drones or {drone.id: drone}, charging_pads or {}, sim_time)
    cand = _evaluate_trip(
        drone.id,
        drone.battery_capacity,
        sim_time + time_to_base,
        battery_at_base,
        drone.status,
        drone.charging_pad,
        _is_opportunistic_charger(drone),
        package,
        sim_time,
        pad_free,
        reserve_fraction,
        total_flight_time=drone.total_flight_time,
        cycle_count=drone.cycle_count,
        current_prep_pkg=drone.preparation_package,
    )
    if reasons:
        cand["reasons"] = list(dict.fromkeys(reasons + cand["reasons"]))
    return cand


def _feature_fn(drone, package, candidate, sim_time):
    remaining_deadline = max(package.deadline - sim_time, 1e-6)
    slack = candidate["slack"]
    launch_batt = candidate["predicted_launch_battery"]
    reserve_frac = (launch_batt - candidate["required_energy"]) / max(drone.battery_capacity, 1e-6)
    charging_risk = 0.0 if reserve_frac > 0.30 else (0.5 if reserve_frac > 0.15 else 1.0)
    return {
        "drone_id": drone.id,
        "deadline_cost": 1.0 - slack / remaining_deadline,
        "energy_cost": candidate["required_energy"] / max(launch_batt, 1e-6),
        "raw_distance": candidate["raw_distance"],
        "raw_utilization": drone.total_flight_time,
        "charging_risk": charging_risk,
        "slack": slack,
        "predicted_dispatch_time": candidate["dispatch_time"],
        "predicted_arrival_time": candidate["arrival"],
        "predicted_slack": slack,
        "time_to_base": candidate["time_to_base"],
        "battery_at_base": candidate["battery_at_base"],
        "waiting_for_pad": candidate["waiting_for_pad"],
        "charge_time": candidate["charge_time"],
        "predicted_battery_after_charge": launch_batt,
        "urgent": candidate["urgent"],
    }


def _score_fn(features, max_distance, avg_flight_time, package, sim_time):
    remaining_deadline = max(package.deadline - sim_time, 1e-6)
    norm_dist = features["raw_distance"] / max(max_distance, 1e-6)
    balance = features["raw_utilization"] / max(avg_flight_time, 1e-6)
    prep = (features["time_to_base"] + features["waiting_for_pad"] + features["charge_time"]) / remaining_deadline
    score = (
        10.0 * features["deadline_cost"]
        + 3.0 * features["energy_cost"]
        + norm_dist
        + 2.0 * balance
        + 2.0 * prep
    )
    return {
        "score": score,
        "deadline": 10.0 * features["deadline_cost"],
        "energy": 3.0 * features["energy_cost"],
        "distance": norm_dist,
        "balance": 2.0 * balance,
        "charging": 2.0 * prep,
    }


def build_cost_matrix(drones, packages, sim_time, package_plans=None, charging_pads=None,
                      reserve_fraction=None):
    charging_pads = charging_pads or {}
    reserve_fraction = _reserve_fraction(reserve_fraction)

    def prepare(candidates, package):
        arrivals = [c["arrival"] for c in candidates if not c["reasons"]]
        urgent = bool(arrivals) and package.deadline - min(arrivals) <= CRITICAL_SLACK
        for candidate in candidates:
            candidate["urgent"] = urgent
            candidate["requires_dispatch"] = candidate["dispatch_time"] <= sim_time + 1e-9
            candidate["policy_reason"] = None

    return build_matrix(
        drones, packages, sim_time,
        lambda d, p, plan: candidate_details(
            d, p, sim_time, ALLOWED_STATES, plan, all_packages=packages,
            drones=drones, charging_pads=charging_pads, reserve_fraction=reserve_fraction,
        ),
        lambda d, p, c: _feature_fn(d, p, c, sim_time),
        lambda f, dist, avg, p: _score_fn(f, dist, avg, p, sim_time),
        package_plans, prepare,
    )


def _commit_trip_to_state(state, cand, pad_free):
    """Advance simulated drone cursor and reserve pad slot for RHTA rollout."""
    if cand["charge_time"] > 1e-9 and cand["pad_id"] is not None:
        pad_free[cand["pad_id"]] = cand["dispatch_time"]
    state["avail_time"] = cand["predicted_return_time"]
    state["avail_battery"] = cand["predicted_return_battery"]
    state["status"] = "IDLE"
    state["charging_pad"] = None
    state["is_opportunistic"] = False
    state["total_flight_time"] += cand["predicted_return_time"] - cand["dispatch_time"]
    state["route"].append(cand)


def _plan_rolling_horizon(drone_states, horizon_packages, pad_free, sim_time,
                          reserve_fraction, dispatch_budget):
    """Multi-trip RHTA planner over [sim_time, sim_time + HORIZON_SECONDS]."""
    if not drone_states or not horizon_packages:
        return {}

    n_drones = len(drone_states)
    remaining_pkgs = list(horizon_packages)

    # Round 1: exact bipartite matching with dispatch budget awareness & scarcity bonuses
    def build_round_matrix(states, pkgs, pads, enforce_budget):
        feasible_counts = [0] * len(pkgs)
        eval_grid = [[None] * len(pkgs) for _ in range(len(states))]
        for i, st in enumerate(states):
            for j, pkg in enumerate(pkgs):
                cand = _evaluate_trip(
                    st["drone_id"], st["capacity"], st["avail_time"], st["avail_battery"],
                    st["status"], st["charging_pad"], st["is_opportunistic"],
                    pkg, sim_time, pads, reserve_fraction,
                    total_flight_time=st["total_flight_time"],
                    cycle_count=st["cycle_count"],
                    current_prep_pkg=st["current_prep_pkg"],
                )
                if cand["reasons"]:
                    continue
                if cand["dispatch_time"] - sim_time > HORIZON_SECONDS and not cand["urgent"]:
                    continue
                if enforce_budget and cand["requires_dispatch"] and not cand["urgent"] and dispatch_budget <= 0:
                    continue
                eval_grid[i][j] = cand
                feasible_counts[j] += 1

        cost_grid = [[INF_COST] * len(pkgs) for _ in range(len(states))]
        for i in range(len(states)):
            for j in range(len(pkgs)):
                cand = eval_grid[i][j]
                if cand is not None:
                    scarcity = 80.0 / max(feasible_counts[j], 1)
                    cost_grid[i][j] = _score_rhta_candidate(cand, sim_time, scarcity)
        return eval_grid, cost_grid

    sim_states = [dict(st, route=[]) for st in drone_states]
    sim_pads = dict(pad_free)

    eval1, cost1 = build_round_matrix(sim_states, remaining_pkgs, sim_pads, enforce_budget=True)
    assign1 = _solve_min_cost_assignment(cost1)

    # Enforce dispatch_budget if non-urgent immediate dispatches exceed budget
    if dispatch_budget is not None:
        immediate_nonurgent = [
            (i, j, eval1[i][j])
            for i, j in enumerate(assign1)
            if j is not None and eval1[i][j]["requires_dispatch"] and not eval1[i][j]["urgent"]
        ]
        if len(immediate_nonurgent) > dispatch_budget:
            immediate_nonurgent.sort(key=lambda item: (item[2]["slack"], -cost1[item[0]][item[1]]))
            allowed_pairs = {(i, j) for i, j, _ in immediate_nonurgent[:dispatch_budget]}
            for i, j, _ in immediate_nonurgent:
                if (i, j) not in allowed_pairs:
                    cost1[i][j] = INF_COST
            assign1 = _solve_min_cost_assignment(cost1)

    first_trip = {}
    used_pkg_ids = set()
    for i, j in enumerate(assign1):
        if j is not None:
            pkg = remaining_pkgs[j]
            cand = eval1[i][j]
            first_trip[sim_states[i]["drone_id"]] = (pkg, cand)
            used_pkg_ids.add(pkg.id)
            _commit_trip_to_state(sim_states[i], cand, sim_pads)

    # Rounds 2..NUM_HORIZON_TRIPS: multi-trip rollout inside horizon [t, t + H]
    for _trip in range(2, NUM_HORIZON_TRIPS + 1):
        rem = [p for p in remaining_pkgs if p.id not in used_pkg_ids]
        if not rem:
            break
        eval_k, cost_k = build_round_matrix(sim_states, rem, sim_pads, enforce_budget=False)
        assign_k = _solve_min_cost_assignment(cost_k)
        progressed = False
        for i, j in enumerate(assign_k):
            if j is not None:
                pkg = rem[j]
                cand = eval_k[i][j]
                used_pkg_ids.add(pkg.id)
                _commit_trip_to_state(sim_states[i], cand, sim_pads)
                progressed = True
        if not progressed:
            break

    # Horizon Polish: check if an uncovered tight package can swap into Round 1
    # when the displaced package can still be served in Round 2 (increases coverage)
    uncovered = [p for p in remaining_pkgs if p.id not in used_pkg_ids]
    if uncovered and first_trip:
        uncovered.sort(key=lambda p: (p.deadline, p.id))
        for p_miss in uncovered:
            best_rescue = None
            for idx_d, st in enumerate(drone_states):
                did = st["drone_id"]
                if did not in first_trip:
                    continue
                if dispatch_budget is not None and dispatch_budget <= 0:
                    continue
                p_old, c_old = first_trip[did]
                # Try replacing did's first trip with p_miss (evaluated on initial pad_free)
                c_miss = _evaluate_trip(
                    st["drone_id"], st["capacity"], st["avail_time"], st["avail_battery"],
                    st["status"], st["charging_pad"], st["is_opportunistic"],
                    p_miss, sim_time, pad_free, reserve_fraction,
                    total_flight_time=st["total_flight_time"],
                    cycle_count=st["cycle_count"],
                    current_prep_pkg=st["current_prep_pkg"],
                )
                if c_miss["reasons"]:
                    continue
                if c_miss["requires_dispatch"] and not c_miss["urgent"] and dispatch_budget == 0:
                    continue
                # Can did ALSO still serve p_old right after p_miss?
                temp_pads = dict(pad_free)
                if c_miss["charge_time"] > 1e-9 and c_miss["pad_id"] is not None:
                    temp_pads[c_miss["pad_id"]] = c_miss["dispatch_time"]
                c_followup = _evaluate_trip(
                    st["drone_id"], st["capacity"],
                    c_miss["predicted_return_time"], c_miss["predicted_return_battery"],
                    "IDLE", None, False, p_old, sim_time, temp_pads, reserve_fraction,
                )
                if not c_followup["reasons"]:
                    gain = c_followup["slack"]
                    if best_rescue is None or gain > best_rescue[0]:
                        best_rescue = (gain, did, p_miss, c_miss)
            if best_rescue is not None:
                _, did, p_miss, c_miss = best_rescue
                first_trip[did] = (p_miss, c_miss)
                used_pkg_ids.add(p_miss.id)

    return first_trip


def _execute_rhta_charging(drones, packages, sim_time, charging_pads, reserve_fraction):
    """Demand-driven CC-CV-aware charging with opportunistic preemption."""
    if not charging_pads:
        return

    waiting_drones = []
    opportunistic_drones = []

    for drone in drones.values():
        if (
            drone.status not in ("IDLE", "WAITING_FOR_CHARGE", "CHARGING")
            or drone.current_package is not None
            or drone.payload != 0
            or math.hypot(drone.x - BASE[0], drone.y - BASE[1]) > 1e-6
        ):
            continue

        package = packages.get(drone.preparation_package)
        has_plan = (
            package is not None
            and package.status == "PENDING"
            and package.assigned_drone is None
            and not package.delivered
            and package.request_time <= sim_time <= package.deadline
        )

        if has_plan:
            drone.target_battery = _package_charge_target(drone, package, reserve_fraction)
        else:
            drone.preparation_package = None
            # Cap unplanned/opportunistic charging at the 80% CC knee to avoid the slow CV tail
            drone.target_battery = min(drone.battery_capacity, CC_KNEE_FRACTION * drone.battery_capacity)

        drone.target_battery = min(drone.target_battery, drone.battery_capacity)

        if drone.battery >= drone.target_battery - 1e-9:
            if drone.charging_pad is not None:
                charging_pads[drone.charging_pad] = None
                drone.charging_pad = None
            drone.status = "IDLE"
            drone.wait_start_time = None
            drone.low_battery_wait_since = None
            continue

        # Needs energy
        if has_plan:
            if drone.status != "CHARGING":
                drone.status = "WAITING_FOR_CHARGE"
                if drone.wait_start_time is None:
                    drone.wait_start_time = sim_time
                waiting_drones.append((0, package.deadline, drone.target_battery - drone.battery, drone))
        elif drone.battery < LOW_BATTERY_FRACTION * drone.battery_capacity - 1e-9:
            # Low battery (< 20%): recovery charging queue
            if drone.low_battery_wait_since is None:
                drone.low_battery_wait_since = sim_time
            if drone.status != "CHARGING":
                drone.status = "WAITING_FOR_CHARGE"
                if drone.wait_start_time is None:
                    drone.wait_start_time = sim_time
                overdue = (sim_time - drone.low_battery_wait_since) >= RECOVERY_WAIT_THRESHOLD
                prio = 0 if overdue else 1
                waiting_drones.append((prio, drone.low_battery_wait_since, drone.battery, drone))
        else:
            # Opportunistic range [20%, 80%): stay IDLE unless a pad is completely free
            if drone.status == "CHARGING":
                opportunistic_drones.append(drone)
            else:
                drone.status = "IDLE"
                drone.wait_start_time = None
                opportunistic_drones.append(drone)

    # Priority order: overdue recovery / planned missions first, then low-battery recovery
    waiting_drones.sort(key=lambda item: (item[0], item[1], item[2], item[3].id))

    # Preempt opportunistic chargers on pads if planned/recovery drones are waiting
    preemptable_pads = [
        d.charging_pad for d in opportunistic_drones
        if d.status == "CHARGING" and d.charging_pad is not None
    ]
    opportunistic_by_pad = {
        d.charging_pad: d for d in opportunistic_drones if d.charging_pad is not None
    }

    for _, _, _, drone in waiting_drones:
        free = [pad for pad, owner in charging_pads.items() if owner is None]
        if free:
            pad = min(free)
        elif preemptable_pads:
            pad = preemptable_pads.pop(0)
            victim = opportunistic_by_pad.pop(pad)
            charging_pads[pad] = None
            victim.charging_pad = None
            victim.status = "IDLE"
            victim.wait_start_time = None
        else:
            break

        charging_pads[pad] = drone.id
        drone.charging_pad = pad
        drone.status = "CHARGING"
        drone.wait_start_time = None

    # Fill any still-unused pads opportunistically up to the 80% CC knee
    idle_opp = [
        d for d in opportunistic_drones
        if d.status == "IDLE" and d.battery < d.target_battery - 1e-9
    ]
    idle_opp.sort(key=lambda d: (d.battery / max(d.battery_capacity, 1e-6), d.id))
    for drone in idle_opp:
        free = [pad for pad, owner in charging_pads.items() if owner is None]
        if not free:
            break
        pad = min(free)
        charging_pads[pad] = drone.id
        drone.charging_pad = pad
        drone.status = "CHARGING"
        drone.wait_start_time = None


def schedule_packages(drones, packages, sim_time, charging_pads,
                      reserve_fraction=None, min_reserve=None):
    algorithm = "rhta"
    reserve_fraction = _reserve_fraction(reserve_fraction)
    min_reserve = MIN_RESERVE if min_reserve is None else min_reserve
    if not isinstance(min_reserve, int) or isinstance(min_reserve, bool) or min_reserve < 0:
        raise ValueError("min_reserve must be a nonnegative integer")

    validate_packages(drones, packages, sim_time)
    _execute_rhta_charging(drones, packages, sim_time, charging_pads, reserve_fraction)

    pending_packages = [
        p for p in packages.values()
        if p.status == "PENDING" and p.assigned_drone is None and not p.delivered
        and p.request_time <= sim_time
    ]
    if not pending_packages:
        for drone in drones.values():
            drone.preparation_package = None
        return

    # Sort pending by deadline and select bounded horizon window [t, t + H]
    pending_sorted = sorted(pending_packages, key=lambda p: (p.deadline, p.request_time, p.id))
    horizon_packages = pending_sorted[:MAX_HORIZON_PACKAGES]

    healthy = [d for d in drones.values() if d.status not in ("FAILED", "QUARANTINED")]
    effective_reserve = min(min_reserve, max(0, len(healthy) - 1))
    usable = [
        d for d in healthy
        if d.status in ("IDLE", "CHARGING", "WAITING_FOR_CHARGE")
        and d.current_package is None and d.payload == 0
        and math.hypot(d.x - BASE[0], d.y - BASE[1]) <= 1e-6
        and d.battery >= LOW_BATTERY_FRACTION * d.battery_capacity
    ]
    dispatch_budget = (
        len(healthy) if effective_reserve == 0
        else max(0, len(usable) - effective_reserve)
    )

    drone_states = []
    for d in healthy:
        reasons = []
        time_to_base, battery_at_base = _project_state_at_base(d, packages, reasons)
        if reasons or battery_at_base < 0.0:
            continue
        drone_states.append({
            "drone_id": d.id,
            "capacity": d.battery_capacity,
            "avail_time": sim_time + time_to_base,
            "avail_battery": battery_at_base,
            "status": d.status,
            "charging_pad": d.charging_pad,
            "is_opportunistic": _is_opportunistic_charger(d),
            "total_flight_time": d.total_flight_time,
            "cycle_count": d.cycle_count,
            "current_prep_pkg": d.preparation_package,
        })

    pad_free = _init_pad_calendar(drones, charging_pads, sim_time)
    first_trip = _plan_rolling_horizon(
        drone_states, horizon_packages, pad_free, sim_time,
        reserve_fraction, dispatch_budget,
    )

    for drone in drones.values():
        drone.preparation_package = None

    assigned_pids = set()
    deferred_pids = set()

    for drone_id, (package, cand) in first_trip.items():
        drone = drones[drone_id]
        plan = {
            "drone_id": drone.id,
            "package_id": package.id,
            "target_battery": cand["target_battery"],
            "charge_end": cand["dispatch_time"],
            "predicted_arrival": cand["arrival"],
        }
        can_dispatch_now = (
            cand["dispatch_time"] <= sim_time + 1e-9
            and drone.status in ("IDLE", "CHARGING", "WAITING_FOR_CHARGE")
            and drone.current_package is None
            and drone.payload == 0
            and math.hypot(drone.x - BASE[0], drone.y - BASE[1]) <= 1e-6
            and drone.battery >= cand["target_battery"] - 1e-9
        )
        if can_dispatch_now:
            if drone.charging_pad is not None:
                charging_pads[drone.charging_pad] = None
                drone.charging_pad = None
            drone.target_battery = cand["target_battery"]
            assign_package(drone, package, sim_time, algorithm, plan)
            assigned_pids.add(package.id)
        else:
            drone.preparation_package = package.id
            drone.target_battery = cand["target_battery"]
            deferred_pids.add(package.id)
            last = package.decision_history[-1] if package.decision_history else None
            same_forecast = (
                last is not None
                and last.get("action") == "DEFERRED"
                and last.get("selected_drone") == drone.id
                and last.get("predicted_dispatch_time") is not None
                and abs(last["predicted_dispatch_time"] - cand["dispatch_time"]) < 1.0
            )
            if not same_forecast:
                package.decision_history.append({
                    "sim_time": sim_time,
                    "algorithm": algorithm,
                    "action": "DEFERRED",
                    "selected_drone": drone.id,
                    "reason": (
                        f"RHTA planned for Drone {drone.id}, dispatch at "
                        f"{cand['dispatch_time']:.1f}s"
                    ),
                    "predicted_dispatch_time": cand["dispatch_time"],
                    "preparation": plan,
                })

    for package in pending_packages:
        if package.id not in assigned_pids and package.id not in deferred_pids:
            last = package.decision_history[-1] if package.decision_history else None
            if last is not None and last.get("action") == "DEFERRED" and last.get("algorithm") == algorithm:
                continue
            package.decision_history.append({
                "sim_time": sim_time,
                "algorithm": algorithm,
                "action": "DEFERRED",
                "selected_drone": None,
                "reason": "RHTA horizon full or awaiting feasible drone/pad window",
                "candidates": [],
                "preparation": None,
            })

    _execute_rhta_charging(drones, packages, sim_time, charging_pads, reserve_fraction)
