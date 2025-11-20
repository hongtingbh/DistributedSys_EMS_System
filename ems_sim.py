"""
EMS Simulation Core Logic
-------------------------

Updated version with:
✔ Incremental ambulance movement (visualizable)
✔ Movement code safe for SimPy (no None-return generators)
✔ Correct call handling
✔ Fully compatible with ems_visual.py
"""

from __future__ import annotations
import simpy
import random
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# ENUMS
# ---------------------------------------------------------------------------

class PolicyType(Enum):
    GREEDY = 1
    PENALTY = 2
    ADAPTIVE = 3

class ScenarioType(Enum):
    NORMAL = 1
    NODE_FAILURE = 2
    HIGH_LOAD = 3

class AmbulanceState(Enum):
    IDLE = 1
    TO_INCIDENT = 2
    TO_HOSPITAL = 3
    RETURNING = 4


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

@dataclass
class EMSConfig:
    grid_size: int = 10
    ambulances_per_dispatch: int = 2
    num_dispatch_nodes: int = 3
    T_max: float = 3600
    hospital_x: int = 5
    hospital_y: int = 5
    arrival_rate: float = 3.0  # calls per minute default
    coverage_layout: Dict[int, str] = field(
        default_factory=lambda: {
            0: "high",
            1: "medium",
            2: "medium",
        }
    )
    coverage_ambulances: Dict[str, int] = field(
        default_factory=lambda: {
            "high": 6,
            "medium": 4,
            "low": 2,
        }
    )


# ---------------------------------------------------------------------------
# DATA STRUCTS
# ---------------------------------------------------------------------------

@dataclass
class Call:
    cid: int
    x: int
    y: int
    t_arrival: float
    active: bool = True
    t_dispatch: Optional[float] = None
    t_pickup: Optional[float] = None
    t_complete: Optional[float] = None

@dataclass
class Ambulance:
    aid: int
    x: float
    y: float
    state: AmbulanceState = AmbulanceState.IDLE
    assigned_call: int = None
    home_node: int = 0
    return_process: Optional[simpy.events.Process] = None

@dataclass
class DispatchNode:
    nid: int
    call_queue: List[int] = field(default_factory=list)
    active: bool = True
    coverage_level: str = "medium"


# ---------------------------------------------------------------------------
# SIMULATION
# ---------------------------------------------------------------------------

class EMSSimulation:
    def __init__(
        self,
        config: EMSConfig,
        policy: PolicyType,
        scenario: ScenarioType,
        input_call_rate: float,
        seed: int = 1,
    ):
        self.config = config
        self.policy = policy
        self.scenario = scenario
        self.input_call_rate = input_call_rate
        self.rng = random.Random(seed)
        self.seed = seed

        self.ambulances: Dict[int, Ambulance] = {}
        self.nodes: Dict[int, DispatchNode] = {}
        self.calls: Dict[int, Call] = {}
        self.calls_served = 0
        self.cid = 0
        self.response_times: List[float] = []
        self.turnaround_times: List[float] = []
        self.peak_backlog = 0
        self.node_failure_call_threshold = 100
        self.node_failure_triggered = False
        self.failed_node_id: Optional[int] = None
        self.node_coords: Dict[int, Tuple[int, int]] = {
            0: (2, 7),  # top left
            1: (4, 8),  # top left
            2: (8, 1),  # bottom right
        }

    # -----------------------------------------------------------------------
    # WORLD INIT
    # -----------------------------------------------------------------------

    def _init_world(self):
        self.nodes.clear()
        self.ambulances.clear()

        aid = 0
        for nid in range(self.config.num_dispatch_nodes):
            coverage = self.config.coverage_layout.get(nid, "medium")
            self.nodes[nid] = DispatchNode(nid, coverage_level=coverage)
            sx, sy = self.node_coords.get(nid, (5, 5))
            num_amb = self.config.coverage_ambulances.get(
                coverage,
                self.config.ambulances_per_dispatch,
            )
            num_amb = max(1, num_amb)
            for _ in range(num_amb):
                self.ambulances[aid] = Ambulance(aid, sx, sy, home_node=nid)
                aid += 1

    # -----------------------------------------------------------------------
    # CALL GENERATOR
    # -----------------------------------------------------------------------

    def _incident_generator(self, env):
        while env.now < self.config.T_max:
            rate_per_min = self._current_arrival_rate(env)
            rate_per_sec = max(rate_per_min / 60.0, 1e-6)
            inter = self.rng.expovariate(rate_per_sec)
            yield env.timeout(inter)

            cid = self.cid
            self.cid += 1

            x = self.rng.randint(0, self.config.grid_size - 1)
            y = self.rng.randint(0, self.config.grid_size - 1)
            call = Call(cid, x, y, env.now)
            self.calls[cid] = call

            nid = self._route_call_to_node(x, y)
            self.nodes[nid].call_queue.append(cid)
            self._record_peak_backlog()

            if (
                self.scenario == ScenarioType.NODE_FAILURE
                and not self.node_failure_triggered
                and self.cid >= self.node_failure_call_threshold
            ):
                self._trigger_node_failure()

            env.process(self._dispatch_logic(env, nid))

    def _loc_to_node(self, x, y):
        best = None
        best_d = float("inf")
        for nid in self.nodes.keys():
            nx, ny = self.node_coords.get(nid, (0, 0))
            d = abs(nx - x) + abs(ny - y)
            if d < best_d:
                best = nid
                best_d = d
        return 0 if best is None else best

    def _current_arrival_rate(self, env):
        rate = self.input_call_rate
        if self.scenario == ScenarioType.HIGH_LOAD and self.config.T_max > 0:
            phase = min(env.now / self.config.T_max, 1.0)
            multiplier = 0.5 + phase  # ramps from 0.5x to 1.5x input_call_rate
            return max(0.1, rate * multiplier)
        return rate

    def _route_call_to_node(self, x, y):
        primary = self._loc_to_node(x, y)
        node = self.nodes.get(primary)
        if node and node.active:
            return primary
        return self._find_fallback_node(x, y)

    def _find_fallback_node(self, x, y):
        active_nodes = [nid for nid, node in self.nodes.items() if node.active]
        if not active_nodes:
            return 0
        best = active_nodes[0]
        best_d = float("inf")
        for nid in active_nodes:
            nx, ny = self.node_coords.get(nid, (0, 0))
            d = abs(nx - x) + abs(ny - y)
            if d < best_d:
                best = nid
                best_d = d
        return best

    def _record_peak_backlog(self):
        queue_depth = sum(len(n.call_queue) for n in self.nodes.values())
        if queue_depth > self.peak_backlog:
            self.peak_backlog = queue_depth

    def _trigger_node_failure(self):
        self.node_failure_triggered = True
        failure_node = 1 if self.failed_node_id is None else self.failed_node_id
        self.failed_node_id = failure_node
        node = self.nodes.get(failure_node)
        if not node:
            return
        node.active = False
        pending = list(node.call_queue)
        node.call_queue.clear()
        for cid in pending:
            call = self.calls[cid]
            reassigned = self._find_fallback_node(call.x, call.y)
            self.nodes[reassigned].call_queue.append(cid)

    def _idle_counts_by_node(self):
        counts = {nid: 0 for nid in self.nodes.keys()}
        for amb in self.ambulances.values():
            if amb.state == AmbulanceState.IDLE:
                counts[amb.home_node] = counts.get(amb.home_node, 0) + 1
        return counts

    def _zone_backlog(self):
        return {nid: len(node.call_queue) for nid, node in self.nodes.items()}

    def _distance(self, amb, cx, cy):
        return abs(amb.x - cx) + abs(amb.y - cy)

    # -----------------------------------------------------------------------
    # DISPATCH
    # -----------------------------------------------------------------------

    def _dispatch_logic(self, env, nid):
        node = self.nodes[nid]
        if not node.active:
            return

        while node.call_queue:
            cid = node.call_queue[0]
            call = self.calls[cid]

            amb = self._find_ambulance(call.x, call.y)
            if not amb:
                return
            if amb.return_process is not None and amb.return_process.is_alive:
                amb.return_process.interrupt()
                amb.return_process = None
            if amb.state == AmbulanceState.RETURNING:
                amb.state = AmbulanceState.IDLE

            node.call_queue.pop(0)
            amb.assigned_call = cid
            call.t_dispatch = env.now
            env.process(self._ambulance_process(env, amb, call))
            yield env.timeout(0)

    def _find_ambulance(self, cx, cy):
        allowed_states = {AmbulanceState.IDLE}
        if self.policy == PolicyType.GREEDY:
            allowed_states.add(AmbulanceState.RETURNING)
        candidates = [
            amb for amb in self.ambulances.values()
            if amb.state in allowed_states
        ]
        if not candidates:
            return None

        if self.policy == PolicyType.PENALTY:
            return self._select_penalized(candidates, cx, cy)
        if self.policy == PolicyType.ADAPTIVE:
            return self._select_adaptive(candidates, cx, cy)
        return self._select_greedy(candidates, cx, cy)

    def _select_greedy(self, candidates, cx, cy):
        best = None
        best_score = float("inf")
        for amb in candidates:
            d = self._distance(amb, cx, cy)
            if d < best_score:
                best = amb
                best_score = d
        return best

    def _select_penalized(self, candidates, cx, cy):
        idle_counts = self._idle_counts_by_node()
        coverage_penalty = {"high": 0.0, "medium": 1.5, "low": 3.0}
        best = None
        best_score = float("inf")
        for amb in candidates:
            node = self.nodes.get(amb.home_node)
            coverage = node.coverage_level if node else "medium"
            d = self._distance(amb, cx, cy)
            reserve_penalty = 0.0
            if idle_counts.get(amb.home_node, 0) <= 1 and coverage != "high":
                reserve_penalty = 4.0
            score = d + coverage_penalty.get(coverage, 1.0) + reserve_penalty
            if score < best_score:
                best = amb
                best_score = score
        return best

    def _select_adaptive(self, candidates, cx, cy):
        call_node = self._loc_to_node(cx, cy)
        backlog = self._zone_backlog()
        best = None
        best_score = float("inf")
        for amb in candidates:
            distance = self._distance(amb, cx, cy)
            relocation_penalty = 1.0 if amb.home_node != call_node else 0.0
            home_backlog = backlog.get(amb.home_node, 0)
            target_backlog = backlog.get(call_node, 0)
            pressure_bonus = max(target_backlog - home_backlog, 0) * 0.5
            score = distance + relocation_penalty - pressure_bonus
            if score < best_score:
                best = amb
                best_score = score
        return best

    # -----------------------------------------------------------------------
    # AMBULANCE PROCESS
    # -----------------------------------------------------------------------

    def _ambulance_process(self, env, amb, call):
        amb.state = AmbulanceState.TO_INCIDENT
        yield from self._move(env, amb, call.x, call.y)

        call.t_pickup = env.now
        response_time = call.t_pickup - call.t_arrival
        self.response_times.append(response_time)

        yield env.timeout(5)  # pickup
        call.active = False

        amb.state = AmbulanceState.TO_HOSPITAL
        yield from self._move(env, amb, self.config.hospital_x, self.config.hospital_y)

        yield env.timeout(5)  # dropoff
        call.t_complete = env.now
        turnaround = call.t_complete - call.t_arrival
        self.turnaround_times.append(turnaround)

        amb.state = AmbulanceState.RETURNING
        amb.assigned_call = None
        amb.return_process = env.process(self._return_home(env, amb))
        self.calls_served += 1

    def _return_home(self, env, amb):
        try:
            home_x, home_y = self.node_coords.get(
                amb.home_node,
                (self.config.hospital_x, self.config.hospital_y),
            )
            yield from self._move(env, amb, home_x, home_y)
            amb.state = AmbulanceState.IDLE
        except simpy.Interrupt:
            pass
        finally:
            amb.return_process = None
            if amb.state == AmbulanceState.RETURNING:
                amb.state = AmbulanceState.IDLE

    # -----------------------------------------------------------------------
    # SAFE MOVEMENT GENERATOR
    # -----------------------------------------------------------------------

    def _move(self, env, amb, tx, ty):
        STEP = 0.1
        SPEED = 1 / 10  # 1 grid unit should take 10 simulated seconds
        DIST = SPEED * STEP
        EPS = 1e-3

        while True:
            dx = tx - amb.x
            dy = ty - amb.y

            if abs(dx) < EPS and abs(dy) < EPS:
                amb.x = tx
                amb.y = ty
                yield env.timeout(STEP)
                break

            if abs(dx) >= EPS:
                step = min(DIST, abs(dx))
                amb.x += step if dx > 0 else -step
            else:
                step = min(DIST, abs(dy))
                amb.y += step if dy > 0 else -step

            yield env.timeout(STEP)

    # -----------------------------------------------------------------------
    # METRICS (no issue)
    # -----------------------------------------------------------------------

    def _metrics_sampler(self, env):
        while env.now < self.config.T_max:
            yield env.timeout(20)

    # -----------------------------------------------------------------------
    # SUMMARY HELPERS
    # -----------------------------------------------------------------------

    def get_metrics(self):
        waiting_calls = sum(len(n.call_queue) for n in self.nodes.values())
        open_calls = sum(1 for call in self.calls.values() if call.active)
        avg_response = (
            sum(self.response_times) / len(self.response_times)
            if self.response_times else 0.0
        )
        avg_turnaround = (
            sum(self.turnaround_times) / len(self.turnaround_times)
            if self.turnaround_times else 0.0
        )
        return {
            "calls_generated": len(self.calls),
            "calls_served": self.calls_served,
            "waiting_calls": waiting_calls,
            "open_calls": open_calls,
            "avg_response_time": avg_response,
            "avg_turnaround_time": avg_turnaround,
            "peak_backlog": self.peak_backlog,
        }


def run_simulation_for_policy(
    policy: PolicyType,
    *,
    config: EMSConfig | None = None,
    scenario: ScenarioType = ScenarioType.NORMAL,
    call_rate: float | None = None,
    seed: int = 1,
):
    cfg = config or EMSConfig()
    rate = call_rate if call_rate is not None else cfg.arrival_rate
    sim = EMSSimulation(
        cfg,
        policy=policy,
        scenario=scenario,
        input_call_rate=rate,
        seed=seed,
    )
    sim.env = simpy.Environment()
    sim._init_world()
    sim.env.process(sim._incident_generator(sim.env))
    sim.env.process(sim._metrics_sampler(sim.env))
    sim.env.run(until=cfg.T_max)

    metrics = sim.get_metrics()
    metrics.update(
        {
            "policy": policy,
            "scenario": scenario,
            "seed": seed,
            "call_rate": rate,
        }
    )
    return metrics


def compare_policies(
    policies: List[PolicyType] | None = None,
    *,
    config: EMSConfig | None = None,
    scenario: ScenarioType = ScenarioType.NORMAL,
    call_rate: float | None = None,
    seed: int = 1,
):
    policy_list = policies or list(PolicyType)
    results = []
    for policy in policy_list:
        metrics = run_simulation_for_policy(
            policy,
            config=config,
            scenario=scenario,
            call_rate=call_rate,
            seed=seed,
        )
        if scenario == ScenarioType.HIGH_LOAD:
            peak_rate, peak_metrics = estimate_peak_call_rate(
                policy,
                config=config,
                scenario=scenario,
                call_rate=call_rate,
                seed=seed,
                base_metrics=metrics,
            )
            metrics["peak_call_rate"] = peak_rate
            metrics["peak_metrics"] = peak_metrics
        else:
            metrics["peak_call_rate"] = None
        results.append(metrics)
    return results


def _format_seconds(value: float):
    return "-" if value <= 0 else f"{value:7.1f}"


def _is_system_saturated(metrics):
    backlog_waiting = metrics["waiting_calls"]
    unfinished = metrics["calls_generated"] - metrics["calls_served"]
    return backlog_waiting > 3 or unfinished > 5


def estimate_peak_call_rate(
    policy: PolicyType,
    *,
    config: EMSConfig,
    scenario: ScenarioType,
    call_rate: float,
    seed: int,
    base_metrics: Optional[Dict[str, float]] = None,
    step: float = 0.5,
    max_factor: float = 3.0,
):
    rate = call_rate
    metrics = base_metrics or run_simulation_for_policy(
        policy,
        config=config,
        scenario=scenario,
        call_rate=rate,
        seed=seed,
    )
    best_rate = rate
    best_metrics = metrics

    if _is_system_saturated(metrics):
        return best_rate, best_metrics

    max_rate = call_rate * max_factor
    rate += step
    while rate <= max_rate:
        metrics = run_simulation_for_policy(
            policy,
            config=config,
            scenario=scenario,
            call_rate=rate,
            seed=seed,
        )
        if _is_system_saturated(metrics):
            break
        best_rate = rate
        best_metrics = metrics
        rate += step

    return best_rate, best_metrics


if __name__ == "__main__":
    cfg = EMSConfig()
    seed = 1
    base_call_rate = cfg.arrival_rate
    high_load_rates = [3.0, 5.0, 10.0]
    scenarios_to_run = [
        ScenarioType.NORMAL,
        ScenarioType.NODE_FAILURE,
        ScenarioType.HIGH_LOAD,
    ]

    for scenario in scenarios_to_run:
        rate_options = (
            high_load_rates if scenario == ScenarioType.HIGH_LOAD
            else [base_call_rate]
        )
        for rate in rate_options:
            stats = compare_policies(
                config=cfg,
                scenario=scenario,
                call_rate=rate,
                seed=seed,
            )

            include_peak = scenario == ScenarioType.HIGH_LOAD
            print(
                f"EMS Policy Comparison | Scenario={scenario.name} "
                f"| Seed={seed} | Base Call Rate={rate}/min"
            )
            header = (
                f"{'Policy':<12}"
                f"{'Served':>8}"
                f"{'Generated':>11}"
                f"{'Waiting':>10}"
                f"{'Open':>8}"
                f"{'AvgResp(s)':>12}"
                f"{'AvgCycle(s)':>13}"
                f"{'PeakBacklog':>14}"
            )
            if include_peak:
                header += f"{'PeakRate':>11}"
            print(header)
            print("-" * len(header))
            for entry in stats:
                row = (
                    f"{entry['policy'].name:<12}"
                    f"{entry['calls_served']:>8}"
                    f"{entry['calls_generated']:>11}"
                    f"{entry['waiting_calls']:>10}"
                    f"{entry['open_calls']:>8}"
                    f"{_format_seconds(entry['avg_response_time']):>12}"
                    f"{_format_seconds(entry['avg_turnaround_time']):>13}"
                    f"{entry['peak_backlog']:>14}"
                )
                if include_peak:
                    peak = entry.get("peak_call_rate")
                    peak_txt = "-" if not peak else f"{peak:>10.2f}"
                    row += peak_txt
                print(row)
            print()
