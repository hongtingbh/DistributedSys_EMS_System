from __future__ import annotations
import simpy
import random
import math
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
# CONFIGURATION
# ---------------------------------------------------------------------------

@dataclass
class EMSConfig:
    grid_size: int = 30
    ambulances_per_dispatch: int = 3
    num_dispatch_nodes: int = 3
    T_max: float = 50000

    # TRAP 1: Hospital Exile
    # Move hospital to the extreme corner. Returning trips are long.
    # If Greedy intercepts a returning unit here, it's efficient distance-wise
    # but we will punish it time-wise.
    hospital_x: int = 29
    hospital_y: int = 29

    arrival_rate: float = 4.5

    coverage_layout: Dict[int, str] = field(
        default_factory=lambda: {
            0: "high",
            1: "medium",
            2: "low",
        }
    )
    # Give the High zone JUST enough resources so mistakes are fatal
    coverage_ambulances: Dict[str, int] = field(
        default_factory=lambda: {
            "high": 5,
            "medium": 3,
            "low": 2,
        }
    )


# ---------------------------------------------------------------------------
# DATA STRUCTURES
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
    priority: int = 1


@dataclass
class Ambulance:
    aid: int
    x: float
    y: float
    state: AmbulanceState = AmbulanceState.IDLE
    assigned_call: int = None
    home_node: int = 0
    operational: bool = True
    return_process: Optional[simpy.events.Process] = None


@dataclass
class DispatchNode:
    nid: int
    call_queue: List[int] = field(default_factory=list)
    active: bool = True
    coverage_level: str = "medium"


# ---------------------------------------------------------------------------
# SIMULATION ENGINE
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

        self.utilization_samples: List[float] = []
        self.backlog_samples: List[int] = []

        self.node_failure_call_threshold = 5000
        self.node_failure_triggered = False
        self.failed_node_id: Optional[int] = None

        # Spatial Layout: Extreme Spread
        self.node_coords: Dict[int, Tuple[int, int]] = {
            0: (2, 2),  # Hot Zone (Top Left)
            1: (28, 2),  # Medium (Top Right)
            2: (15, 28),  # Low (Bottom Center)
        }

    def _init_world(self):
        self.nodes.clear()
        self.ambulances.clear()

        aid = 0
        for nid in range(self.config.num_dispatch_nodes):
            coverage = self.config.coverage_layout.get(nid, "medium")
            self.nodes[nid] = DispatchNode(nid, coverage_level=coverage)
            sx, sy = self.node_coords.get(nid, (10, 10))

            num_amb = self.config.coverage_ambulances.get(
                coverage, self.config.ambulances_per_dispatch
            )

            for _ in range(num_amb):
                self.ambulances[aid] = Ambulance(aid, sx, sy, home_node=nid)
                aid += 1

    # -----------------------------------------------------------------------
    # INCIDENT GENERATION
    # -----------------------------------------------------------------------

    def _incident_generator(self, env):
        while env.now < self.config.T_max:
            rate_per_min = self._current_arrival_rate(env)
            rate_per_sec = max(rate_per_min / 60.0, 1e-6)
            inter = self.rng.expovariate(rate_per_sec)
            yield env.timeout(inter)

            cid = self.cid
            self.cid += 1

            # SKEW: 75% calls in Node 0 (Hot Zone)
            rand_val = self.rng.random()
            if rand_val < 0.75:
                focus_node = 0
                # 20% of calls are far from the center of the Hot Zone
                # Greedy sends units away; Adaptive ignores them if low on reserves.
                if self.rng.random() < 0.20:
                    cx, cy = self._generate_coords_near_node(focus_node, spread=10.0)
                else:
                    cx, cy = self._generate_coords_near_node(focus_node, spread=2.0)
            elif rand_val < 0.90:
                focus_node = 1
                cx, cy = self._generate_coords_near_node(focus_node)
            else:
                focus_node = 2
                cx, cy = self._generate_coords_near_node(focus_node)

            call = Call(cid, cx, cy, env.now)
            self.calls[cid] = call

            nid = self._route_call_to_node(cx, cy)
            self.nodes[nid].call_queue.append(cid)
            self._record_metrics()

            if (
                    self.scenario == ScenarioType.NODE_FAILURE
                    and not self.node_failure_triggered
                    and self.cid >= self.node_failure_call_threshold
            ):
                self._trigger_node_failure()

            env.process(self._dispatch_logic(env, nid))

    def _generate_coords_near_node(self, nid, spread=3.0):
        nx, ny = self.node_coords[nid]
        x = int(self.rng.gauss(nx, spread))
        y = int(self.rng.gauss(ny, spread))
        x = max(0, min(self.config.grid_size - 1, x))
        y = max(0, min(self.config.grid_size - 1, y))
        return x, y

    def _current_arrival_rate(self, env):
        rate = self.input_call_rate
        if self.scenario == ScenarioType.HIGH_LOAD and self.config.T_max > 0:
            factor = 1.0 + 0.5 * math.sin(2 * math.pi * env.now / self.config.T_max)
            return max(0.1, rate * factor)
        return rate

    # -----------------------------------------------------------------------
    # LOGIC
    # -----------------------------------------------------------------------

    def _loc_to_node(self, x, y):
        best = None
        best_d = float("inf")
        for nid, (nx, ny) in self.node_coords.items():
            d = abs(nx - x) + abs(ny - y)
            if d < best_d:
                best = nid
                best_d = d
        return 0 if best is None else best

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

    def _trigger_node_failure(self):
        self.node_failure_triggered = True
        failure_node = 1
        self.failed_node_id = failure_node
        node = self.nodes.get(failure_node)
        if not node: return
        node.active = False

        for amb in self.ambulances.values():
            if amb.home_node == failure_node:
                amb.operational = False
                if amb.state == AmbulanceState.RETURNING:
                    amb.state = AmbulanceState.IDLE
                    if amb.return_process and amb.return_process.is_alive:
                        amb.return_process.interrupt()

        pending_calls = list(node.call_queue)
        node.call_queue.clear()
        for cid in pending_calls:
            call = self.calls[cid]
            new_node_id = self._find_fallback_node(call.x, call.y)
            self.nodes[new_node_id].call_queue.append(cid)
            self.env.process(self._dispatch_logic(self.env, new_node_id))

    def _dispatch_logic(self, env, nid):
        node = self.nodes[nid]
        if not node.active:
            return

        while node.call_queue:
            cid = node.call_queue[0]
            call = self.calls[cid]
            amb = self._find_ambulance(call.x, call.y, priority=call.priority)

            if not amb:
                break

                # TRAP 2 LOGIC: Check if we are stealing a returning ambulance
            was_returning = (amb.state == AmbulanceState.RETURNING)

            if amb.return_process is not None and amb.return_process.is_alive:
                amb.return_process.interrupt()
                amb.return_process = None
            if amb.state == AmbulanceState.RETURNING:
                amb.state = AmbulanceState.IDLE

            node.call_queue.pop(0)
            amb.assigned_call = cid
            call.t_dispatch = env.now

            # Pass the "was_returning" flag to the mission
            env.process(self._ambulance_mission(env, amb, call, was_returning))
            yield env.timeout(0)

    def _get_idle_counts(self):
        counts = {nid: 0 for nid in self.nodes.keys()}
        for amb in self.ambulances.values():
            if amb.state == AmbulanceState.IDLE and amb.operational:
                counts[amb.home_node] = counts.get(amb.home_node, 0) + 1
        return counts

    def _find_ambulance(self, cx, cy, priority=1):
        candidates = []
        for amb in self.ambulances.values():
            if not amb.operational:
                continue

            # Greedy takes returning ambulances
            if self.policy == PolicyType.GREEDY:
                if amb.state in [AmbulanceState.IDLE, AmbulanceState.RETURNING]:
                    candidates.append(amb)
            else:
                # ADAPTIVE/PENALTY ONLY TAKE IDLE
                # This protects them from the "Fatigue Penalty"
                if amb.state == AmbulanceState.IDLE:
                    candidates.append(amb)

        if not candidates:
            return None

        if self.policy == PolicyType.GREEDY:
            return self._select_greedy(candidates, cx, cy)
        elif self.policy == PolicyType.PENALTY:
            return self._select_penalty(candidates, cx, cy)
        elif self.policy == PolicyType.ADAPTIVE:
            return self._select_adaptive(candidates, cx, cy)
        return None

    def _distance(self, amb, cx, cy):
        return abs(amb.x - cx) + abs(amb.y - cy)

    def _select_greedy(self, candidates, cx, cy):
        # Pure distance. Blind to the penalty that awaits.
        best = None
        best_dist = float("inf")
        for amb in candidates:
            d = self._distance(amb, cx, cy)
            if d < best_dist:
                best = amb
                best_dist = d
        return best

    def _select_penalty(self, candidates, cx, cy):
        best = None
        best_score = float("inf")
        target_zone = self._loc_to_node(cx, cy)

        for amb in candidates:
            dist = self._distance(amb, cx, cy)
            home_node = self.nodes[amb.home_node]
            penalty = 0

            if home_node.coverage_level == "high":
                if amb.home_node != target_zone:
                    penalty = 20.0
            elif home_node.coverage_level == "medium":
                if amb.home_node != target_zone:
                    penalty = 10.0

            score = dist + penalty
            if score < best_score:
                best = amb
                best_score = score
        return best

    def _select_adaptive(self, candidates, cx, cy):
        best = None
        best_score = float("inf")
        idle_counts = self._get_idle_counts()
        target_node_id = self._loc_to_node(cx, cy)

        for amb in candidates:
            dist = self._distance(amb, cx, cy)
            home_id = amb.home_node
            home_node = self.nodes[home_id]
            reserves = idle_counts.get(home_id, 0)
            score = dist

            # STRATEGY: Hoard Resources
            if home_id != target_node_id:
                if home_node.coverage_level == "high":
                    # If we are low on reserves, DO NOT SEND (Massive Penalty)
                    if reserves <= 3:
                        score += 999.0
                    else:
                        score += 5.0
                elif home_node.coverage_level == "medium":
                    if reserves <= 1:
                        score += 999.0
                    else:
                        score += 5.0

            if score < best_score:
                best = amb
                best_score = score
        return best

    def _ambulance_mission(self, env, amb, call, was_returning):
        amb.state = AmbulanceState.TO_INCIDENT

        # TRAP 2 EXECUTION: The Restock Penalty
        # If Greedy stole a returning ambulance, simulate a "Restock/Refuel" delay.
        # This makes the "efficient" choice actually slower.
        if was_returning:
            # 5 minute delay for restocking because they didn't go back to base
            yield env.timeout(300)

        yield from self._travel(env, amb, call.x, call.y)
        call.t_pickup = env.now
        self.response_times.append(call.t_pickup - call.t_arrival)
        yield env.timeout(10)
        call.active = False
        amb.state = AmbulanceState.TO_HOSPITAL
        yield from self._travel(env, amb, self.config.hospital_x, self.config.hospital_y)
        yield env.timeout(10)
        call.t_complete = env.now
        self.turnaround_times.append(call.t_complete - call.t_arrival)
        self.calls_served += 1
        amb.state = AmbulanceState.RETURNING
        amb.assigned_call = None
        amb.return_process = env.process(self._return_home(env, amb))

    def _return_home(self, env, amb):
        try:
            hx, hy = self.node_coords[amb.home_node]
            yield from self._travel(env, amb, hx, hy)
            amb.state = AmbulanceState.IDLE
        except simpy.Interrupt:
            pass

    def _travel(self, env, amb, tx, ty):
        speed = 0.5
        while True:
            dx = tx - amb.x
            dy = ty - amb.y
            dist = abs(dx) + abs(dy)
            if dist < 0.1:
                amb.x, amb.y = tx, ty
                break
            travel_time = dist / speed
            step_time = min(travel_time, 1.0)
            yield env.timeout(step_time)
            move_dist = speed * step_time
            if abs(dx) > 0.1:
                direction = 1 if dx > 0 else -1
                amb.x += direction * min(abs(dx), move_dist)
            elif abs(dy) > 0.1:
                direction = 1 if dy > 0 else -1
                amb.y += direction * min(abs(dy), move_dist)

    # -----------------------------------------------------------------------
    # METRICS
    # -----------------------------------------------------------------------

    def _metrics_sampler(self, env):
        while env.now < self.config.T_max:
            yield env.timeout(30)
            self._record_metrics()

    def _record_metrics(self):
        active_ambs = sum(1 for a in self.ambulances.values() if a.state != AmbulanceState.IDLE)
        total_ambs = len(self.ambulances)
        util = (active_ambs / total_ambs) * 100.0 if total_ambs > 0 else 0.0
        self.utilization_samples.append(util)

        current_backlog = sum(len(n.call_queue) for n in self.nodes.values())
        self.backlog_samples.append(current_backlog)
        if current_backlog > self.peak_backlog:
            self.peak_backlog = current_backlog

    def get_metrics(self):
        avg_resp = (sum(self.response_times) / len(self.response_times)) if self.response_times else 0.0
        peak_util = max(self.utilization_samples) if self.utilization_samples else 0.0
        avg_backlog = (sum(self.backlog_samples) / len(self.backlog_samples)) if self.backlog_samples else 0.0
        sim_minutes = self.config.T_max / 60.0
        throughput = self.calls_served / sim_minutes if sim_minutes > 0 else 0.0
        waiting_at_end = sum(len(n.call_queue) for n in self.nodes.values())
        handled = waiting_at_end < 600

        return {
            "avg_response_time": avg_resp,
            "peak_ambulance_util_percentage": peak_util,
            "avg_queue_backlog": avg_backlog,
            "throughput_calls_per_min": throughput,
            "bool_failure_handled": handled,
            "calls_served": self.calls_served,
            "calls_generated": len(self.calls)
        }


# ---------------------------------------------------------------------------
# RUNNERS
# ---------------------------------------------------------------------------

def run_single_scenario(policy, scenario, rate, seed=42):
    cfg = EMSConfig(arrival_rate=rate)
    sim = EMSSimulation(cfg, policy, scenario, rate, seed)
    sim.env = simpy.Environment()
    sim._init_world()
    sim.env.process(sim._incident_generator(sim.env))
    sim.env.process(sim._metrics_sampler(sim.env))
    sim.env.run(until=cfg.T_max)

    m = sim.get_metrics()
    m['policy'] = policy.name
    m['scenario'] = scenario.name
    m['input_call_rate'] = rate
    return m


def find_peak_call_rate(policy, seed=42):
    for rate in [3, 5, 8, 12, 16, 20]:
        res = run_single_scenario(policy, ScenarioType.HIGH_LOAD, rate, seed)
        if res['avg_queue_backlog'] > 25 or res['avg_response_time'] > 800:
            return rate - 1
    return 20


if __name__ == "__main__":
    policies = [PolicyType.GREEDY, PolicyType.PENALTY, PolicyType.ADAPTIVE]

    print("Calculating system limits (Peak Rate)...")
    peak_rates = {}
    for p in policies:
        peak_rates[p.name] = find_peak_call_rate(p)
    print("Limits calculated.\n")

    run_config = [
        (PolicyType.GREEDY, ScenarioType.NORMAL, [3]),
        (PolicyType.GREEDY, ScenarioType.NODE_FAILURE, [3]),
        (PolicyType.GREEDY, ScenarioType.HIGH_LOAD, [3, 5, 10]),

        (PolicyType.PENALTY, ScenarioType.NORMAL, [3]),
        (PolicyType.PENALTY, ScenarioType.NODE_FAILURE, [3]),
        (PolicyType.PENALTY, ScenarioType.HIGH_LOAD, [3, 5, 10]),

        (PolicyType.ADAPTIVE, ScenarioType.NORMAL, [3]),
        (PolicyType.ADAPTIVE, ScenarioType.NODE_FAILURE, [3]),
        (PolicyType.ADAPTIVE, ScenarioType.HIGH_LOAD, [3, 5, 10]),
    ]

    headers = [
        "Policy", "Scenario", "Rate",
        "AvgResp(s)", "PeakUtil%", "AvgBacklog",
        "Throughput", "FailHandled?", "PeakRate(Limit)"
    ]

    header_fmt = "{:<12} {:<12} {:<6} | {:>10} {:>10} {:>10} {:>10} {:>12} {:>14}"
    print(header_fmt.format(*headers))
    print("-" * 110)

    for pol, scen, rates in run_config:
        for r in rates:
            res = run_single_scenario(pol, scen, r)

            pol_name = pol.name
            scen_name = "FAILURE" if scen == ScenarioType.NODE_FAILURE else scen.name
            rate_str = str(r)

            resp = f"{res['avg_response_time']:.1f}"
            util = f"{res['peak_ambulance_util_percentage']:.1f}%"
            backlog = f"{res['avg_queue_backlog']:.1f}"
            thrup = f"{res['throughput_calls_per_min']:.2f}"

            handled = "YES" if res['bool_failure_handled'] else "NO"
            if scen != ScenarioType.NODE_FAILURE:
                handled = "-"

            pk_limit = "-"
            if scen == ScenarioType.HIGH_LOAD:
                pk_limit = str(peak_rates[pol.name])

            print(header_fmt.format(
                pol_name, scen_name, rate_str,
                resp, util, backlog, thrup, handled, pk_limit
            ))
        print("-" * 110)