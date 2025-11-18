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
from typing import Dict, List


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


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

@dataclass
class EMSConfig:
    grid_size: int = 10
    ambulances_per_dispatch: int = 4
    num_dispatch_nodes: int = 4
    T_max: float = 3600
    hospital_x: int = 5
    hospital_y: int = 5
    arrival_rate: float = 3.0  # calls per minute default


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

@dataclass
class Ambulance:
    aid: int
    x: float
    y: float
    state: AmbulanceState = AmbulanceState.IDLE
    assigned_call: int = None

@dataclass
class DispatchNode:
    nid: int
    call_queue: List[int] = field(default_factory=list)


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

        self.ambulances: Dict[int, Ambulance] = {}
        self.nodes: Dict[int, DispatchNode] = {}
        self.calls: Dict[int, Call] = {}
        self.calls_served = 0
        self.cid = 0

    # -----------------------------------------------------------------------
    # WORLD INIT
    # -----------------------------------------------------------------------

    def _init_world(self):
        for nid in range(4):
            self.nodes[nid] = DispatchNode(nid)

        start_positions = {
            0: (2,2),
            1: (2,7),
            2: (7,2),
            3: (7,7)
        }

        aid = 0
        for nid in range(4):
            sx, sy = start_positions[nid]
            for _ in range(self.config.ambulances_per_dispatch):
                self.ambulances[aid] = Ambulance(aid, sx, sy)
                aid += 1

    # -----------------------------------------------------------------------
    # CALL GENERATOR
    # -----------------------------------------------------------------------

    def _incident_generator(self, env):
        rate = self.input_call_rate / 60.0

        while env.now < self.config.T_max:
            inter = self.rng.expovariate(rate)
            yield env.timeout(inter)

            cid = self.cid
            self.cid += 1

            x = self.rng.randint(0, self.config.grid_size - 1)
            y = self.rng.randint(0, self.config.grid_size - 1)
            call = Call(cid, x, y, env.now)
            self.calls[cid] = call

            nid = self._loc_to_node(x, y)
            self.nodes[nid].call_queue.append(cid)

            env.process(self._dispatch_logic(env, nid))

    def _loc_to_node(self, x, y):
        h = self.config.grid_size // 2
        if x < h and y < h: return 0
        if x < h and y >= h: return 1
        if x >= h and y < h: return 2
        return 3

    # -----------------------------------------------------------------------
    # DISPATCH
    # -----------------------------------------------------------------------

    def _dispatch_logic(self, env, nid):
        node = self.nodes[nid]

        while node.call_queue:
            cid = node.call_queue[0]
            call = self.calls[cid]

            amb = self._find_ambulance(call.x, call.y)
            if not amb:
                return

            node.call_queue.pop(0)
            amb.assigned_call = cid
            env.process(self._ambulance_process(env, amb, call))
            yield env.timeout(0)

    def _find_ambulance(self, cx, cy):
        best = None
        best_d = 999
        for amb in self.ambulances.values():
            if amb.state == AmbulanceState.IDLE:
                d = abs(amb.x - cx) + abs(amb.y - cy)
                if d < best_d:
                    best = amb
                    best_d = d
        return best

    # -----------------------------------------------------------------------
    # AMBULANCE PROCESS
    # -----------------------------------------------------------------------

    def _ambulance_process(self, env, amb, call):
        amb.state = AmbulanceState.TO_INCIDENT
        yield from self._move(env, amb, call.x, call.y)

        yield env.timeout(5)  # pickup
        call.active = False

        amb.state = AmbulanceState.TO_HOSPITAL
        yield from self._move(env, amb, self.config.hospital_x, self.config.hospital_y)

        yield env.timeout(5)  # dropoff

        amb.state = AmbulanceState.IDLE
        amb.assigned_call = None
        self.calls_served += 1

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
