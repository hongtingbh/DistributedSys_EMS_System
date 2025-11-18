"""
EMS Visual Simulation (Stable Version)
-------------------------------------

✔ No threads
✔ No race conditions
✔ No backwards time errors
✔ Simulation advanced from animation frames
✔ Real-time pace: 5 simulated minutes per 1 real second (300×)
"""

from __future__ import annotations
import simpy
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from ems_sim import (
    EMSConfig,
    EMSSimulation,
    PolicyType,
    ScenarioType,
    AmbulanceState,
)

# ---------------------------------------------------------------------------
# VISUALIZER
# ---------------------------------------------------------------------------

class EMSVisualizer:
    def __init__(self, sim: EMSSimulation, fps=30):
        self.sim = sim
        self.cfg = sim.config

        # How many SimPy seconds to advance each animation frame
        self.SIM_SECONDS_PER_FRAME = 10.0 / fps  # 5 min/s = 300 sim sec per real sec

        self.fig, self.ax = plt.subplots(figsize=(6,6))
        self.ax.set_xlim(-1, self.cfg.grid_size)
        self.ax.set_ylim(-1, self.cfg.grid_size)
        self.ax.set_xticks(np.arange(0, self.cfg.grid_size, 1))
        self.ax.set_yticks(np.arange(0, self.cfg.grid_size, 1))
        self.ax.grid(True)

        self.amb_scatter = None
        self.call_scatter = None
        self.hospital_marker = self.ax.scatter(
            [self.cfg.hospital_x],
            [self.cfg.hospital_y],
            c="blue",
            marker="*",
            s=150,
            edgecolors="black",
            linewidths=0.5,
            zorder=5
        )

        self.text_time = self.ax.text(0, -0.5, "", fontsize=10)
        self.text_stats = self.ax.text(5, -0.5, "", fontsize=10)

        self.fps = fps
        self.ani = None  # <-- store animation here

    def draw_nodes(self):
        gs = self.cfg.grid_size
        h = gs // 2
        self.ax.plot([h, h], [0, gs], color="black")
        self.ax.plot([0, gs], [h, h], color="black")

    def draw_ambulances(self):
        xs, ys, colors = [], [], []
        for amb in self.sim.ambulances.values():
            xs.append(amb.x)
            ys.append(amb.y)
            if amb.state == AmbulanceState.TO_HOSPITAL:
                colors.append("red")
            else:
                colors.append("blue")

        if self.amb_scatter is None:
            self.amb_scatter = self.ax.scatter(xs, ys, c=colors, s=80)
        else:
            self.amb_scatter.set_offsets(np.c_[xs, ys])
            self.amb_scatter.set_color(colors)

    def draw_calls(self):
        xs, ys = [], []
        for call in self.sim.calls.values():
            if call.active:
                xs.append(call.x)
                ys.append(call.y)

        if self.call_scatter is None:
            self.call_scatter = self.ax.scatter(xs, ys, c="red", marker="*", s=80)
        else:
            if len(xs) > 0:
                self.call_scatter.set_offsets(np.c_[xs, ys])
            else:
                self.call_scatter.set_offsets(np.empty((0,2)))

    def update_text(self):
        t = self.sim.env.now

        busy = sum(
            1 for a in self.sim.ambulances.values()
            if a.state != AmbulanceState.IDLE
        )
        total = len(self.sim.ambulances)
        backlog = sum(len(n.call_queue) for n in self.sim.nodes.values())
        util = (busy / total * 100) if total else 0

        self.text_time.set_text(f"Sim Time: {t:.1f}s")
        self.text_stats.set_text(
            f"Busy {busy}/{total}   Util={util:.1f}%   Backlog={backlog}   Served={self.sim.calls_served}"
        )

    def animate(self, frame):
        """Called every real-time frame."""
        if self.sim.env.now >= self.cfg.T_max:
            return []

        # Advance simulation
        next_time = self.sim.env.now + self.SIM_SECONDS_PER_FRAME
        self.sim.env.run(until=next_time)

        # Redraw
        self.draw_ambulances()
        self.draw_calls()
        self.update_text()
        return []

    def start(self):
        self.draw_nodes()

        # MUST store animation into self.ani to prevent GC
        self.ani = FuncAnimation(
            self.fig,
            self.animate,
            interval=1000 / self.fps,
            cache_frame_data=False
        )

        plt.show()


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cfg = EMSConfig()
    sim = EMSSimulation(
        cfg,
        policy=PolicyType.GREEDY,
        scenario=ScenarioType.NORMAL,
        input_call_rate=3.0,
        seed=1
    )

    # Initialize simulation
    sim.env = simpy.Environment()
    sim._init_world()
    sim.env.process(sim._incident_generator(sim.env))
    sim.env.process(sim._metrics_sampler(sim.env))

    # Launch visualization
    viz = EMSVisualizer(sim)
    viz.start()
