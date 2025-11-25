"""
EMS Visual Simulation (Updated for Node Failures)
-------------------------------------------------
✔ Compatible with revised ems_sim.py
✔ Node failure scenario visually obvious
✔ Dispatch policies: GREEDY, PENALTY, ADAPTIVE
✔ Real-time adjustable via slider
"""

from __future__ import annotations
import simpy
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import random

from matplotlib.widgets import Slider, RadioButtons, Button

from ems_sim import (
    EMSConfig,
    EMSSimulation,
    PolicyType,
    ScenarioType,
    AmbulanceState,
)


class EMSVisualizer:
    def __init__(self, sim: EMSSimulation, fps=30):
        self.sim = sim
        self.cfg = sim.config

        self.base_seconds_per_frame = 10.0 / fps
        self.speed_multiplier = 1.0
        self.SIM_SECONDS_PER_FRAME = self.base_seconds_per_frame * self.speed_multiplier

        self.fig, self.ax = plt.subplots(figsize=(6,6))
        self.fig.subplots_adjust(bottom=0.25, right=0.8)
        self.ax.set_xlim(-1, self.cfg.grid_size)
        self.ax.set_ylim(-1, self.cfg.grid_size)
        self.ax.set_xticks(np.arange(0, self.cfg.grid_size, 1))
        self.ax.set_yticks(np.arange(0, self.cfg.grid_size, 1))
        self.ax.grid(True)

        self.amb_scatter = None
        self.call_scatter = None
        self.node_scatter = None
        self.failed_node_markers = []

        self.hospital_marker = self.ax.scatter(
            [self.cfg.hospital_x],
            [self.cfg.hospital_y],
            c="red",
            marker=r"$+$",
            s=250,
            edgecolors="red",
            linewidths=2.0,
            zorder=5
        )

        self.text_time = self.ax.text(0, -0.5, "", fontsize=10)
        self.text_stats = self.ax.text(0, -1.0, "", fontsize=10)

        self.fps = fps
        self.policy_options = list(PolicyType)
        self.policy_labels = [p.name.title() for p in self.policy_options]
        self.label_to_policy = dict(zip(self.policy_labels, self.policy_options))

        self.ani = None
        self._init_controls()
        self._init_sim_processes()

    def _init_sim_processes(self):
        self.sim.env = simpy.Environment()
        self.sim._init_world()
        self.sim.env.process(self.sim._incident_generator(self.sim.env))
        self.sim.env.process(self.sim._metrics_sampler(self.sim.env))

    def _init_controls(self):
        speed_ax = self.fig.add_axes([0.15, 0.08, 0.55, 0.03])
        self.speed_slider = Slider(
            speed_ax,
            "Speed (x)",
            valmin=0.25,
            valmax=4.0,
            valinit=self.speed_multiplier,
            valstep=0.05,
        )
        self.speed_slider.on_changed(self._on_speed_change)

        seed_btn_ax = self.fig.add_axes([0.75, 0.08, 0.1, 0.04])
        self.seed_button = Button(seed_btn_ax, "New Seed")
        self.seed_button.on_clicked(self._on_seed_button)

        policy_ax = self.fig.add_axes([0.8, 0.35, 0.18, 0.5])
        self.policy_radio = RadioButtons(
            policy_ax,
            self.policy_labels,
            active=self.policy_options.index(self.sim.policy),
        )
        self.policy_radio.on_clicked(self._on_policy_change)

    def _on_speed_change(self, multiplier):
        self.speed_multiplier = multiplier
        self.SIM_SECONDS_PER_FRAME = self.base_seconds_per_frame * self.speed_multiplier

    def _on_policy_change(self, label):
        new_policy = self.label_to_policy[label]
        self._reset_sim(new_policy)

    def _on_seed_button(self, _event):
        new_seed = random.randint(1, 1_000_000)
        self._reset_sim(self.sim.policy, new_seed=new_seed)

    def _reset_sim(self, new_policy: PolicyType, new_seed: int | None = None):
        scenario = self.sim.scenario
        call_rate = self.sim.input_call_rate
        seed = new_seed if new_seed is not None else getattr(self.sim, "seed", 1)
        self.sim = EMSSimulation(
            self.cfg,
            policy=new_policy,
            scenario=scenario,
            input_call_rate=call_rate,
            seed=seed
        )
        self._init_sim_processes()
        self.amb_scatter = None
        self.call_scatter = None
        self.node_scatter = None
        self.failed_node_markers.clear()
        self.text_time.set_text("")
        self.text_stats.set_text("")

    # ------------------- DRAWING -------------------
    def draw_nodes(self):
        xs, ys, colors = [], [], []
        for nid, node in self.sim.nodes.items():
            x, y = self.sim.node_coords[nid]
            xs.append(x)
            ys.append(y)
            colors.append("purple" if node.active else "red")
        if self.node_scatter is None:
            self.node_scatter = self.ax.scatter(
                xs, ys, c=colors, marker="s", s=140,
                edgecolors="black", linewidths=1.2, zorder=4,
                label="Dispatch Node"
            )
        else:
            self.node_scatter.set_offsets(np.c_[xs, ys])
            self.node_scatter.set_color(colors)

        # Add X marker for failed nodes
        for m in self.failed_node_markers:
            m.remove()
        self.failed_node_markers.clear()
        for nid, node in self.sim.nodes.items():
            if not node.active:
                x, y = self.sim.node_coords[nid]
                marker = self.ax.text(x, y, "X", color="black", fontsize=14,
                                      ha="center", va="center", fontweight="bold", zorder=6)
                self.failed_node_markers.append(marker)

    def draw_ambulances(self):
        xs, ys, colors = [], [], []
        for amb in self.sim.ambulances.values():
            xs.append(amb.x)
            ys.append(amb.y)
            if amb.state == AmbulanceState.TO_HOSPITAL:
                colors.append("red")
            elif amb.state == AmbulanceState.TO_INCIDENT:
                colors.append("orange")
            elif amb.state == AmbulanceState.RETURNING:
                colors.append("blue")
            else:
                colors.append("green")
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
            if xs:
                self.call_scatter.set_offsets(np.c_[xs, ys])
            else:
                self.call_scatter.set_offsets(np.empty((0,2)))

    # ------------------- UPDATE TEXT -------------------
    def update_text(self):
        t = self.sim.env.now
        busy = sum(1 for a in self.sim.ambulances.values() if a.state != AmbulanceState.IDLE)
        total = len(self.sim.ambulances)
        backlog = sum(len(n.call_queue) for n in self.sim.nodes.values())
        util = (busy / total * 100) if total else 0
        failed_nodes = [nid for nid, node in self.sim.nodes.items() if not node.active]
        failed_str = ", ".join(map(str, failed_nodes)) if failed_nodes else "-"
        self.text_time.set_text(f"Sim Time: {t:.1f}s")
        self.text_stats.set_text(
            f"Busy {busy}/{total}   Util={util:.1f}%   Backlog={backlog}   "
            f"Served={self.sim.calls_served}   Policy={self.sim.policy.name.title()}   "
            f"FailedNode(s)={failed_str}   Seed={getattr(self.sim, 'seed', 'n/a')}"
        )

    # ------------------- ANIMATION -------------------
    def animate(self, frame):
        if self.sim.env.now >= self.cfg.T_max:
            return []
        next_time = self.sim.env.now + self.SIM_SECONDS_PER_FRAME
        self.sim.env.run(until=next_time)
        self.draw_nodes()
        self.draw_ambulances()
        self.draw_calls()
        self.update_text()
        return []

    def start(self):
        self.draw_nodes()
        self.ani = FuncAnimation(
            self.fig,
            self.animate,
            interval=1000 / self.fps,
            cache_frame_data=False
        )
        plt.show()


if __name__ == "__main__":
    cfg = EMSConfig()
    sim = EMSSimulation(
        cfg,
        policy=PolicyType.ADAPTIVE,
        scenario=ScenarioType.NODE_FAILURE,
        input_call_rate=3.0,
        seed=1
    )

    viz = EMSVisualizer(sim)
    viz.start()
