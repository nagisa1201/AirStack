#!/usr/bin/env python
import carb
from isaacsim import SimulationApp

import os

# Observation-window optimization only; camera/lidar render products stay enabled.
_raven_headless = os.environ.get("RAVEN_HEADLESS", "0") == "1"
simulation_app = SimulationApp({
    "headless": _raven_headless,
    # Explicit physical GPU placement; leave simulation/sensor parameters intact.
    "active_gpu": int(os.environ["RAVEN_SIM_GPU"]) if os.environ.get("RAVEN_SIM_GPU") else None,
    # CUDA_VISIBLE_DEVICES maps the selected physical GPU to CUDA device 0.
    "physics_gpu": 0 if os.environ.get("CUDA_VISIBLE_DEVICES") else int(os.environ.get("RAVEN_SIM_GPU", "0")),
    # One vehicle: avoid waking physics workers for each 250 Hz step.
    "extra_args": ["--/persistent/physics/numThreads=0"],
    "disable_viewport_updates": _raven_headless,
    # Avoid multi-GPU coordination; Kit selects the GPU that can present on DISPLAY.
    "multi_gpu": os.environ.get("RAVEN_SIM_MULTI_GPU", "0") == "1",
})

# Load Pegasus dependencies before importing its Python modules.
from isaacsim.core.utils.extensions import enable_extension
enable_extension("pegasus.simulator")
print(f"[Render] headless={_raven_headless}, disable_viewport_updates={_raven_headless}", flush=True)

import sys
import time

import omni.kit.app
import omni.timeline
import omni.usd
import omni.client

from isaacsim.core.api.world import World

from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface
from pegasus.simulator.ogn.api.spawn_multirotor import spawn_px4_multirotor_node
from pegasus.simulator.ogn.api.spawn_zed_camera import add_zed_stereo_camera_subgraph
from pegasus.simulator.ogn.api.spawn_ouster_lidar import add_ouster_lidar_subgraph

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
import scene_prep
from scene_prep import (
    scale_stage_prim, add_colliders, add_dome_light, get_stage_meters_per_unit,
    reference_root_prims_under_world, dedupe_physics_scenes,
    add_orthographic_camera, add_overhead_camera_publisher,
)

# --------------------- CONFIGURATION ---------------------
ENV_URL = os.path.expanduser("~/AirStack/scenes/RetroNeighborhood/RetroNeighborhood_Export.usd")

DRONE_X  = float(os.environ.get('DRONE_X')  or '0.0')
DRONE_Y  = float(os.environ.get('DRONE_Y')  or '0.0')
DRONE_Z  = float(os.environ.get('DRONE_Z')  or '0.07')
DRONE_QX = float(os.environ.get('DRONE_QX') or '0.0')
DRONE_QY = float(os.environ.get('DRONE_QY') or '0.0')
DRONE_QZ = float(os.environ.get('DRONE_QZ') or '0.0')
DRONE_QW = float(os.environ.get('DRONE_QW') or '1.0')

DRONE_USD = "~/.local/share/ov/data/documents/Kit/shared/exts/pegasus.simulator/pegasus/simulator/assets/Robots/Iris/iris.usd"
# ---------------------------------------------------------


ext_manager = omni.kit.app.get_app().get_extension_manager()
for ext in [
    "omni.graph.core",
    "omni.graph.action",
    "omni.graph.action_nodes",
    "isaacsim.core.nodes",
    "omni.graph.ui",
    "omni.graph.visualization.nodes",
    "omni.graph.scriptnode",
    "omni.graph.window.action",
    "omni.graph.window.generic",
    "omni.graph.ui_nodes",
    "pegasus.simulator",
]:
    if not ext_manager.is_extension_enabled(ext):
        try:
            ext_manager.set_extension_enabled_immediate(ext, True)
        except Exception:
            ext_manager.set_extension_enabled(ext, True)


def wait_for_stage(stage, timeout_s: float = 10.0):
    for _ in range(int(timeout_s / 0.1)):
        omni.kit.app.get_app().update()
        world_prim = stage.GetPrimAtPath("/World")
        if world_prim.IsValid():
            non_physics = [c for c in world_prim.GetChildren() if c.GetName() != "PhysicsScene"]
            if non_physics:
                return True
        time.sleep(0.1)
    return False


class PegasusApp:

    def __init__(self):
        self.timeline = omni.timeline.get_timeline_interface()

        omni.client.initialize()

        self.pg = PegasusInterface()
        self.pg._world = World(**self.pg._world_settings)
        self.world = self.pg.world
        # Physics state is read through tensors; render transforms use Fabric.
        self.world.get_physics_context().enable_fabric(True)

        self.timeline.stop()

        self.pg.load_environment(ENV_URL)

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("Stage failed to load")

        if not wait_for_stage(stage):
            carb.log_warn("Stage load timed out — continuing anyway.")
        
        dedupe_physics_scenes(stage)
        reference_root_prims_under_world(stage, ENV_URL)

        stage_prim = stage.GetPrimAtPath("/World/stage")
        if stage_prim.IsValid():
            add_colliders(stage_prim)
            for _ in range(10):
                omni.kit.app.get_app().update()
        else:
            carb.log_warn("/World/stage not found — skipping scale and collision.")

        graph_handle = spawn_px4_multirotor_node(
            pegasus_node_name="PX4Multirotor",
            drone_prim="/World/base_link",
            robot_name="robot_1",
            vehicle_id=1,
            domain_id=1,
            usd_file=DRONE_USD,
            init_pos=[DRONE_X, DRONE_Y, DRONE_Z],
            init_orient=[DRONE_QX, DRONE_QY, DRONE_QZ, DRONE_QW],
        )

        add_zed_stereo_camera_subgraph(
            parent_graph_handle=graph_handle,
            drone_prim="/World/base_link",
            robot_name="robot_1",
            camera_name="ZEDCamera",
            camera_offset=[0.2, 0.0, -0.05],
            camera_rotation_offset=[0.0, 0.0, 0.0],
        )

        add_ouster_lidar_subgraph(
            parent_graph_handle=graph_handle,
            drone_prim="/World/base_link",
            robot_name="robot_1",
            lidar_name="OS1_REV6_128_10hz___512_resolution",
            lidar_offset=[0.0, 0.0, 0.025],
            lidar_rotation_offset=[0.0, 0.0, 0.0],
            lidar_min_range=3.5,
        )

        for _ in range(30):
            omni.kit.app.get_app().update()

        self.world.reset()

        self.play_on_start = os.environ.get("PLAY_SIM_ON_START", "true").lower() == "true"
        self.stop_sim = False

    def run(self):
        if self.play_on_start:
            self.timeline.play()
        else:
            self.timeline.stop()

        while simulation_app.is_running() and not self.stop_sim:
            try:
                self.world.step(render=True)
            except Exception as e:
                carb.log_error(f"Error during simulation step: {e}")
                break

        carb.log_warn("Closing simulation.")
        self.timeline.stop()
        simulation_app.close()


def main():
    pg_app = PegasusApp()

    # Lower only the observation viewport resolution; keep sensor rendering unchanged.
    from omni.kit.viewport.utility import get_active_viewport

    viewport = get_active_viewport()
    if viewport is not None:
        viewport.fill_frame = False
        viewport.resolution = (960, 540)
        print(f"[Viewport] resolution={viewport.resolution}", flush=True)
    else:
        carb.log_warn("No active observation viewport; resolution override skipped.")

    pg_app.run()


if __name__ == "__main__":
    main()
