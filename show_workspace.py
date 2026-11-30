#!/usr/bin/env python3
"""Load the pouring station in Meshcat and leave it up for recording.

Uses the same HardwareStation scene as visualize_station.py: iiwa, Schunk
gripper, table, source holder, source vessel, and receiving beaker.
"""
import time
from pathlib import Path

import numpy as np

import visualize_station as station
from pydrake.all import DiagramBuilder, Meshcat, RigidTransform, Simulator
from manipulation.station import LoadScenario, MakeHardwareStation


OUT = Path(__file__).resolve().parent / "bc_videos"
VESSEL = "erlenmeyer"
SOURCE_X = 0.48
SOURCE_Y = -0.05


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meshcat = Meshcat()
    builder = DiagramBuilder()
    scenario = LoadScenario(data=station.scenario_text(VESSEL, SOURCE_X, SOURCE_Y))
    hardware = builder.AddSystem(MakeHardwareStation(
        scenario, meshcat=meshcat, package_xmls=[str(station.PACKAGE_XML)]))
    diagram = builder.Build()
    simulator = Simulator(diagram)
    context = simulator.get_mutable_context()
    plant = hardware.GetSubsystemByName("plant")
    plant_context = plant.GetMyContextFromRoot(context)
    vessel = plant.GetBodyByName("body", plant.GetModelInstanceByName(VESSEL))
    plant.SetFreeBodyPose(
        plant_context, vessel, RigidTransform([SOURCE_X, SOURCE_Y, station.HOLDER_TOP]))
    wsg = plant.GetModelInstanceByName("wsg")
    plant.SetPositions(plant_context, wsg, np.array([-0.04, 0.04]))
    station_context = hardware.GetMyContextFromRoot(context)
    q_home = plant.GetPositions(plant_context, plant.GetModelInstanceByName("iiwa")).copy()
    hardware.GetInputPort("iiwa.position").FixValue(station_context, q_home)
    hardware.GetInputPort("iiwa.torque").FixValue(station_context, np.zeros(7))
    hardware.GetInputPort("wsg.position").FixValue(station_context, [0.08])
    simulator.set_target_realtime_rate(0.0)
    simulator.Initialize()
    simulator.AdvanceTo(0.2)
    diagram.ForcedPublish(context)

    url = meshcat.web_url()
    (OUT / "meshcat_url.txt").write_text(url + "\n")
    html_path = OUT / "workspace_meshcat.html"
    html_path.write_text(meshcat.StaticHtml())
    print("MESH_URL", url, flush=True)
    print("HTML", html_path, flush=True)

    # Hold a three-quarter view, then orbit once the browser is capturing.
    target = np.array([0.55, 0.0, 0.32])
    start = OUT / "start_orbit"
    start.unlink(missing_ok=True)
    meshcat.SetCameraPose(target + np.array([0.78, -0.55, 0.48]), target)
    print("SCENE_READY", flush=True)
    while not start.exists():
        time.sleep(0.1)
    steps = 48
    for step in range(steps):
        angle = -0.7 + 2 * np.pi * step / steps
        camera = target + np.array([0.82 * np.cos(angle), 0.82 * np.sin(angle), 0.46])
        meshcat.SetCameraPose(camera, target)
        time.sleep(0.18)
    print("ORBIT_DONE", flush=True)
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
