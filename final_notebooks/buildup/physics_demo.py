import math
import time
from typing import NamedTuple

import numpy as np
import pybullet as p
import torch
from matplotlib import pyplot as plt

from final_notebooks.buildup.models.my_notebook_res_net_simple_physics_head import make_fast_predictor
from final_notebooks.buildup.scene_creator import create_scene
from parameters import SceneParameters

model = make_fast_predictor()

ckpt = torch.load(
    "final_notebooks/buildup/models/my_notebook res_net_simple_physics_head_mae.pth",
    weights_only=True,
    map_location=torch.device("cpu"),
)
state_dict = ckpt.get("model_state_dict", ckpt)
state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}

target = getattr(model, "_orig_mod", model)  # make_fast_predictor() returns a torch.compile'd model
target.load_state_dict(state_dict)
model.eval()


MAX_FRAMES = 2000

REST_LINEAR_DAMPING = 10.0  # N·s/m  — opposes linear velocity while in contact
REST_ANGULAR_DAMPING = 1.2  # N·m·s/rad — opposes angular velocity while in contact
FORCE_CLAMPING_START = 9.9
TORQUE_CLAMPING_START = 0.1


class Vector(NamedTuple):
    x: float
    y:float
    z: float

positions:list[Vector] = []


def plot_points(positions):
    fig = plt.figure()
    plt.xlabel('Width')
    plt.ylabel('Height')
    ax = fig.gca()
    z_positions = [pos.z for pos in positions]
    ax.plot(z_positions)
    plt.grid()
    plt.show()

def _disable_default_contact_response(body_id):
    """
    Make PyBullet's built-in contact solver effectively a no-op for this body,
    so our custom spring force is the only normal response.
    """
    for link in range(-1, p.getNumJoints(body_id)):
        p.changeDynamics(
            body_id, link,
            restitution=0.0,
            lateralFriction=0.0,
            contactStiffness=1e-9,
            contactDamping=1e-9,
        )


def main():
    physics_client = p.connect(p.GUI)
    connection_type = p.getConnectionInfo(physics_client)['connectionMethod']

    p.setTimeStep(1.0 / 240.0)
    p.setPhysicsEngineParameter(numSolverIterations=150)

    log_id = p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, "collision_run_gt.mp4")

    plane_id, cube_id, timestep = create_scene(p, True, SceneParameters(random_rotation=True))

    _disable_default_contact_response(cube_id)
    _disable_default_contact_response(plane_id)

    p.resetBaseVelocity(cube_id, linearVelocity=[0, 0, 0], angularVelocity=[0, 0, 0])
    initial_orientation = p.getQuaternionFromEuler([math.pi/2, 0, 0])
    p.resetBasePositionAndOrientation(
        cube_id,
        p.getBasePositionAndOrientation(cube_id)[0],
        initial_orientation,
    )

    frame = 0
    while frame < MAX_FRAMES:
        current_linear_vel, current_angular_vel = p.getBaseVelocity(cube_id)

        p.stepSimulation()

        pos, rot = p.getBasePositionAndOrientation(cube_id)
        rot_euler = p.getEulerFromQuaternion(rot)
        roll, pitch, yaw = rot_euler
        positions.append(Vector(pos[0], pos[1], pos[2]))
        feats = torch.tensor([
            current_linear_vel[0], current_linear_vel[1], current_linear_vel[2],
            current_angular_vel[0], current_angular_vel[1], current_angular_vel[2],
            pos[2],
            np.sin(roll), np.cos(roll),
            np.sin(pitch), np.cos(pitch),
            np.sin(yaw), np.cos(yaw),
        ], dtype=torch.float32, device="cpu").unsqueeze(dim=0)
        output = model(feats)
        is_collision = (torch.sigmoid(output["collision_logit"])[0]).item()
        if is_collision > 0.5:
            force = (output["force"].squeeze(0))
            torque = (output["torque"].squeeze(0))

            print(f"force: {force.tolist()}, torque: {torque.tolist()}")

            p.applyExternalForce(cube_id, -1, force.tolist(), [pos[0], pos[1], pos[2]], p.WORLD_FRAME)
            p.applyExternalTorque(cube_id, -1, torqueObj=torque.tolist(), flags=p.WORLD_FRAME)

        frame += 1
        if connection_type == p.GUI:
            time.sleep(timestep)

    p.stopStateLogging(log_id)
    p.disconnect()

    plot_points(positions)

if __name__ == "__main__":
    main()
