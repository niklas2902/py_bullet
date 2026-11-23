import math
import time
from typing import NamedTuple

import pybullet as p
import numpy as np
import torch
from matplotlib import pyplot as plt

from final_notebooks.buildup.models.my_notebook_res_net_simple_contact_points_and_forces import make_fast_predictor
from final_notebooks.buildup.own_physics import _contact_point_velocity, calculate_force
from final_notebooks.buildup.scene_creator import create_scene
from parameters import SceneParameters
model = make_fast_predictor()

ckpt = torch.load(
    "final_notebooks/buildup/models/my_notebook_res_net_simple_contact_points_and_forces.pth",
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

def apply_impulse_predictor(cube_id, current_linear_vel, current_angular_vel, contact_points):
    """
    Net-force / net-torque application: sum all contact contributions, then make
    a single applyExternalForce + applyExternalTorque call.
    """
    cube_pos, _ = p.getBasePositionAndOrientation(cube_id)
    cube_pos = np.array(cube_pos)

    n_contacts = len(contact_points)
    if n_contacts == 0:
        return

    net_force = np.zeros(3)
    net_torque = np.zeros(3)

    for cp in contact_points:
        pen = cp[8]
        normal = cp[7]
        contact_pos_world = np.array(cp[5])

        v_contact = _contact_point_velocity(
            cube_id, contact_pos_world, current_linear_vel, current_angular_vel
        )

        force_vector = np.asarray(calculate_force(normal, pen, cube_id, v_contact.tolist()))
        force_vector = force_vector / n_contacts

        net_force += force_vector
        r = contact_pos_world - cube_pos
        net_torque += np.cross(r, force_vector)
    print(np.linalg.norm(net_force))
    #if(np.linalg.norm(net_force) < FORCE_CLAMPING_START):
    #    net_force  += -REST_LINEAR_DAMPING  * np.array(current_linear_vel)
    
    #if(np.linalg.norm(net_torque) < TORQUE_CLAMPING_START):
    #    net_torque += -REST_ANGULAR_DAMPING * np.array(current_angular_vel)

    p.applyExternalForce(cube_id, -1, net_force.tolist(), cube_pos.tolist(), p.WORLD_FRAME)
    p.applyExternalTorque(cube_id, -1, net_torque.tolist(), p.WORLD_FRAME)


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
    initial_orientation = p.getQuaternionFromEuler([math.pi / 3, 0, 0.0])
    p.resetBasePositionAndOrientation(
        cube_id,
        p.getBasePositionAndOrientation(cube_id)[0],
        initial_orientation,
    )

    frame = 0
    while frame < MAX_FRAMES:
        p.stepSimulation()

        current_linear_vel, current_angular_vel = p.getBaseVelocity(cube_id)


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
        #print(feats.shape)
        output = model(feats)
        num_contact_points = torch.clamp(torch.round(output["num_contact_points"]),0,4).int()
        for point_index in range(1, num_contact_points+1):
            point = output[f"contact_point{point_index}"][0] + torch.tensor([0,0, pos[2]])
            force = output[f"force{point_index}"][0]
            p.applyExternalForce(cube_id, -1, [force[0], force[1], force[2]], [point[0], point[1], point[2]], p.WORLD_FRAME)

        frame += 1
        if connection_type == p.GUI:
            time.sleep(timestep)

    p.stopStateLogging(log_id)
    p.disconnect()

    plot_points(positions)

if __name__ == "__main__":
    main()
