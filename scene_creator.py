import math
import random
from typing import Any

import numpy as np
import pybullet_data

from parameters import SceneParameters
from utils import get_global_vertex_positions

SPAWN_GAP = 0.01  # gap between bunny and suzanne's exact mesh at spawn (m)
_suzanne_hull_probe = None  # set by create_scene


def create_scene(p, should_use_gravity: bool = False, parameters:SceneParameters = SceneParameters()) -> Any:
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    # No gravity
    p.setGravity(0, 0, 0)

    # Load plane
    plane_id = p.loadURDF(
        "/home/niklas/Documents/privat/repositories/py_bullet/blender_models/spot.urdf",
        basePosition=[0, 0, 0],
        baseOrientation=random_quaternion()
    )
    # Body-less copy of suzanne's convex hulls, only used for fast closest-point
    # queries when placing the bunny (see random_rotation_and_position).
    global _suzanne_hull_probe
    _suzanne_hull_probe = p.createCollisionShape(
        p.GEOM_MESH,
        fileName="/home/niklas/Documents/privat/repositories/py_bullet/blender_models/spot_collision.obj")


    # Make the plane bouncy
    p.changeDynamics(plane_id, -1, restitution=0.5)


    #cube_id = p.createMultiBody(
    #    baseMass=1.0,
    #    baseCollisionShapeIndex=col_id,
    #    baseVisualShapeIndex=vis_id,
    #    basePosition=[0, 0, 0.5],
    #    baseOrientation=random_quaternion()
    #)


    cube_id = p.loadURDF(
        "/home/niklas/Documents/privat/repositories/py_bullet/blender_models/bunny.urdf",
        basePosition=[0, 0, 2],
        baseOrientation=random_quaternion()
    )

    random_rotation_and_position(cube_id, plane_id, p, parameters)

    spawn_point, _ = p.getBasePositionAndOrientation(cube_id)
    sphere_radius = parameters.spawn_radius

    # Make cube bouncy
    p.changeDynamics(cube_id, -1, restitution=0)
    p.changeDynamics(plane_id, -1, mass=0)

    # **DISABLE COLLISION RESPONSE but KEEP COLLISION DETECTION**
    p.setCollisionFilterPair(plane_id, cube_id, -1, -1, enableCollision=1)
    # Set contact processing to only report contacts, not resolve them
    p.changeDynamics(plane_id, -1, contactProcessingThreshold=0)
    p.changeDynamics(cube_id, -1, contactProcessingThreshold=0)

    # Make both objects have zero contact stiffness and damping
    p.changeDynamics(plane_id, -1, contactStiffness=0, contactDamping=0)
    p.changeDynamics(cube_id, -1, contactStiffness=0, contactDamping=0)

    # Give initial downward velocity (since gravity is off)
    p.resetBaseVelocity(cube_id,
                        linearVelocity=normalized(-np.array(spawn_point))
                        * random.uniform(parameters.velocity_range[0],parameters.velocity_range[1]) ,
                        angularVelocity=random_angular_velocity())


    timestep = 1.0 / 240
    p.setTimeStep(timestep)
    return plane_id, cube_id, timestep


def reset_scene(p, cube_id,  plane_id, should_use_gravity: bool, parameters: SceneParameters):
    if should_use_gravity:
        p.setGravity(0, 0, -9.81)
    else:
        p.setGravity(0, 0, 0)

    # New collider orientation every run (create_scene only sets it once).
    # Must happen before the cube is placed next to it.
    collider_pos, _ = p.getBasePositionAndOrientation(plane_id)
    p.resetBasePositionAndOrientation(plane_id, collider_pos, random_quaternion())

    random_rotation_and_position(cube_id, plane_id, p, parameters)

    spawn_point, _ = p.getBasePositionAndOrientation(cube_id)
    sphere_radius = parameters.spawn_radius

    p.resetBaseVelocity(cube_id,
                        linearVelocity=normalized(-np.array(spawn_point))
                        * random.uniform(parameters.velocity_range[0],parameters.velocity_range[1]) ,
                        angularVelocity=random_angular_velocity())


def normalized(v):
    normalized_v = v / np.sqrt(np.sum(v**2))
    return normalized_v

def random_rotation_and_position(cube_id, plane_id, p, parameters:SceneParameters):
    sphere_radius = parameters.spawn_radius
    spawn_angles = parameters.spawn_angles
    theta = spawn_angles.theta * (math.pi / 180)
    phi = spawn_angles.phi * (math.pi / 180)
    x = sphere_radius * math.sin(phi) * math.cos(theta)
    y = sphere_radius * math.sin(phi) * math.sin(theta)
    z = sphere_radius * math.cos(phi)
    spawn_point = np.array([x,y,z])
        
    pos, rot = p.getBasePositionAndOrientation(cube_id)
    p.resetBasePositionAndOrientation(cube_id, [x,y,z], rot)
    pos, rot = p.getBasePositionAndOrientation(cube_id)
    
    if parameters.random_rotation:
        rot = rot
    else:
        rot =  p.getQuaternionFromEuler([math.radians(parameters.rotation_parts[0] / parameters.rotation_fidelity * 360. + parameters.offset ),
                                        math.radians(parameters.rotation_parts[1] / parameters.rotation_fidelity * 360. + parameters.offset ),
                                        math.radians(parameters.rotation_parts[2] / parameters.rotation_fidelity * 360. + parameters.offset)])
    p.resetBasePositionAndOrientation(cube_id, pos, rot)
    _move_to_gap(p, cube_id, _closest_point_on_hulls(p, cube_id, plane_id), SPAWN_GAP)


def _closest_point_on_hulls(p, cube_id, plane_id):
    plane_pos, plane_rot = p.getBasePositionAndOrientation(plane_id)
    pts = p.getClosestPoints(bodyA=cube_id, bodyB=-1, distance=10,
                             collisionShapeB=_suzanne_hull_probe,
                             collisionShapePositionB=plane_pos,
                             collisionShapeOrientationB=plane_rot)
    val = min(pts, key=lambda c: c[8])
    return val


def _move_to_gap(p, cube_id, nearest, gap):
    pos, rot = p.getBasePositionAndOrientation(cube_id)
    dist = np.array(nearest[6]) - np.array(nearest[5])
    p.resetBasePositionAndOrientation(cube_id, np.array(pos) + dist - normalized(dist) * gap, rot)


def get_min_z(global_vertex_positions):
    z = 999
    for vertex in global_vertex_positions:
        z = min(z, vertex[2])
    return z

def random_angular_velocity(strength=5.0):
    return [
        (random.random() * 2 - 1) * strength,
        (random.random() * 2 - 1) * strength,
        (random.random() * 2 - 1) * strength,
    ]


def random_quaternion():
    # Uniform random quaternion
    u1 = random.random()
    u2 = random.random()
    u3 = random.random()

    q = [
        math.sqrt(1 - u1) * math.sin(2 * math.pi * u2),
        math.sqrt(1 - u1) * math.cos(2 * math.pi * u2),
        math.sqrt(u1)     * math.sin(2 * math.pi * u3),
        math.sqrt(u1)     * math.cos(2 * math.pi * u3),
    ]
    return q
