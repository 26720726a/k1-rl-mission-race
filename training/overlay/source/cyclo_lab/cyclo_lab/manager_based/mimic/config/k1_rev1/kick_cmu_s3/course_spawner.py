"""Spawner of one course part: a kinematic rigid body with several box / capsule colliders.

One body per env for the walls and one for the goal frame, so a reset moves each with a single pose write and
the contact sensors can tell them apart.
"""

from __future__ import annotations

from collections.abc import Callable

import isaaclab.sim as sim_utils
import isaacsim.core.utils.prims as prim_utils
from isaaclab.sim import schemas
from isaaclab.sim.utils import bind_physics_material, bind_visual_material, clone
from isaaclab.utils import configclass


@clone
def spawn_course_part(prim_path: str, cfg: CoursePartCfg, translation=None, orientation=None, **kwargs):
    if prim_utils.is_prim_path_valid(prim_path):
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")
    prim_utils.create_prim(prim_path, prim_type="Xform", translation=translation, orientation=orientation)
    physics_path = f"{prim_path}/physicsMaterial"
    cfg.physics_material.func(physics_path, cfg.physics_material)
    visual_path = f"{prim_path}/visualMaterial"
    cfg.visual_material.func(visual_path, cfg.visual_material)
    shapes = [(name, "Cube", centre, size, {"size": 1.0}) for name, centre, size in cfg.boxes]
    shapes += [
        (name, "Capsule", centre, None, {"radius": radius, "height": length, "axis": axis,
                                         "extent": _capsule_extent(radius, length, axis)})
        for name, centre, radius, length, axis in cfg.capsules
    ]
    for name, prim_type, centre, scale, attributes in shapes:
        path = f"{prim_path}/{name}"
        prim_utils.create_prim(path, prim_type, translation=centre, scale=scale, attributes=attributes)
        schemas.define_collision_properties(path, cfg.collision_props)
        bind_physics_material(path, physics_path)
        bind_visual_material(path, visual_path)
    if cfg.mass_props is not None:
        schemas.define_mass_properties(prim_path, cfg.mass_props)
    schemas.define_rigid_body_properties(prim_path, cfg.rigid_props)
    return prim_utils.get_prim_at_path(prim_path)


def _capsule_extent(radius: float, length: float, axis: str):
    half = [radius, radius, radius]
    half["XYZ".index(axis)] += length / 2
    return [[-h for h in half], half]


@configclass
class CoursePartCfg(sim_utils.RigidObjectSpawnerCfg):
    func: Callable = spawn_course_part
    boxes: list = []
    """(name, centre, size) in the body frame."""
    capsules: list = []
    """(name, centre, radius, cylinder length, axis) in the body frame."""
    physics_material: sim_utils.RigidBodyMaterialCfg = sim_utils.RigidBodyMaterialCfg()
    visual_material: sim_utils.PreviewSurfaceCfg = sim_utils.PreviewSurfaceCfg()
