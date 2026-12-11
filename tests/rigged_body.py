# SPDX-License-Identifier: Apache-2.0
"""Evaluated Blender rigs for moving-body measurements."""
import numpy as np

from designblender import solver
from held_bands import skirt
from moving_body import cylinder, combine, ellipsoid, travel


def bending_body(distance=.04):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    collider = cylinder()
    mesh = bpy.data.meshes.new('Smooth body')
    mesh.from_pydata(collider.positions, [], collider.triangles)
    obj = bpy.data.objects.new('Running body', mesh)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.armature_add(enter_editmode=True)
    rig = bpy.context.object
    lower = rig.data.edit_bones[0]
    lower.name, lower.head, lower.tail = 'Lower', (0, 0, 0), (0, 0, .75)
    upper = rig.data.edit_bones.new('Upper')
    upper.head, upper.tail, upper.parent = (0, 0, .75), (0, 0, 1.5), lower
    bpy.ops.object.mode_set(mode='OBJECT')
    for name, reverse in (('Lower', True), ('Upper', False)):
        group = obj.vertex_groups.new(name=name)
        for i, p in enumerate(collider.positions):
            w = np.clip((p[2]-.45)/.6, 0, 1)
            w = w*w*(3-2*w)
            group.add([i], float(1-w if reverse else w), 'REPLACE')
    obj.modifiers.new('Smooth weights', 'ARMATURE').object = rig
    bpy.context.view_layer.update()
    # Keep this generated test mesh's vertex order when evaluating the rig.
    def evaluated():
        target = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = target.to_mesh()
        try:
            points = np.array([v.co[:] for v in mesh.vertices])
            return solver.Body(points, collider.triangles)
        finally:
            target.to_mesh_clear()
    initial = evaluated()
    _, _, data, _ = skirt(distance=distance, height=.3, flare=.06, body=initial)
    def pose(t):
        upper = rig.pose.bones['Upper']
        upper.rotation_mode = 'XYZ'
        phase = min(1, max(0, t/.5))
        upper.rotation_euler.x = np.pi/2*phase*phase*(3-2*phase)
        bpy.context.view_layer.update()
        return [evaluated()]
    return data, [initial], pose


def running_body(distance=.04, fast=False):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shells = [ellipsoid((.145, .125, .23), (0, 0, 1.05))]
    shells += [ellipsoid((.058, .075, .46), (x, 0, .46)) for x in (-.09, .09)]
    collider = combine(shells)
    mesh = bpy.data.meshes.new('Running skin')
    mesh.from_pydata(collider.positions, [], collider.triangles)
    obj = bpy.data.objects.new('Running body', mesh)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.armature_add(enter_editmode=True)
    rig = bpy.context.object
    root = rig.data.edit_bones[0]
    root.name, root.head, root.tail = 'Pelvis', (0, 0, .92), (0, 0, 1.28)
    for name, x in (('Left', -.09), ('Right', .09)):
        thigh = rig.data.edit_bones.new(name+' thigh')
        thigh.head, thigh.tail, thigh.parent = (x, 0, .92), (x, 0, .46), root
        shin = rig.data.edit_bones.new(name+' shin')
        shin.head, shin.tail, shin.parent = thigh.tail, (x, 0, 0), thigh
    bpy.ops.object.mode_set(mode='OBJECT')
    names = ('Pelvis', 'Left thigh', 'Left shin', 'Right thigh', 'Right shin')
    groups = {name: obj.vertex_groups.new(name=name) for name in names}
    offset = 0
    for shell, side in zip(shells, ('Pelvis', 'Left', 'Right')):
        for i, point in enumerate(shell.positions):
            if side == 'Pelvis':
                groups['Pelvis'].add([offset+i], 1, 'REPLACE')
            else:
                weight = np.clip((point[2]-.32)/.28, 0, 1)
                weight = float(weight*weight*(3-2*weight))
                groups[side+' thigh'].add([offset+i], weight, 'REPLACE')
                groups[side+' shin'].add([offset+i], 1-weight, 'REPLACE')
        offset += len(shell.positions)
    obj.modifiers.new('Smooth knee weights', 'ARMATURE').object = rig
    bpy.context.view_layer.update()
    def evaluated():
        target = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = target.to_mesh()
        try:
            return solver.Body(np.array([v.co[:] for v in mesh.vertices]), collider.triangles)
        finally:
            target.to_mesh_clear()
    initial = evaluated()
    _, _, data, _ = skirt(distance=distance, height=.4, flare=.3, body=initial)
    def pose(t):
        start = min(1, t/.3)
        start = start*start*(3-2*start)
        for side, sign in (('Left', -1), ('Right', 1)):
            phase = (4 if fast else 3)*np.pi*t + (np.pi if sign < 0 else 0)
            thigh, shin = (rig.pose.bones[side+part] for part in (' thigh', ' shin'))
            thigh.rotation_mode = shin.rotation_mode = 'XYZ'
            thigh.rotation_euler.x = (.32 if fast else .17)*np.sin(phase)*start
            shin.rotation_euler.x = -(.45 if fast else .18)*max(0, np.sin(phase-np.pi/2))*start
        turn = min(1, t/1.5)
        rig.rotation_euler.z = 2*np.pi*turn*turn*(3-2*turn)
        rig.location.x = travel(t, 1.5)
        bpy.context.view_layer.update()
        return [evaluated()]
    return data, [initial], pose
