# SPDX-License-Identifier: Apache-2.0
"""Render a cloth-only pattern/front/side/back contact sheet from a build."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import bpy
import numpy as np
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from designblender.core import document


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('sample',type=Path)
    parser.add_argument('--placed',action='store_true')
    parser.add_argument('--progress',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    base=args.sample
    g=document.loads(base.with_suffix('.garment.json').read_text())
    cloth=np.load(base.with_suffix('.placed.npz' if args.placed else '.progress.npz' if args.progress else '.drape.npz'))
    positions,triangles=cloth['positions'],cloth['triangles']
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.engine='BLENDER_WORKBENCH'
    scene.display.shading.light='STUDIO'
    scene.display.shading.studiolight_rotate_z=.4
    scene.display.shading.color_type='MATERIAL'
    scene.display.shading.show_shadows=True
    scene.display.shading.show_cavity=True
    scene.display.shading.cavity_type='BOTH'
    scene.display.shading.show_specular_highlight=False
    scene.display.shading.background_type='WORLD'
    scene.world=bpy.data.worlds.new('Background')
    scene.world.color=(.055,.065,.08)
    scene.view_settings.view_transform='Standard'
    scene.render.resolution_x=1600; scene.render.resolution_y=520
    scene.render.resolution_percentage=100
    mats=[]
    for fabric in g.fabrics:
        mat=bpy.data.materials.new(fabric.name)
        # Lift very dark fabrics enough to see folds in a small picture.
        mat.diffuse_color=(*(max(.25,float(v)) for v in fabric.color),1)
        mats.append(mat)
    flat=cloth['rest'].copy()
    for i,p in enumerate(g.pieces):
        own=cloth['vertex_piece']==i
        flat[own]+=p.layout.position
    flat=np.column_stack((flat[:,0],np.zeros(len(flat)),flat[:,1]))
    rotations=[None,np.eye(3),np.array([[0,1,0],[-1,0,0],[0,0,1]]),np.diag((-1,-1,1))]
    for i,(label,rotation) in enumerate(zip(('FLAT PATTERN','FRONT','SIDE','BACK'),rotations)):
        points=flat.copy() if rotation is None else positions@rotation.T
        low,high=points.min(0),points.max(0)
        points-=(low+high)/2
        points*=min(1.02/max(high[2]-low[2],1e-9),.98/max(high[0]-low[0],1e-9))
        points[:,0]+=(i-1.5)*1.15
        data=bpy.data.meshes.new(label)
        data.from_pydata(points.tolist(),[],triangles.tolist())
        data.update()
        obj=bpy.data.objects.new(label,data)
        scene.collection.objects.link(obj)
        for mat in mats: data.materials.append(mat)
        for p in data.polygons: p.use_smooth=rotation is not None
        text=bpy.data.curves.new(label,'FONT')
        text.body=label; text.align_x='CENTER'; text.size=.06
        text_obj=bpy.data.objects.new(label+' label',text)
        scene.collection.objects.link(text_obj)
        text_obj.location=((i-1.5)*1.15,-.5,-.64)
        text_obj.rotation_euler=(np.pi/2,0,0)
    camera_data=bpy.data.cameras.new('Camera')
    camera=bpy.data.objects.new('Camera',camera_data)
    scene.collection.objects.link(camera)
    camera.location=(0,-8,0)
    camera.rotation_euler=(Vector((0,0,0))-camera.location).to_track_quat('-Z','Y').to_euler()
    camera_data.type='ORTHO'; camera_data.ortho_scale=4.7
    scene.camera=camera
    path=args.output or base.with_suffix('.jpg')
    scene.render.image_settings.file_format='JPEG'; scene.render.image_settings.quality=88
    scene.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)

if __name__=='__main__':
    main()
