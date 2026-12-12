# SPDX-License-Identifier: Apache-2.0
"""Run with Blender --background --python test-garments/build.py -- --help."""
import argparse
import hashlib
import math
from dataclasses import asdict
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import time
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import designblender
from designblender import solver
from designblender.blender import body, drape_record, hold_record, sansar_export, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import body_guides, checks, curves, document, editing, measure, meshing, placement, starters
from designblender.export import sansar, sansar_glb, sansar_v2_check
from designblender.solver.holds import DEFAULT_STIFFNESS
import recipes
import surface_distance
import hood_pose

STEP = 1 / 120
KINDS = tuple(recipes.FABRICS)


def welded_ids(mesh):
    parent = np.arange(len(mesh.rest))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for c in mesh.chains:
        for a,b in zip(c.a,c.b):
            a,b=find(a),find(b)
            parent[max(a,b)]=min(a,b)
    roots = np.array([find(i) for i in range(len(parent))])
    return np.unique(roots,return_inverse=True)[1]


def mesh_at_count(g, target=3400):
    g.particle_distance=.02
    for _ in range(6):
        mesh=meshing.build(g,cdt)
        count=int(welded_ids(mesh).max()+1)
        if 3000 <= count <= 3900:
            return mesh
        g.particle_distance=round(g.particle_distance*np.sqrt(count/target),7)
    if not 2500 <= count <= 5000:
        raise ValueError(f'Particle count {count} is outside 2500..5000')
    return mesh


def start_positions(g,mesh):
    p=np.empty((len(mesh.rest),3))
    for i,pid in enumerate(mesh.pieces):
        own=mesh.vertex_piece==i
        p[own]=placement.positions(g,g.piece(pid),mesh.rest[own])
    hood=[mesh.pieces.index(piece.id) for piece in g.pieces if piece.name.startswith('Hood ')]
    if len(hood)==2:
        chains=[c for c in mesh.chains if mesh.vertex_piece[c.a[0]] in hood and mesh.vertex_piece[c.b[0]] in hood]
        scale=next(guide.start_radius/.185 for guide in g.guides if guide.name=='Hood crosswise')
        # Bring the back and crown edges to the middle before sewing. Spread
        # that edit through 12 cm of each panel, as with proportional editing.
        for index in hood:
            own=np.flatnonzero(mesh.vertex_piece==index)
            seam=np.unique(np.concatenate([c.a if mesh.vertex_piece[c.a[0]]==index else c.b for c in chains]))
            distance=np.linalg.norm(mesh.rest[own,None]-mesh.rest[seam],axis=2).min(1)
            p[own,0]*=np.minimum(distance/(.12*scale),1.)
        for chain in chains:
            middle=(p[chain.a]+p[chain.b])/2
            middle[:,0]=0.
            p[chain.a]=middle
            p[chain.b]=middle
    return p


def make(kind, snapshot, rig):
    # These recipes target the two published Sansar rigs. No core tool gains
    # an assumption about human bodies, standing poses, scale or facing.
    height=float(np.ptp(snapshot.positions[:,2]))
    s=height/1.8465
    if kind in ('short-skirt','midi-skirt'):
        z=float((rig.matrix_world@rig.pose.bones['spine1'].head).z)+.025*s
        sections=[measure.body_girth(snapshot.positions,snapshot.triangles,(0,0,h),(0,0,1),(0,-.1*s,h))
                  for h in (z,z-.0175*s,z-.035*s)]
        ring=np.concatenate([section.tape_loop for section in sections])
        center=(ring[:,:2].min(0)+ring[:,:2].max(0))/2
        waist=max(section.tape_length for section in sections)+.012*s
        radius=float(np.linalg.norm(ring[:,:2]-center,axis=1).max())+.010*s
        g=recipes.skirt(kind=='midi-skirt',waist=waist,waist_height=z,center=center,scale=s,
                        placement_waist=radius*np.pi*2)
    else:
        guides=[document.Guide(f'guide-{i+1}',*v) for i,v in enumerate(body_guides.fit(snapshot.positions,snapshot.triangles))]
        if kind in ('tie-top','hoodie'):
            starter='sleeveless_top' if kind=='tie-top' else 'tshirt'
            dims=starters.measurements_from_guides(starter,guides,snapshot.positions,snapshot.triangles)
            dims['neck_width']=.20*s if kind=='tie-top' else .22*s
            dims['ease']=.11*s
            if kind=='hoodie':
                dims['sleeve_length']=.48*s
                dims['cuff_girth']=.34*s
            g=recipes.tie_top(dims) if kind=='tie-top' else recipes.hoodie(dims)
            starters.place_on_human_guides(g,starter,guides,facing_y=-1)
            if kind=='tie-top':
                front=g.pieces[0]
                edge=front.outline[0]
                for k,p in enumerate(g.pieces[-2:]):
                    fraction=(.22,.78)[k]
                    anchor=(1-fraction)*np.array(front.points[edge.start])+fraction*np.array(front.points[edge.end])
                    where=placement.positions(g,front,[anchor])[0]
                    half=max(v[1] for v in p.points.values())
                    recipes.free(p,where+np.array((0,-.025,-half)),(1,0,0),(0,0,1))
            else:
                z=float((rig.matrix_world@rig.pose.bones['neck'].head).z)
                hood=g.pieces[-2:]
                first=hood[0]
                front_point=np.array(first.points[first.outline[0].start])
                height=max(curves.bounds(editing.edge_curve(first,e))[1][1] for e in first.outline)-front_point[1]
                radius=.185*s
                angle=height/radius-math.pi/2
                # Wrap the two sides over the head before their crown is sewn.
                guide=document.Guide(g.new_id('guide'),'Hood crosswise',(0,-.14*s,z+radius*math.sin(angle)),
                                     body_guides.matrix_to_quat(np.array(((1,0,0),(0,0,1),(0,-1,0)))),
                                     .5*s,radius,radius)
                g.guides.append(guide)
                for k,p in enumerate(g.pieces[-2:]):
                    point=np.array(p.points[p.outline[0].start])
                    around=angle+point[1]/radius if k==0 else math.pi-angle-point[1]/radius
                    p.placement=document.Placement(guide=guide.id,around=around,height=float(-front_point[0]),
                                                   tilt=math.pi/2 if k==0 else -math.pi/2)
        else:
            g=recipes.scarf() if kind=='scarf' else recipes.cape()
            z=float((rig.matrix_world@rig.pose.bones['neck'].head).z)
            # Starter's canonical forward is +Y; Sansar's imported face is -Y.
            starters.transform_garment_placement(g,(0,.025,z),np.diag((-1.,-1.,1.)))
    recipes.finish(g,kind)
    mesh=mesh_at_count(g)
    # This is the same outward clearance operation used when placing starters.
    unclear,moved=([],{}) if kind in ('scarf','cape') else starters.clear_pieces_from_body(g,mesh,snapshot.positions,snapshot.triangles,margin=.004*s)
    clearance=dict(unclear=unclear,moved=moved)
    if kind=='hoodie':
        starters.transform_garment_placement(g,(0,0,.06*s),np.eye(3))
        unclear,moved=starters.clear_pieces_from_body(g,mesh,snapshot.positions,snapshot.triangles,margin=.008*s)
        clearance=dict(unclear=unclear,moved=moved,raised_start_m=.06*s,center_seam_falloff_m=.12*s)
    return g,mesh,clearance


def independent_measure(mesh, positions, snapshot):
    tree=BVHTree.FromPolygons(snapshot.positions.tolist(),snapshot.triangles.tolist(),all_triangles=True)
    # Sample vertices, every edge midpoint and every triangle center. A second
    # test casts each whole cloth edge, so sparse sampling cannot hide a crossing.
    edges=np.unique(np.sort(np.vstack((mesh.triangles[:,[0,1]],mesh.triangles[:,[1,2]],mesh.triangles[:,[2,0]])),axis=1),axis=0)
    samples=np.vstack((positions,positions[edges].mean(1),positions[mesh.triangles].mean(1)))
    gap=[]
    for p in samples:
        foot,n,_,d=tree.find_nearest(p)
        gap.append(float(d)*(-1 if (Vector(p)-foot).dot(n)<-1e-8 else 1))
    crossings=0
    for a,b in positions[edges]:
        delta=b-a
        distance=float(np.linalg.norm(delta))
        if distance>1e-10:
            hit=tree.ray_cast(a,delta/distance,distance)
            crossings+=int(hit[0] is not None and 1e-8<hit[3]<distance-1e-8)
    cloth_tree=BVHTree.FromPolygons(positions.tolist(),mesh.triangles.tolist(),all_triangles=True)
    body_edges=np.unique(np.sort(np.vstack((snapshot.triangles[:,[0,1]],snapshot.triangles[:,[1,2]],snapshot.triangles[:,[2,0]])),axis=1),axis=0)
    segments=snapshot.positions[body_edges]
    near=np.all(segments.max(1)>=positions.min(0),axis=1)&np.all(segments.min(1)<=positions.max(0),axis=1)
    reverse_crossings=0
    for a,b in segments[near]:
        delta=b-a
        distance=float(np.linalg.norm(delta))
        if distance>1e-10:
            hit=cloth_tree.ray_cast(a,delta/distance,distance)
            reverse_crossings+=int(hit[0] is not None and 1e-8<hit[3]<distance-1e-8)
    flat=mesh.rest[mesh.triangles]
    arr=positions[mesh.triangles]
    base=np.stack((flat[:,1]-flat[:,0],flat[:,2]-flat[:,0]),axis=2)
    world=np.stack((arr[:,1]-arr[:,0],arr[:,2]-arr[:,0]),axis=2)
    deformation=world@np.linalg.inv(base)
    largest=float(np.linalg.svd(deformation,compute_uv=False).max())
    seam_gap=max((float(np.linalg.norm(positions[c.a]-positions[c.b],axis=1).max()) for c in mesh.chains),default=0.)
    exact_gap=surface_distance.minimum(tree,snapshot,positions,mesh.triangles,min(abs(v) for v in gap))
    return dict(surface_min_gap_m=exact_gap,sample_min_gap_m=min(gap),samples=len(samples),body_edge_crossings=crossings,body_edges_through_cloth=reverse_crossings,
                largest_stretch_ratio=largest,max_seam_gap_m=seam_gap)


def attachment_manifest(g,mesh,data,snapshot,positions):
    ids=welded_ids(mesh)
    tree=BVHTree.FromPolygons(snapshot.positions.tolist(),snapshot.triangles.tolist(),all_triangles=True)
    result=[]
    for attachment,hold in zip(g.attachments,data.holds):
        points=[]
        for vertex,stiffness,reference,across in zip(hold.vertices,hold.stiffness,hold.reference,hold.across):
            foot,_,tri,_=tree.find_nearest(positions[vertex])
            a,b,c=snapshot.positions[snapshot.triangles[tri]]
            uv=np.linalg.lstsq(np.column_stack((b-a,c-a)),np.asarray(foot)-a,rcond=None)[0]
            # Export facing -Y rotates the garment half a turn about Z.
            turn=np.array((-1.,-1.,1.))
            points.append(dict(particle=int(ids[vertex]),source_vertex=int(vertex),body_triangle=int(tri),
                               body_vertices=snapshot.triangles[tri].tolist(),barycentric=[float(1-uv.sum()),*uv.tolist()],
                               body_anchor_m=(np.asarray(foot)*turn).tolist(),
                               offset_m=((positions[vertex]-np.asarray(foot))*turn).tolist(),
                               reference_m=(reference*turn).tolist(),held_position_m=(positions[vertex]*turn).tolist(),
                               across=(across*turn).tolist(),stiffness_N_per_m=float(stiffness)))
        result.append(dict(id=attachment.id,region=attachment.region,width_m=attachment.width,
                           stiffness_N_per_m3=DEFAULT_STIFFNESS if attachment.stiffness is None else attachment.stiffness,points=points))
    return dict(coordinates='Sansar Z up, +Y forward, meters; zero-based welded particle IDs in the v1 SCLTHP01 payload, not render vertices',
                body_triangle_order='DesignBlender prepared collision body, recorded SHA256 in metrics',
                instructions='Hold each particle at held_position_m on the fitted body. Sum stiffness for duplicate particle IDs. body_anchor_m plus offset_m gives held_position_m.',
                attachments=result)


def verify_export(path,g,mesh,positions,preset,format='V1',body_record=None):
    if format == 'V2':
        return verify_export_v2(path,g,mesh,positions,body_record)
    raw=path.read_bytes()
    gltf,pg=sansar_glb.verify_garment_glb(raw)
    assert len(pg.rest)<5000 and len(pg.rest)>=2500
    assert len(pg.arranged)==int(welded_ids(mesh).max()+1)
    assert not pg.seams and not any(pg.pins)
    assert pg.rest==pg.arranged
    assert np.max(np.abs(np.asarray(pg.corner_rest)[:,2]))==0
    assert len(pg.triangles)//3==len(mesh.triangles)
    assert len(pg.corner_rest)==len(pg.triangles)
    for key,value in sansar.FABRICS[preset][2].items():
        assert np.isclose(getattr(pg,key),value,rtol=1e-6)
    # Match triangles through their welded IDs. Verify every corner-rest edge,
    # including edges across pieces which cannot share a flat per-point rest.
    v2p=welded_ids(mesh)
    lookup={tuple(sorted(v2p[t])):{tuple(sorted((int(v2p[t[k]]),int(v2p[t[(k+1)%3]])))):float(np.linalg.norm(mesh.rest[t[k]]-mesh.rest[t[(k+1)%3]])) for k in range(3)} for t in mesh.triangles}
    for t,rest in zip(np.asarray(pg.triangles).reshape(-1,3),np.asarray(pg.corner_rest).reshape(-1,3,3)):
        source=lookup[tuple(sorted(t))]
        for k in range(3):
            assert abs(np.linalg.norm(rest[k]-rest[(k+1)%3])-source[tuple(sorted((int(t[k]),int(t[(k+1)%3]))))])<3e-6
    welded=np.zeros((len(pg.arranged),3)); count=np.bincount(v2p)
    np.add.at(welded,v2p,positions*np.array((-1,-1,1)))
    welded/=count[:,None]
    assert np.max(abs(welded-np.asarray(pg.arranged)))<1e-6
    assert len(gltf['meshes'])==1 and not gltf.get('skins') and not gltf.get('animations')
    assert np.allclose(np.ptp(pg.arranged,axis=0),np.ptp(welded,axis=0),atol=1e-6)
    return dict(particles=len(pg.arranged),triangles=len(pg.triangles)//3,extent_m=np.ptp(pg.arranged,axis=0).tolist(),
                fabric=pg.fabric(),bytes=len(raw),extension=gltf['extensions'][sansar_glb.EXTENSION])


def verify_export_v2(path,g,mesh,positions,body_record):
    raw=path.read_bytes()
    gltf=sansar_v2_check.check(raw)
    _,binary=sansar_glb.read_glb(raw)
    access=sansar_v2_check.Accessors(gltf,binary)
    ext=gltf['extensions'][sansar_glb.EXTENSION]
    ids=welded_ids(mesh)
    count=int(ids.max()+1)
    assert 2500 <= count < 5000 and ext['particleCount']==count
    assert len(gltf['meshes'])==1 and not gltf.get('skins') and not gltf.get('animations')
    assert ext['body']=={key:body_record[key] for key in ('kind','pose','meshSha256','clearance')}
    assert [p['id'] for p in ext['pieces']]==mesh.pieces
    assert not ext.get('folds') and not ext.get('triangleRestScale')
    assert {s['name'] for s in ext['seams']}=={c.seam for c in mesh.chains}
    assert all(s['kind']=='welded' for s in ext['seams'])
    welded=np.zeros((count,3))
    np.add.at(welded,ids,positions)
    welded/=np.bincount(ids)[:,None]
    # POSITION is glTF Y up; facing -Y turns the fitted cloth about Z first.
    expected=welded[:,[0,2,1]]*[-1,1,1]
    lookup={tuple(sorted(ids[t])):i for i,t in enumerate(mesh.triangles)}
    seen=set()
    for prim in gltf['meshes'][0]['primitives']:
        attrs=prim['attributes']
        binding=access.read(attrs['_SANSAR_PARTICLE']).astype(int)
        assert np.allclose(access.read(attrs['POSITION']),expected[binding],atol=1e-6,rtol=0)
        rest=access.read(attrs['_SANSAR_REST'])
        pieces=access.read(attrs['_SANSAR_PIECE']).astype(int)
        for face in access.read(prim['indices']).astype(int).reshape(-1,3):
            particles=binding[face]
            source=lookup[tuple(sorted(particles))]
            assert source not in seen
            seen.add(source)
            tri=mesh.triangles[source]
            corners={int(ids[v]):v for v in tri}
            assert np.allclose(rest[face],mesh.rest[[corners[int(v)] for v in particles]],atol=3e-6,rtol=0)
            assert (pieces[face]==mesh.triangle_piece[source]).all()
    assert len(seen)==len(mesh.triangles)
    fabrics={f.id:f for f in g.fabrics}
    for piece,item in zip((g.piece(pid) for pid in mesh.pieces),ext['pieces']):
        fabric=fabrics[piece.fabric or g.default_fabric]
        actual=ext['fabrics'][item['fabric']]
        for field,value in dict(density=fabric.density,stretchWarp=fabric.stretch_warp,
                                stretchWeft=fabric.stretch_weft,shear=fabric.shear,
                                bendWarp=fabric.bend_warp,bendWeft=fabric.bend_weft,
                                friction=fabric.friction,thickness=fabric.thickness).items():
            assert np.isclose(actual[field],value,rtol=1e-6)
        assert math.isclose(math.exp(-actual['damping'] * STEP), .985)
    # Decode the support accessors and measure their covered flat area, including
    # the contributions from both pieces at each welded particle.
    flat=mesh.rest[mesh.triangles].astype(np.float32).astype(float)
    u,v=flat[:,1]-flat[:,0],flat[:,2]-flat[:,0]
    thirds=np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])/6
    area=np.bincount(ids[mesh.triangles].ravel(),weights=np.repeat(thirds,3),minlength=count)
    attachments=ext.get('attachments',[])
    assert len(attachments)==len(g.attachments)
    supports=[]
    for band,item in zip(g.attachments,attachments):
        assert item['name']==band.id and item['kind']=='body' and item['region']==band.region
        particles=access.read(item['particles']).astype(int)
        weights=access.read(item['weights'])
        owners=g.edge_owners()
        band_pieces={mesh.pieces.index(owners[span.edge][0].id) for span in band.spans}
        allowed=np.unique(ids[np.isin(mesh.vertex_piece,list(band_pieces))])
        assert len(particles)>0 and np.isin(particles,allowed).all()
        boundary=np.unique(np.concatenate([ids[mesh.edge_vertices[span.edge]] for span in band.spans]))
        assert np.isin(boundary,particles).all()
        assert ((weights>0)&(weights<=1)).all()
        assert item.get('stiffness',500000)==(500000 if band.stiffness is None else band.stiffness)
        supports.append(dict(region=band.region,particles=len(particles),
                             covered_area_m2=float(np.dot(weights,area[particles])),
                             stiffness_N_per_m3=item.get('stiffness',500000)))
    return dict(particles=count,triangles=len(seen),bytes=len(raw),extension=ext,
                effective_damping_per_s=[f['damping'] for f in ext['fabrics']],supports=supports)


def hood_balance(g, mesh, positions):
    hood = [mesh.pieces.index(p.id) for p in g.pieces if p.name.startswith('Hood ')]
    seam = [c for c in mesh.chains if mesh.vertex_piece[c.a[0]] in hood
            and mesh.vertex_piece[c.b[0]] in hood]
    center = np.concatenate([(positions[c.a]+positions[c.b])/2 for c in seam])
    panels = [positions[mesh.vertex_piece == i] for i in hood]
    extents = [np.ptp(p, axis=0) for p in panels]
    return dict(center_seam_max_abs_x_m=float(abs(center[:,0]).max()),
                center_seam_p95_abs_x_m=float(np.percentile(abs(center[:,0]),95)),
                panel_extent_difference_m=abs(extents[0]-extents[1]).tolist(),
                left_reach_m=float(panels[0][:,0].max()),
                right_reach_m=float(-panels[1][:,0].min()))


def clear_body_seams(sim, g, mesh, snapshot):
    """Use the cloth grab only on pinched pullover seams, then release it."""
    hood={mesh.pieces.index(p.id) for p in g.pieces if p.name.startswith('Hood ')}
    positions=sim.positions()
    moves=np.zeros_like(positions)
    count=np.zeros(len(positions))
    tree=BVHTree.FromPolygons(snapshot.positions.tolist(),snapshot.triangles.tolist(),all_triangles=True)
    for chain in mesh.chains:
        if mesh.vertex_piece[chain.a[0]] in hood or mesh.vertex_piece[chain.b[0]] in hood:
            continue
        gap=np.linalg.norm(positions[chain.a]-positions[chain.b],axis=1)
        k=int(gap.argmax())
        if gap[k]<.001:
            continue
        a,b=int(chain.a[k]),int(chain.b[k])
        _,normal,_,distance=tree.find_nearest((positions[a]+positions[b])/2)
        if distance>.025:
            continue
        for vertex in (a,b):
            patch=(mesh.vertex_piece==mesh.vertex_piece[vertex])&(np.linalg.norm(mesh.rest-mesh.rest[vertex],axis=1)<.03)
            moves[patch]+=np.asarray(normal)*.035
            count[patch]+=1
    ids=np.flatnonzero(count)
    if len(ids):
        sim.grab(ids,positions[ids]+moves[ids]/count[ids,None])
    names=sorted({g.piece(mesh.pieces[mesh.vertex_piece[i]]).name for i in ids})
    return len(ids),names


def record_drape(root, garment, mesh, data, snapshot, positions, settled):
    cloth = shape_object.show(root, mesh, positions)
    drape_record.write(cloth.data, snapshot, positions, settled)
    hold_record.write(cloth.data, hold_record.key(garment, mesh, snapshot), data, positions)


def save_cloth_document(path, root, mesh):
    cloth = shape_object.find(root)
    for obj in list(bpy.data.objects):
        if obj not in (root, cloth):
            bpy.data.objects.remove(obj, do_unlink=True)
    for data in list(bpy.data.meshes):
        if data != cloth.data:
            bpy.data.meshes.remove(data)
    for data in list(bpy.data.armatures):
        bpy.data.armatures.remove(data)
    for data in list(bpy.data.actions):
        bpy.data.actions.remove(data)
    assert len(bpy.data.meshes)==1 and len(cloth.data.vertices)==len(mesh.rest)
    assert len(bpy.data.objects)==2 and not bpy.data.armatures
    bpy.data.orphans_purge(do_recursive=True)
    bpy.context.scene.render.filepath='//'
    bpy.context.scene.designblender.garment=root
    # Write the scene and its dependencies without screens or file browsers.
    # The library writer also leaves FileGlobal's own filename empty.
    bpy.data.libraries.write(str(path), {bpy.context.scene}, fake_user=True,
                             compress=True, path_remap='NONE')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--bodies',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--garment',choices=KINDS,required=True)
    ap.add_argument('--body',choices=('male','female'),default='male')
    ap.add_argument('--steps',type=int,default=4800)
    ap.add_argument('--preview-only',action='store_true')
    ap.add_argument('--from-drape',action='store_true',help='Recheck and export an existing measured drape')
    args=ap.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    args.output.mkdir(parents=True,exist_ok=True)
    tempfile.tempdir=str(args.output.resolve())
    name=f'{args.garment}-{args.body}'
    began=time.monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    designblender.register()
    bpy.context.scene.unit_settings.system='METRIC'
    bpy.context.scene.unit_settings.scale_length=1.
    bpy.ops.import_scene.fbx(filepath=str(args.bodies/f'av2-high-{args.body}.fbx'))
    obj=bpy.data.objects[f'def_{args.body}_fullbody']
    rig=next(o for o in bpy.data.objects if o.type=='ARMATURE')
    snapshot=body.read(bpy.context,obj,report=print)
    out=args.output/name
    if args.from_drape:
        g=document.loads(out.with_suffix('.garment.json').read_text())
        mesh=meshing.build(g,cdt)
        old=json.loads(out.with_suffix('.metrics.json').read_text())
        clearance=old['placement_clearance']
    else:
        g,mesh,clearance=make(args.garment,snapshot,rig)
    sewing_events=old.get('sewing_events',[]) if args.from_drape else []
    pose_events=old.get('pose_events',[]) if args.from_drape else []
    pose_stages=old.get('pose_stages',[]) if args.from_drape else []
    initial=start_positions(g,mesh)
    data,warnings=solver.cloth_input(g,mesh,initial)
    root=store.create(bpy.context,g)
    shape_object.show(root,mesh,initial)
    out=args.output/name
    (out.with_suffix('.garment.json')).write_text(document.dumps(g)+'\n')
    np.savez_compressed(out.with_suffix('.placed.npz'),rest=mesh.rest,vertex_piece=mesh.vertex_piece,triangles=mesh.triangles,positions=initial)
    print('INITIAL',name,'inside',checks.check_body_penetration(snapshot.positions,snapshot.triangles,initial).count,'gap',drape_record.clearance(snapshot,initial),flush=True)
    print('START',name,len(mesh.rest),len(np.unique(welded_ids(mesh))),clearance,flush=True)
    if args.preview_only:
        return
    if args.from_drape:
        saved=np.load(out.with_suffix('.drape.npz'))
        assert np.array_equal(mesh.rest,saved['rest']), 'The saved particle order changed'
        assert np.array_equal(mesh.triangles,saved['triangles']), 'The saved triangulation changed'
        final,continued=saved['positions'],saved['continued']
        settled,step=old['settled'],old['steps']
        residual_speed=old['residual_max_speed_m_per_s']
        continued_sewn=old['continued_sewn']
    else:
        gravity_on=args.garment not in ('hoodie','short-skirt','midi-skirt')
        sim=solver.backend().start(data,[snapshot],gravity=-9.81 if gravity_on else 0.)
        settled=False; before=initial.copy(); p=initial; release_at=None
        try:
            for step in range(1,args.steps+1):
                previous=p
                sim.step(STEP)
                p=sim.positions()
                if args.garment=='hoodie' and not sim.sewn() and step in (180,300,420,540,660):
                    count,names=clear_body_seams(sim,g,mesh,snapshot)
                    if count:
                        release_at=step+60
                        sewing_events.append(dict(step=step,action='lift_body',vertices=count,pieces=names))
                        print('LIFT_BODY',name,step,count,names,flush=True)
                if release_at is not None and (step>=release_at or sim.sewn()):
                    sim.release()
                    sewing_events.append(dict(step=step,action='release'))
                    release_at=None
                if not gravity_on and sim.sewn():
                    sim.set_gravity(-9.81)
                    gravity_on=True
                    before=p.copy()
                    sewing_events.append(dict(step=step,action='gravity_on'))
                    print('SEWN',name,step,flush=True)
                if step%60==0:
                    movement=np.linalg.norm(p-before,axis=1)
                    speed=float(np.linalg.norm(p-previous,axis=1).max()/STEP)
                    # Same 60-step scale and per-piece percentile as the UI runner.
                    threshold=.0015*max(np.linalg.norm(np.ptp(mesh.rest[mesh.vertex_piece==i],axis=0)) for i in range(len(mesh.pieces)))
                    settled=sim.sewn() and speed<.01 and movement.max()<.005 and all(np.percentile(movement[mesh.vertex_piece==i],95)<threshold for i in range(len(mesh.pieces)))
                    np.savez_compressed(out.with_suffix('.progress.npz'),rest=mesh.rest,vertex_piece=mesh.vertex_piece,triangles=mesh.triangles,positions=p)
                    print('DRAPE',name,step,'sewn',sim.sewn(),'move95',float(np.percentile(movement,95)),'speed',speed,'settled',settled,flush=True)
                    before=p.copy()
                    if settled and step>=240:
                        break
            final=p.copy()
            if args.garment=='hoodie' and settled:
                sim.close()
                sim=None
                sim,final,previous,pose_stages,pose_events=hood_pose.finish(
                    g,mesh,final,snapshot,welded_ids(mesh),args.steps,STEP)
                pose_stages.insert(0,dict(phase='sew_and_drape',steps=step,settled=settled))
                step=sum(stage['steps'] for stage in pose_stages)
            residual_speed=float(np.linalg.norm(final-previous,axis=1).max()/STEP)
            for _ in range(60):
                sim.step(STEP)
            continued=sim.positions()
            continued_sewn=sim.sewn()
        finally:
            if sim is not None:
                sim.close()
    np.savez_compressed(out.with_suffix('.drape.npz'),rest=mesh.rest,vertex_piece=mesh.vertex_piece,triangles=mesh.triangles,positions=final,continued=continued)
    findings=checks.run_all(g,mesh,final,snapshot.positions,snapshot.triangles)
    follow_findings=checks.run_all(g,mesh,continued,snapshot.positions,snapshot.triangles)
    measurements=independent_measure(mesh,final,snapshot)
    follow=independent_measure(mesh,continued,snapshot)
    metrics=dict(name=name,body_file=f'av2-high-{args.body}.fbx',settled=settled,steps=step,
                 residual_max_speed_m_per_s=residual_speed,continued_steps=60,continued_sewn=continued_sewn,
                 continued_max_move_m=float(np.linalg.norm(continued-final,axis=1).max()),
                 continued_p95_move_m=float(np.percentile(np.linalg.norm(continued-final,axis=1),95)),
                 checks=[dict(code=f.kind,count=f.count,message=f.message) for f in findings],
                 continued_checks=[dict(code=f.kind,count=f.count,message=f.message) for f in follow_findings],
                 measured=measurements,continued_measured=follow,placement_clearance=clearance,
                 drape_fabric=asdict(g.fabrics[0]),warnings=warnings)
    if args.garment == 'hoodie':
        metrics['hood_balance'] = hood_balance(g,mesh,final)
        metrics['continued_hood_balance'] = hood_balance(g,mesh,continued)
        metrics['pose_events'] = pose_events
        metrics['pose_stages'] = pose_stages
    record_drape(root,g,mesh,data,snapshot,final,settled)
    metrics['sewing_events']=sewing_events
    metrics['body_record']=drape_record.read(shape_object.find(root).data)
    metrics['body_file_sha256']=hashlib.sha256((args.bodies/metrics['body_file']).read_bytes()).hexdigest()
    holds=attachment_manifest(g,mesh,data,snapshot,final)
    (out.with_suffix('.holds.json')).write_text(json.dumps(holds,indent=2)+'\n')
    try:
        if not settled or residual_speed>=.01 or any(f.count for f in findings+follow_findings):
            raise ValueError('The garment has not passed its settled drape checks')
        if any(m['sample_min_gap_m']<=0 or m['body_edge_crossings'] or m['body_edges_through_cloth'] for m in (measurements,follow)):
            raise ValueError('The cloth intersects the body')
        if metrics['continued_max_move_m']>=.005:
            raise ValueError('The cloth moves more than 5 mm during continuation')
        if args.garment == 'hoodie':
            for key in ('hood_balance','continued_hood_balance'):
                balance=metrics[key]
                if balance['center_seam_max_abs_x_m']>.025 or max(balance['panel_extent_difference_m'])>.025:
                    raise ValueError('The hood is more than 25 mm off balance')
        for format,suffix,key in (('V1','.glb','export'),('V2','.v2.glb','export_v2')):
            path=out.with_suffix(suffix)
            try:
                metrics['warnings']+=sansar_export.export(bpy.context,root,str(path),facing='-Y',
                    fabric=recipes.FABRICS[args.garment][1],format=format)
                metrics[key]=verify_export(path,g,mesh,final,recipes.FABRICS[args.garment][1],
                                          format,metrics['body_record'])
            except Exception as error:
                message=f'{type(error).__name__}: {error}'
                metrics.setdefault('export_errors',{})[path.name]=message
                print('EXPORT_REFUSED',path.name,message,flush=True)
    except Exception as error:
        metrics['export_error']=f'{type(error).__name__}: {error}'
    corners=mesh.rest[mesh.triangles]
    u,v=corners[:,1]-corners[:,0],corners[:,2]-corners[:,0]
    area=float(np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0]).sum()/2)
    metrics['pattern_area_m2']=area
    metrics['drape_mass_kg']=area*g.fabrics[0].density
    metrics['elapsed_seconds']=time.monotonic()-began
    save_cloth_document(out.with_suffix('.blend'),root,mesh)
    (out.with_suffix('.metrics.json')).write_text(json.dumps(metrics,indent=2)+'\n')
    print('RESULT',json.dumps(metrics),flush=True)
    designblender.unregister()
    if 'export_error' in metrics or 'export_errors' in metrics:
        raise SystemExit(metrics.get('export_error',metrics.get('export_errors')))


if __name__=='__main__':
    main()
