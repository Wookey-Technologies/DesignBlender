# SPDX-License-Identifier: Apache-2.0
"""Arrange the fully sewn reference hood, then let it settle without grabs."""
import numpy as np

from designblender import solver


def hood_edges(g, mesh):
    hood = [mesh.pieces.index(p.id) for p in g.pieces if p.name.startswith('Hood ')]
    chains = [c for c in mesh.chains if mesh.vertex_piece[c.a[0]] in hood
              and mesh.vertex_piece[c.b[0]] in hood]
    return hood, np.concatenate([c.a for c in chains]), np.concatenate([c.b for c in chains])


def lower_targets(g, mesh, p):
    hood, a, b = hood_edges(g, mesh)
    center = (p[a]+p[b])/2
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mesh.rest[a], axis=0), axis=1))]
    along /= along[-1]
    ids, nearest = [], []
    for index in hood:
        own = np.flatnonzero(mesh.vertex_piece == index)
        edge = a if mesh.vertex_piece[a[0]] == index else b
        distance = np.linalg.norm(mesh.rest[own, None]-mesh.rest[edge], axis=2)
        k = distance.argmin(1)
        keep = distance[np.arange(len(own)), k] < .025
        ids.extend(own[keep])
        nearest.extend(k[keep])
    ids, nearest = np.array(ids), np.array(nearest)
    offset = p[ids]-center[nearest]
    weight = np.sin(along*np.pi/2)
    raised = center+np.column_stack((weight*0, weight*0, .08*weight))
    behind = raised+np.column_stack((weight*0, .26*weight, weight*0))
    down = np.column_stack((weight*0, center[0,1]+.12*np.sin(np.pi*along)+.07*along,
                           center[0,2]-.22*np.sin(np.pi*along)-.04*along))
    return ids, nearest, offset, (center, raised, behind, down)


def mirror_targets(g, mesh, p, welded):
    hood, a, b = hood_edges(g, mesh)
    target = p.copy()
    selected = np.flatnonzero(np.isin(mesh.vertex_piece, hood))
    # Interpolate each panel on its partner's flat triangles. Their meshes
    # have different interior points, so nearest-vertex pairing is not enough.
    for index in hood:
        own = np.flatnonzero(mesh.vertex_piece == index)
        other = hood[1] if index == hood[0] else hood[0]
        triangles = mesh.triangles[np.all(mesh.vertex_piece[mesh.triangles] == other, axis=1)]
        flat = mesh.rest[triangles]
        query = mesh.rest[own]*(-1,1)
        matrix = np.stack((flat[:,1]-flat[:,0], flat[:,2]-flat[:,0]), axis=2)
        uv = np.einsum('tij,qtj->qti', np.linalg.inv(matrix), query[:,None]-flat[None,:,0])
        bary = np.concatenate((1-uv.sum(2,keepdims=True), uv), axis=2)
        nearest = np.maximum(-bary,0).sum(2).argmin(1)
        weights = np.maximum(bary[np.arange(len(own)),nearest],0)
        weights /= weights.sum(1)[:,None]
        reflected = (p[triangles[nearest]]*weights[:,:,None]).sum(1)*(-1,1,1)
        target[own] = (p[own]+reflected)/2
    target[a,0] = target[b,0] = 0
    _, first, inverse = np.unique(welded[selected], return_index=True, return_inverse=True)
    ids = selected[first]
    averaged = np.zeros((len(ids),3))
    np.add.at(averaged, inverse, target[selected])
    averaged /= np.bincount(inverse)[:,None]
    return ids, p[ids], averaged


def finish(g, mesh, p, snapshot, welded, max_steps, dt):
    events, stages = [], []
    threshold = .0015*max(np.linalg.norm(np.ptp(mesh.rest[mesh.vertex_piece == i],axis=0))
                          for i in range(len(mesh.pieces)))
    sim = None
    try:
        for phase in ('lower_hood', 'mirror_hood'):
            if sim is not None:
                sim.close()
            data, _ = solver.cloth_input(g, mesh, p)
            sim = solver.backend().start(data, [snapshot], gravity=0.)
            before = p.copy()
            released = 481 if phase == 'lower_hood' else 180
            for step in range(1,max_steps+1):
                if phase == 'lower_hood' and step == 61:
                    ids, nearest, offset, targets = lower_targets(g,mesh,sim.positions())
                    events.append(dict(phase=phase,step=step,action='grab',vertices=len(ids)))
                if phase == 'lower_hood' and 61 <= step <= 480:
                    t = step-61
                    if t < 60:
                        target = targets[0]+(targets[1]-targets[0])*(t+1)/60
                    elif t < 180:
                        target = targets[1]+(targets[2]-targets[1])*(t-59)/120
                    else:
                        target = targets[2]+(targets[3]-targets[2])*(t-179)/240
                    sim.grab(ids,target[nearest]+offset)
                if phase == 'mirror_hood' and step == 60:
                    ids, start, target = mirror_targets(g,mesh,sim.positions(),welded)
                    events.append(dict(phase=phase,step=step,action='grab',vertices=len(ids)))
                if phase == 'mirror_hood' and 60 <= step < 180:
                    sim.grab(ids,start+(target-start)*min((step-59)/60,1.))
                if step == released:
                    sim.release()
                    events.append(dict(phase=phase,step=step,action='release'))
                previous = p
                sim.step(dt)
                p = sim.positions()
                if step == 1:
                    if not sim.sewn():
                        raise ValueError('Hood posing needs fully sewn cloth')
                    sim.set_gravity(-9.81)
                if step % 60 == 0:
                    movement = np.linalg.norm(p-before,axis=1)
                    speed = float(np.linalg.norm(p-previous,axis=1).max()/dt)
                    settled = step >= released+60 and speed < .01 and movement.max() < .005 and all(
                        np.percentile(movement[mesh.vertex_piece == i],95) < threshold
                        for i in range(len(mesh.pieces)))
                    print('HOOD_POSE',phase,step,'speed',speed,'settled',settled,flush=True)
                    before = p.copy()
                    if settled:
                        break
            stages.append(dict(phase=phase,steps=step,settled=settled))
            if not settled:
                raise ValueError('The released hood has not settled')
        return sim, p, previous, stages, events
    except BaseException:
        if sim is not None:
            sim.close()
        raise
