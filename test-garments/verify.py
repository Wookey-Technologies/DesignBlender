# SPDX-License-Identifier: Apache-2.0
"""Check the delivered cloth-only documents and GLBs without any body file."""
import argparse
import io
import json
from pathlib import Path
import re
import sys
sys.dont_write_bytecode = True

import bpy
import numpy as np
import zstandard

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import designblender
from designblender import solver
from designblender.blender import drape_record, hold_record, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import checks, document, meshing
from designblender.solver.holds import DEFAULT_STIFFNESS
from build import KINDS, hood_balance, start_positions, verify_export, welded_ids
from recipes import FABRICS


def check_private_paths(path):
    raw = path.read_bytes()
    if raw[:4] == b'\x28\xb5\x2f\xfd':
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw), read_across_frames=True) as reader:
            raw = reader.read()
    if path.suffix == '.blend':
        assert raw.startswith(b'BLENDER'), f'{path.name}: unreadable Blender file'
    home = str(Path.home()).encode()
    username = re.escape(Path.home().name.encode())
    patterns = [re.escape(home), rb'/(?:Users|home|private|tmp)/', rb'/var/folders',
                rb'(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+(?:[A-Za-z0-9_. \x00\x22\x27-]|$)',
                rb'[\\/]' + username + rb'(?=[\\/\x00\r\n\x22\x27]|$)']
    assert not any(re.search(p, raw, re.IGNORECASE) for p in patterns), f'{path.name}: private path in file data'


def check_held_frames(cloth, garment, mesh, holds):
    original, _ = solver.cloth_input(garment, mesh, start_positions(garment, mesh))
    if not original.holds:
        return
    record = cloth.data.get('designblender_held_frames')
    assert record is not None, 'Missing original band frames'
    continued, _ = solver.cloth_input(garment, mesh, shape_object.read(cloth).positions)
    # Make a refused read fail even if the finished band has not moved.
    for hold in continued.holds:
        hold.reference[:] = np.nan
        hold.across[:] = np.nan
    hold_record.read(cloth, record['key'], continued)
    assert len(continued.holds) == len(holds['attachments'])
    for actual, expected, attachment in zip(continued.holds, original.holds, holds['attachments']):
        assert np.array_equal(actual.vertices, [p['source_vertex'] for p in attachment['points']])
        for field, manifest_field in (('reference', 'reference_m'), ('across', 'across')):
            restored = getattr(actual, field)
            assert np.allclose(restored, getattr(expected, field), atol=1e-7, rtol=0), field
            manifest = np.array([p[manifest_field] for p in attachment['points']]) * [-1, -1, 1]
            assert np.allclose(restored, manifest, atol=1e-7, rtol=0), manifest_field


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    samples = [(kind, 'male') for kind in KINDS] + [('short-skirt', 'female'), ('tie-top', 'female')]
    privacy_errors = []
    for kind, sex in samples:
        for suffix in ('.blend', '.glb', '.v2.glb', '.garment.json', '.metrics.json', '.holds.json', '.jpg'):
            try:
                check_private_paths(args.directory / f'{kind}-{sex}{suffix}')
            except AssertionError as error:
                privacy_errors.append(str(error))
    assert not privacy_errors, '\n'.join(privacy_errors)
    print('PASS privacy: all delivered files; Blender data decompressed, including FileGlobal and interface data', flush=True)
    designblender.register()
    for kind, sex in samples:
        name = f'{kind}-{sex}'
        base = args.directory / name
        garment = document.loads(base.with_suffix('.garment.json').read_text())
        region = 'waist' if 'skirt' in kind else 'shoulders' if kind == 'cape' else None
        assert [a.region for a in garment.attachments] == ([region] if region else [])
        assert not any(piece.pins for piece in garment.pieces)
        mesh = meshing.build(garment, cdt)
        bpy.ops.wm.open_mainfile(filepath=str(base.with_suffix('.blend')))
        roots = store.roots(bpy.context.scene)
        assert len(roots) == 1
        root = roots[0]
        cloth = shape_object.find(root)
        assert len(bpy.data.objects) == 2 and len(bpy.data.meshes) == 1
        assert not bpy.data.armatures and not bpy.data.actions and not bpy.data.libraries
        assert len(cloth.data.vertices) == len(mesh.rest)
        assert bpy.context.scene.unit_settings.scale_length == 1
        assert bpy.context.scene.render.filepath == '//'
        assert document.dumps(store.load(root)) == document.dumps(garment)
        assert drape_record.read(cloth.data)['settled']
        shape = shape_object.read(cloth)
        assert np.array_equal(shape.triangles, mesh.triangles), name
        assert np.array_equal(shape.vertex_piece, mesh.vertex_piece), name
        assert np.allclose(shape.rest, mesh.rest, atol=1e-7, rtol=0), name
        positions = shape.positions
        assert all(f.count == 0 for f in checks.run_all(garment, mesh, positions)), name
        exported = verify_export(base.with_suffix('.glb'), garment, mesh, positions, FABRICS[kind][1])
        exported_v2 = verify_export(base.with_suffix('.v2.glb'), garment, mesh, positions, FABRICS[kind][1],
                                    'V2', drape_record.read(cloth.data))
        holds = json.loads(base.with_suffix('.holds.json').read_text())
        check_held_frames(cloth, garment, mesh, holds)
        v2p = welded_ids(mesh)
        flat = mesh.rest[mesh.triangles]
        u, v = flat[:, 1]-flat[:, 0], flat[:, 2]-flat[:, 0]
        area = np.bincount(mesh.triangles.ravel(),
                           weights=np.repeat(abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0])/6, 3),
                           minlength=len(mesh.rest))
        for attachment, band in zip(holds['attachments'], garment.attachments):
            stiffness = DEFAULT_STIFFNESS if band.stiffness is None else band.stiffness
            assert attachment['stiffness_N_per_m3'] == stiffness
            for point in attachment['points']:
                assert point['particle'] == v2p[point['source_vertex']]
                assert 0 <= point['particle'] < exported['particles']
                assert np.isclose(point['stiffness_N_per_m'], stiffness*area[point['source_vertex']])
                assert abs(sum(point['barycentric'])-1) < 1e-6
                assert np.allclose(np.array(point['body_anchor_m'])+point['offset_m'],point['held_position_m'],atol=1e-6)
                assert np.allclose(point['held_position_m'], positions[point['source_vertex']]*[-1,-1,1], atol=1e-6)
        assert len(holds['attachments']) == len(garment.attachments)
        metrics = json.loads(base.with_suffix('.metrics.json').read_text())
        assert metrics['export'] == exported
        assert metrics['export_v2'] == exported_v2
        if kind == 'hoodie':
            actual = hood_balance(garment, mesh, positions)
            for key, value in actual.items():
                assert np.allclose(value, metrics['hood_balance'][key], atol=1e-6)
            for key in ('hood_balance','continued_hood_balance'):
                balance = metrics[key]
                assert balance['center_seam_max_abs_x_m'] <= .025, (name, key, balance)
                assert max(balance['panel_extent_difference_m']) <= .025, (name, key, balance)
            assert not any(event['action'] in ('lift','grab') for event in metrics['sewing_events'])
            held = False
            for event in metrics['sewing_events']:
                if event['action'] == 'lift_body':
                    assert event['vertices'] > 0 and event['pieces']
                    assert not any(name.startswith('Hood ') for name in event['pieces'])
                    held = True
                elif event['action'] == 'release':
                    assert held
                    held = False
                elif event['action'] == 'gravity_on':
                    assert not held
            assert not held
            stages = metrics['pose_stages']
            assert [s['phase'] for s in stages] == ['sew_and_drape','lower_hood','mirror_hood']
            assert all(s['settled'] for s in stages)
            assert sum(s['steps'] for s in stages) == metrics['steps']
            for phase in ('lower_hood','mirror_hood'):
                events = [e for e in metrics['pose_events'] if e['phase'] == phase]
                assert [e['action'] for e in events] == ['grab','release']
                assert events[0]['step'] < events[1]['step']
                assert events[1]['step']+60 <= next(s['steps'] for s in stages if s['phase'] == phase)
            assert all(piece.pressure == 0 for piece in garment.pieces)
        assert metrics['settled'] and metrics['continued_sewn']
        assert metrics['residual_max_speed_m_per_s'] < .01
        for stage in ('checks', 'continued_checks'):
            assert all(f['count'] == 0 for f in metrics[stage]), (name, stage, metrics[stage])
        for stage in ('measured', 'continued_measured'):
            measure = metrics[stage]
            assert measure['surface_min_gap_m'] > 0
            assert measure['sample_min_gap_m'] > 0
            assert measure['body_edge_crossings'] == 0
            assert measure['body_edges_through_cloth'] == 0
            assert measure['max_seam_gap_m'] <= .002
        assert metrics['continued_max_move_m'] < .005
        assert base.with_suffix('.jpg').is_file()
        print(f'PASS {name}: {exported["particles"]} particles; v1 and v2; cloth only; rest, seams, fabric, size and holds checked', flush=True)
    size = sum(p.stat().st_size for p in args.directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    assert size < 15*1024*1024, size
    print(f'PASS bundle: {size/1024/1024:.2f} MiB', flush=True)
    designblender.unregister()


if __name__ == '__main__':
    main()
