# SPDX-License-Identifier: Apache-2.0
import copy
import importlib.util
import math
from pathlib import Path
import random
import struct
import time
import unittest

import numpy as np

from designblender.export import sansar_glb as glb, sansar_v3_check as check

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures/sansar_v3'
spec = importlib.util.spec_from_file_location('v3_fixtures', FIXTURES / 'generate.py')
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


def extension(g):
    return g.doc['extensions']['SANSAR_cloth']


def primitive(g, index=0):
    return g.doc['meshes'][0]['primitives'][index]


def values(g, index, data):
    a = g.doc['accessors'][index]
    v = g.doc['bufferViews'][a['bufferView']]
    dtype = {5126: '<f4', 5123: '<u2'}[a['componentType']]
    array = np.asarray(data, dtype=dtype)
    start = v.get('byteOffset', 0) + a.get('byteOffset', 0)
    g.binary[start:start + array.nbytes] = array.tobytes()
    if 'min' in a:
        rows = array.reshape(a['count'], -1)
        a.update(min=rows.min(axis=0).tolist(), max=rows.max(axis=0).tolist())


class ValidatorTest(unittest.TestCase):
    def reject(self, g, message):
        with self.assertRaisesRegex(glb.GlbError, message):
            check.check(g.encode())

    def test_all_saved_fixtures(self):
        for name, error in generator.EXPECTED.items():
            with self.subTest(name=name):
                if error:
                    with self.assertRaises(glb.GlbError) as caught:
                        check.check((FIXTURES / name).read_bytes())
                    self.assertEqual(str(caught.exception), error)
                else:
                    check.check((FIXTURES / name).read_bytes())

    def test_randomly_damaged_fixtures_raise_only_glb_error(self):
        rng = random.Random(184)

        def damage(obj, path=()):
            # Keep the JSON readable so the checker reaches the damaged field.
            for key, value in (obj.items() if isinstance(obj, dict) else enumerate(obj)):
                if isinstance(value, dict):
                    obj[key] = rng.choice([None, False, 1, 'bad', []])
                    yield path + (key,)
                    obj[key] = value
                if isinstance(value, (dict, list)):
                    yield from damage(value, path + (key,))

        for name, error in generator.EXPECTED.items():
            if error is None:
                doc, binary = glb.read_glb((FIXTURES / name).read_bytes())
                for path in damage(doc):
                    data = glb.write_glb(doc, binary)
                    with self.subTest(name=name, path=path), self.assertRaisesRegex(glb.GlbError, r'\S'):
                        check.check(data)

    def test_required_and_unknown_fields_in_every_object(self):
        g = generator.make(True)
        ext = extension(g)
        objects = [ext, ext['body'], *ext['fabrics'], *ext['pieces'], *ext['seams'],
                   ext['seams'][0]['fold'], *ext['folds'], ext['folds'][0]['fold'],
                   *ext['attachments'], ext['layer'], ext['exporter'], *ext['parts'], ext['parts'][0]['anchor']]
        schemas = ['root', 'body', 'fabric', 'fabric', 'piece', 'piece', 'welded', 'stitched',
                   'stitched', 'angle', 'fold', 'angle', 'body_attachment', 'pin_attachment',
                   'elastic_attachment', 'layer', 'exporter', 'part', 'anchor']
        for obj, schema in zip(objects, schemas):
            with self.subTest(schema=schema, kind='unknown'):
                obj['typo'] = 1
                self.reject(g, 'unknown field')
                del obj['typo']
            for field in generator.FIELDS[schema][0].split():
                value = obj.pop(field)
                with self.subTest(schema=schema, field=field):
                    self.reject(g, 'missing|choose|unknown')
                obj[field] = value
        check.check(g.encode())

    def test_metadata_ranges_and_types(self):
        cases = [
            ((), 'schemaVersion', 1, 'schemaVersion'), ((), 'schemaVersion', 2, 'schemaVersion'), ((), 'schemaVersion', True, 'schemaVersion'),
            ((), 'mesh', 1, 'mesh'), ((), 'particleCount', 50001, 'particleCount'),
            ((), 'particleCount', 0, 'particleCount'), ((), 'particleCount', 4.5, 'integer'),
            (('body',), 'kind', 'avatar', 'body'), (('body',), 'pose', 'posed', 'body'),
            (('body',), 'id', 4, 'text'), (('body',), 'meshSha256', 'bad', 'hexadecimal'),
            (('pieces', 0), 'fabric', 2, 'fabric'), (('pieces', 0), 'fabric', .5, 'integer'),
            (('pieces', 0), 'name', 7, 'text'), (('pieces', 0), 'id', 1, 'text'),
            (('pieces', 0), 'layer', 1001, 'layer'), (('pieces', 0), 'layer', -1001, 'layer'),
            (('pieces', 0), 'layer', .1, 'integer'), (('layer',), 'order', .2, 'integer'),
            (('layer',), 'order', -1001, 'order'), (('layer',), 'thickness', .051, 'thickness'),
            (('layer',), 'thickness', -.01, 'thickness'), (('layer',), 'category', 'hat', 'category'),
            (('exporter',), 'version', 1, 'text'),
        ]
        for path, key, value, message in cases:
            g = generator.make(True)
            obj = extension(g)
            for part in path:
                obj = obj[part]
            obj[key] = value
            with self.subTest(path=path, key=key, value=value):
                self.reject(g, message)
        for collection, limit in [('fabrics', 256), ('pieces', 256), ('seams', 4096), ('folds', 4096), ('attachments', 4096)]:
            g = generator.make(True)
            extension(g)[collection] *= limit + 1
            self.reject(g, collection)
        for collection in ('fabrics', 'pieces'):
            g = generator.make()
            extension(g)[collection] = []
            self.reject(g, collection)

    def test_every_fabric_range_and_positive_denominator(self):
        ranges = {'density': (0, 10.01), 'stretchWarp': (0, 1e7 + 1), 'stretchWeft': (-1, 1e7 + 1),
                  'shear': (0, 1e7 + 1), 'bendWarp': (-.01, 1.01), 'bendWeft': (-.01, 1.01),
                  'poisson': (-.01, .491), 'friction': (-.01, 1.01), 'thickness': (.00009, .051),
                  'contactDistance': (.00009, .051), 'damping': (-.1, 101)}
        for field, invalids in ranges.items():
            for value in invalids:
                g = generator.make(True)
                extension(g)['fabrics'][0][field] = value
                with self.subTest(field=field, value=value):
                    self.reject(g, field)
        g = generator.make()
        extension(g)['fabrics'][0].update(stretchWarp=1, stretchWeft=100, poisson=.2)
        self.reject(g, 'denominator')

    def test_nonfinite_json_and_binary_values(self):
        for field in ('pressure', 'grain'):
            g = generator.make()
            extension(g)['pieces'][0][field] = math.inf
            data = glb.write_glb(g.doc, g.binary)
            with self.subTest(field=field), self.assertRaisesRegex(glb.GlbError, 'non-finite'):
                check.check(data)
        for name in ('POSITION', '_SANSAR_REST', '_SANSAR_PARTICLE', 'TEXCOORD_0'):
            g = generator.make()
            a = g.doc['accessors'][primitive(g)['attributes'][name]]
            start = g.doc['bufferViews'][a['bufferView']]['byteOffset']
            struct.pack_into('<f', g.binary, start, math.nan)
            with self.subTest(name=name):
                self.reject(g, 'non-finite')

    def test_accessor_types_counts_bounds_and_indices(self):
        for name in ('POSITION', 'TEXCOORD_0', '_SANSAR_PARTICLE', '_SANSAR_REST', '_SANSAR_PIECE'):
            for key, value, message in [('type', 'VEC4', 'expected'), ('componentType', 5123, 'component'),
                                        ('normalized', True, 'normalized'), ('count', 3, 'count|bounds|outside'),
                                        ('byteOffset', 1, 'misaligned'), ('bufferView', 999, 'missing')]:
                g = generator.make()
                g.doc['accessors'][primitive(g)['attributes'][name]][key] = value
                with self.subTest(name=name, key=key):
                    self.reject(g, message)
            g = generator.make()
            primitive(g)['attributes'][name] = 1000
            self.reject(g, 'missing')
            g = generator.make()
            del primitive(g)['attributes'][name]
            self.reject(g, 'missing|needs')
        for name in ('_SANSAR_PARTICLE', '_SANSAR_PIECE'):
            for bad in (-1, 999, .5):
                g = generator.make()
                index = primitive(g)['attributes'][name]
                a = check.Accessors(g.doc, g.binary).read(index).copy()
                a[0] = bad
                values(g, index, a)
                self.reject(g, 'outside|integer')
        g = generator.make()
        g.doc['accessors'][primitive(g)['attributes']['POSITION']]['min'] = [-1, 0, 0]
        self.reject(g, 'bounds')
        g = generator.make()
        g.doc['accessors'][primitive(g)['attributes']['POSITION']]['max'] = [1e100, 1, 0]
        with np.errstate(over='raise'):
            self.reject(g, 'bounds')
        g = generator.make()
        values(g, primitive(g)['indices'], [0, 1, 4, 0, 2, 3])
        self.reject(g, 'indices')
        for key, value in [('buffer', 1), ('byteOffset', -1), ('byteLength', 999999), ('byteStride', 2)]:
            g = generator.make()
            g.doc['bufferViews'][0][key] = value
            self.reject(g, 'bufferView')
        g = generator.make()
        primitive(g)['indices'] = -1
        self.reject(g, 'missing')

    def test_integer_accessor_bounds_must_match_without_truncation(self):
        for key, value in (('min', .75), ('max', 3.5)):
            with self.subTest(key=key):
                g = generator.make()
                indices = g.doc['accessors'][primitive(g)['indices']]
                indices.update(min=[0.0], max=[3.0])
                check.check(g.encode())
                indices[key] = [value]
                self.reject(g, 'bounds')

    def test_topology_and_decoded_geometry(self):
        cases = [([0, 1, 1, 0, 2, 3], 'repeated'), ([0, 1, 2, 2, 0, 1], 'gaps|overlap'),
                 ([0, 1, 2, 0, 3, 2], 'same direction')]
        for indices, error in cases:
            g = generator.make()
            values(g, primitive(g)['indices'], indices)
            self.reject(g, error)
        g = generator.make()
        extension(g)['particleCount'] = 5
        self.reject(g, 'gaps')
        g = generator.make(True)
        index = primitive(g)['attributes']['_SANSAR_PIECE']
        values(g, index, [0, 1, 0, 0])
        self.reject(g, 'one piece')
        g = generator.make(True)
        index = primitive(g, 1)['attributes']['POSITION']
        values(g, index, [(0.100001, 1, 0), (.2, 1, 0), (.2, .9, 0), (.1, .9, 0)])
        self.reject(g, 'bitwise')
        for name, data, message in [
                ('POSITION', [(0, 0, 0), (.1, 0, 0), (.2, 0, 0), (0, .1, 0)], 'draped triangle'),
                ('_SANSAR_REST', [(0, 0), (.1, 0), (.2, 0), (0, .1)], 'rest triangle'),
                ('_SANSAR_REST', [(0, 0), (100, 0), (99, 1e-5), (0, 1)], 'rest triangle'),
                ('_SANSAR_REST', [(0, 0), (1e-4, 0), (1e-4, 1e-4), (0, 1e-4)], 'rest triangle'),
                ('POSITION', [(101, 1, 0), (.1, 1, 0), (.1, .9, 0), (0, .9, 0)], '100 m'),
                ('_SANSAR_REST', [(101, 0), (.1, 0), (.1, .1), (0, .1)], '100 m')]:
            g = generator.make()
            values(g, primitive(g)['attributes'][name], data)
            self.reject(g, message)
        for scale in (.09, 10.01):
            g = generator.make()
            extension(g)['triangleRestScale'] = g.accessor([scale, 1])
            self.reject(g, 'triangleRestScale')
        g = generator.make()
        extension(g)['triangleRestScale'] = g.accessor([1])
        self.reject(g, 'count')
        g = generator.make()
        values(g, primitive(g)['attributes']['_SANSAR_REST'], [(0, 0), (.001, 0), (.001, .001), (0, .001)])
        extension(g)['triangleRestScale'] = g.accessor([.1, .1])
        self.reject(g, 'rest triangle')

    def test_seams_folds_darts_and_edge_rules(self):
        for field, values_, message in [('particles', [1, 3], 'not a mesh edge'), ('particles', [0], 'short')]:
            g = generator.make(True)
            extension(g)['seams'][0][field] = g.accessor(values_, component=5123)
            self.reject(g, message)
        for pairs, message in [([(0, 4), (2, 5)], 'boundary'), ([(0, 4)], 'short'),
                               ([(0, 4), (1, 5), (3, 2)], 'not a mesh edge'),
                               ([(0, 4), (2, 2), (3, 5)], 'dart tip'), ([(2, 2)], 'besides its dart tips'),
                               ([(0, 0), (2, 2)], 'besides its dart tips'), ([(3, 4), (4, 3)], 'repeated')]:
            g = generator.make(True)
            seam = extension(g)['seams'][1]
            seam['pairs'] = g.accessor(pairs, 'VEC2', 5123)
            seam.pop('restLength')
            self.reject(g, message)
        for lengths, message in [([-1, 0], 'negative'), ([0], 'count'), ([0, .01], 'dart tip')]:
            g = generator.make(True)
            extension(g)['seams'][2]['restLength'] = g.accessor(lengths)
            self.reject(g, message)
        g = generator.make(True)
        extension(g)['seams'].append(copy.deepcopy(extension(g)['seams'][2]))
        self.reject(g, 'repeated')
        for ids, message in [([0, 1], 'two triangles'), ([1, 3], 'not a mesh edge')]:
            g = generator.make(True)
            extension(g)['folds'][0]['particles'] = g.accessor(ids, component=5123)
            self.reject(g, message)
        g = generator.make(True)
        extension(g)['folds'][0]['particles'] = extension(g)['seams'][0]['particles']
        self.reject(g, 'same piece')
        for field, value in [('angle', -.1), ('angle', math.pi + .01), ('direction', 'up')]:
            g = generator.make(True)
            extension(g)['seams'][0]['fold'][field] = value
            self.reject(g, 'angle|mountain')
        # A folded dart may share a tip at either end or both; each side reaches
        # the same mesh point along its own boundary.
        for pairs in ([(1, 3), (0, 0)], [(0, 0), (1, 3)], [(0, 0), (1, 3), (2, 2)]):
            g = generator.make()
            extension(g)['seams'] = [dict(name='Dart', kind='stitched', fold=dict(angle=.2, direction='valley'),
                pairs=g.accessor(pairs, 'VEC2', 5123))]
            check.check(g.encode())
        extension(g)['seams'][0]['restLength'] = g.accessor([.01, 0, 0])
        self.reject(g, 'dart tip')

    def test_attachment_values_kinds_and_paths(self):
        cases = [(0, 'stiffness', -1, 'stiffness'), (0, 'maxSlide', -1, 'maxSlide'),
                 (0, 'region', 'belly', 'region'), (2, 'relaxed', .49, 'relaxed'),
                 (2, 'relaxed', 1, 'less than 1'), (2, 'strength', -1, 'strength'),
                 (2, 'closed', 1, 'boolean'), (1, 'kind', 'fixed', 'kind')]
        for i, field, value, message in cases:
            g = generator.make(True)
            extension(g)['attachments'][i][field] = value
            self.reject(g, message)
        for weights, message in [([1.1, 1, 1, 1], 'weights'), ([-.1, 1, 1, 1], 'weights'), ([1], 'count')]:
            g = generator.make(True)
            extension(g)['attachments'][0]['weights'] = g.accessor(weights)
            self.reject(g, message)
        for ids, closed, message in [([0, 0], False, 'repeated'), ([0], False, 'short'),
                                    ([0, 1], True, 'short'), ([0, 1, 3], True, 'not a mesh edge'),
                                    ([0, 1, 2, 3, 0], True, 'repeated')]:
            g = generator.make(True)
            attachment = extension(g)['attachments'][2]
            attachment.update(particles=g.accessor(ids, component=5123), closed=closed)
            self.reject(g, message)
        g = generator.make(True)
        extension(g)['attachments'][0]['particles'] = g.accessor([0, 1, 2, 6], component=5123)
        self.reject(g, 'outside')
        g = generator.make(True)
        extension(g)['attachments'][1]['particles'] = g.accessor([4, 4], component=5123)
        self.reject(g, 'repeated')
        g = generator.make(True)
        a = extension(g)['attachments'][1]
        g.doc['accessors'][a['particles']]['normalized'] = True
        self.reject(g, 'normalized')

    def test_entry_limit_counts_repeated_accessor_references(self):
        g = generator.make()
        index = g.accessor([0] * 1000, component=5123)
        # Welded paths may revisit an edge. Count each list again on reference.
        values(g, index, [0, 1] * 500)
        extension(g)['seams'] = [dict(name='Repeated path', kind='welded', particles=index)] * 1001
        self.reject(g, '1,000,000')

    def test_container_rules(self):
        for field, value, message in [
                ('skins', [{}], 'skins'), ('animations', [{}], 'animations'), ('cameras', [{}], 'cameras'),
                ('extensionsUsed', ['OTHER'], 'Unsupported'), ('extensionsRequired', ['SANSAR_cloth'], 'must not be required'),
                ('buffers', [{'uri': 'data:', 'byteLength': 1}], 'URI'),
                ('samplers', [{'wrapS': 33071}], 'repeat')]:
            g = generator.make()
            g.doc[field] = value
            self.reject(g, message)
        for field, value, message in [('mode', 5, 'triangles'), ('targets', [{}], 'morph'), ('indices', None, 'missing')]:
            g = generator.make()
            primitive(g)[field] = value
            self.reject(g, message)
        for name in ('COLOR_0', 'JOINTS_0', 'WEIGHTS_0', 'TEXCOORD_1'):
            g = generator.make()
            primitive(g)['attributes'][name] = 0
            self.reject(g, 'colors|skinned|UV map')
        for node, message in [({'mesh': 1}, 'missing mesh'), ({'mesh': 0, 'scale': [2, 2, 2]}, 'transform')]:
            g = generator.make()
            g.doc['nodes'] = [node]
            self.reject(g, message)
        for material, message in [({'alphaMode': 'BLEND'}, 'alpha'), ({'normalTexture': {'index': 0, 'scale': .5}}, 'strength')]:
            g = generator.make()
            g.doc['materials'] = [material]
            primitive(g)['material'] = 0
            if 'normalTexture' in material:
                start = len(g.binary)
                blob = b'\x89PNG\r\n\x1a\n' + b'\0\0\0\rIHDR' + struct.pack('>2I', 1, 1)
                g.binary.extend(blob)
                g.doc['bufferViews'].append(dict(buffer=0, byteOffset=start, byteLength=len(blob)))
                g.doc['images'] = [dict(bufferView=len(g.doc['bufferViews']) - 1, mimeType='image/png')]
                g.doc['textures'] = [dict(source=0)]
            self.reject(g, message)
        g = generator.make()
        g.doc['nodes'][0]['extensions'] = {'KHR_lights_punctual': {'light': 0}}
        self.reject(g, 'extensions')
        g = generator.make()
        g.doc['images'] = [{'bufferView': 100, 'mimeType': 'image/png'}]
        self.reject(g, 'missing')
        for count, size, message in [(9, (1, 1), '8 embedded'), (1, (8193, 1), '8192'), (2, (8192, 8192), '64 million')]:
            g = generator.make()
            blob = b'\x89PNG\r\n\x1a\n' + b'\0\0\0\rIHDR' + struct.pack('>2I', *size)
            start = len(g.binary)
            g.binary.extend(blob)
            g.doc['bufferViews'].append(dict(buffer=0, byteOffset=start, byteLength=len(blob)))
            g.doc['images'] = [dict(bufferView=len(g.doc['bufferViews']) - 1, mimeType='image/png')] * count
            self.reject(g, message)
        g = generator.make()
        g.doc['meshes'][0]['primitives'] *= 257
        self.reject(g, 'material primitives')
        # File/JSON/depth budgets are checked before decoding the mesh.
        with self.assertRaisesRegex(glb.GlbError, '268435456 bytes'):
            check.check(b' ' * (glb.MAX_GLB_BYTES + 1))
        g = generator.make()
        g.doc['extras'] = 'x' * glb.MAX_JSON_BYTES
        self.reject(g, '16 MB')
        g = generator.make()
        node = g.doc
        for _ in range(65):
            node['extras'] = {}
            node = node['extras']
        self.reject(g, '64 levels')

    def test_render_vertex_and_triangle_limits(self):
        g = generator.make()
        primitive(g)['attributes']['POSITION'] = g.accessor(np.zeros((300001, 3)), 'VEC3', bounds=True)
        self.reject(g, 'render vertices')
        g = generator.make()
        primitive(g)['indices'] = g.accessor([0, 1, 2] * 100001, component=5123)
        self.reject(g, '100,000 triangles')

    def test_sparse_and_strided_accessors(self):
        g = generator.make()
        index = primitive(g)['attributes']['_SANSAR_PARTICLE']
        a = g.doc['accessors'][index]
        del a['bufferView']
        sparse_ids = g.accessor([1, 2, 3], component=5123)
        sparse_values = g.accessor([1, 2, 3])
        a['sparse'] = dict(count=3, indices=dict(bufferView=g.doc['accessors'][sparse_ids]['bufferView'], componentType=5123),
                           values=dict(bufferView=g.doc['accessors'][sparse_values]['bufferView']))
        check.check(g.encode())
        values(g, sparse_ids, [1, 3, 2])
        self.reject(g, 'sparse indices')
        g = generator.make()
        index = primitive(g)['attributes']['_SANSAR_PARTICLE']
        a = g.doc['accessors'][index]
        start = len(g.binary)
        g.binary.extend(np.array([[i, 0] for i in range(4)], dtype='<f4').tobytes())
        g.doc['bufferViews'].append(dict(buffer=0, byteOffset=start, byteLength=32, byteStride=8))
        a['bufferView'] = len(g.doc['bufferViews']) - 1
        check.check(g.encode())
        g.doc['bufferViews'][-1]['byteLength'] = 24
        self.reject(g, 'runs past')

    def test_fifty_thousand_points_use_numpy_and_finish_quickly(self):
        g = generator.make()
        width, height = 250, 200
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        rest = np.column_stack((x.ravel(), y.ravel())) * .01
        starts = (y[:-1, :-1] * width + x[:-1, :-1]).ravel()
        faces = np.concatenate((np.column_stack((starts, starts + 1, starts + width + 1)),
                                np.column_stack((starts, starts + width + 1, starts + width))))
        attrs = {'POSITION': g.accessor(np.column_stack((rest, np.zeros(len(rest)))), 'VEC3', bounds=True),
                 'TEXCOORD_0': g.accessor(rest, 'VEC2'), '_SANSAR_REST': g.accessor(rest, 'VEC2'),
                 '_SANSAR_PARTICLE': g.accessor(np.arange(50000)), '_SANSAR_PIECE': g.accessor(np.zeros(50000))}
        primitive(g).update(attributes=attrs, indices=g.accessor(faces.ravel(), component=5123))
        extension(g)['particleCount'] = 50000
        started = time.monotonic()
        check.check(g.encode())
        self.assertLess(time.monotonic() - started, 10)
