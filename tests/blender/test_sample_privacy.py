# SPDX-License-Identifier: Apache-2.0
"""Sample privacy checks read all compressed Blender frames."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import zstandard

source = Path(__file__).resolve().parents[2] / 'test-garments/verify.py'
spec = importlib.util.spec_from_file_location('sample_verify', source)
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


class SamplePrivacyTest(unittest.TestCase):
    def test_drive_paths_with_punctuation_and_unicode_in_compressed_samples(self):
        compressor = zstandard.ZstdCompressor()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'cloth.blend'
            for name in ('Projects (work)', 'Jane & Team', 'Joséphine', 'source@dev', '衣服'):
                private = '\\'.join(('D:', name, 'samples', 'cloth.png'))
                path.write_bytes(compressor.compress(b'BLENDER-v503\x00' + private.encode() + b'\x00'))
                with self.subTest(folder=name), self.assertRaisesRegex(AssertionError, 'private path'):
                    verify.check_private_paths(path)

    def test_private_paths_in_a_later_blender_frame_are_rejected(self):
        unix = ['/'.join(('', *parts)) for parts in (
            ('Users', 'another', 'asset'), ('home', 'another', 'asset'),
            ('private', 'build'), ('tmp', 'build'), ('var', 'folders', 'cache'))]
        windows = '\\'.join(('C:', 'Users', 'another'))
        paths = [str(Path.home()), 'relative/' + Path.home().name + '/asset',
                 'relative/' + Path.home().name, '"relative/' + Path.home().name + '"',
                 *unix, windows, 'D:/build/asset', json.dumps(windows), 'D:/', r'"E:\\"']
        compressor = zstandard.ZstdCompressor()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'cloth.blend'
            for private in paths:
                path.write_bytes(compressor.compress(b'BLENDER-v503\x00') +
                                 compressor.compress(private.encode() + b'\x00'))
                with self.subTest(path_kind=paths.index(private)):
                    with self.assertRaisesRegex(AssertionError, 'private path'):
                        verify.check_private_paths(path)
            path.write_bytes(compressor.compress(b'BLENDER-v503\x00Scene\x00Cloth\x00'))
            verify.check_private_paths(path)

    def test_delivered_text_and_binary_files_are_scanned(self):
        with tempfile.TemporaryDirectory() as folder:
            for suffix in ('.glb','.jpg','.json'):
                path = Path(folder) / ('cloth' + suffix)
                private = '/'.join(('', 'home', 'another', 'asset')).encode()
                path.write_bytes(b'header\x00' + private + b'\x00data')
                with self.assertRaisesRegex(AssertionError, 'private path'):
                    verify.check_private_paths(path)
                # A drive prefix followed by binary float bytes is not a path.
                path.write_bytes(b'\xbeu:/\xbd\x06\xeaf?')
                verify.check_private_paths(path)
                path.write_bytes(b'\x99B:\\i\x94t\x12\x19\x05\xb3\x10\xa8Z:/\r\xb2')
                verify.check_private_paths(path)
                path.write_bytes(b'\x16I:\\!\\t\x18FegE9\xac')
                verify.check_private_paths(path)
                path.write_bytes(b'{"uri":"https://example.org/cloth.glb"}')
                verify.check_private_paths(path)


if __name__ == '__main__':
    unittest.main()
