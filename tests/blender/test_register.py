# SPDX-License-Identifier: Apache-2.0
import unittest

import designblender


class RegisterTest(unittest.TestCase):
    def test_register_twice(self):
        for _ in range(2):
            designblender.register()
            designblender.unregister()
