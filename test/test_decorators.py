# This code is part of a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for the slow-test selection used by CI."""

import os
import unittest
from unittest.mock import patch

from test.decorators import slow_test


class TestSlowTest(unittest.TestCase):
    """Exercise both sides of the CI flag."""

    def test_run_slow(self):
        """The wrapped test runs only when slow tests are requested."""

        @slow_test
        def example(value):
            return value

        with patch.dict(os.environ):
            os.environ.pop("QISKIT_TESTS", None)
            with self.assertRaises(unittest.SkipTest):
                example(42)
            os.environ["QISKIT_TESTS"] = ""
            with self.assertRaises(unittest.SkipTest):
                example(42)
            os.environ["QISKIT_TESTS"] = "run_slow"
            self.assertEqual(example(42), 42)
