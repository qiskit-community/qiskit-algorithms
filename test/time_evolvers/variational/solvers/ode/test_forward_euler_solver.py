# This code is part of a Qiskit project.
#
# (C) Copyright IBM 2023, 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Test Forward Euler solver."""

import unittest

import numpy as np
from ddt import ddt, data, unpack
from scipy.integrate import solve_ivp

from qiskit_algorithms.time_evolvers.variational.solvers.ode.forward_euler_solver import (
    ForwardEulerSolver,
)
from test import QiskitAlgorithmsTestCase  # pylint: disable=wrong-import-order


@ddt
class TestForwardEulerSolver(QiskitAlgorithmsTestCase):
    """Test Forward Euler solver."""

    def test_requested_grid_and_endpoint(self):
        """Forward and backward integration must finish on the requested grid."""
        for start, stop in ((0.0, 1.0), (1.25, -0.75)):
            for steps in (1, 8, 10, 15):
                with self.subTest(start=start, stop=stop, steps=steps):
                    result = solve_ivp(
                        lambda t, y: np.array([1.0, -2.0]),
                        (start, stop),
                        [0.0, 1.0],
                        method=ForwardEulerSolver,
                        num_t_steps=steps,
                        dense_output=True,
                    )
                    self.assertTrue(result.success)
                    self.assertEqual(len(result.t), steps + 1)
                    self.assertEqual(result.t[-1], stop)
                    self.assertEqual(result.nfev, steps)
                    np.testing.assert_allclose(result.t, np.linspace(start, stop, steps + 1))
                    times = np.linspace(start, stop, 2 * steps + 1)
                    expected = np.array([times - start, 1.0 - 2 * (times - start)])
                    np.testing.assert_allclose(result.sol(times), expected, atol=1e-14)
                    np.testing.assert_allclose(result.sol(stop), result.y[:, -1], atol=1e-14)

    @unpack
    @data((4, 16), (16, 35.52713678800501), (320, 53.261108839604795))
    def test_solve(self, timesteps, expected_result):
        """Test Forward Euler solver for a simple ODE."""

        y0 = [1]  # pylint: disable=invalid-name

        # pylint: disable=unused-argument
        def func(time, y):
            return y

        t_span = [0.0, 4.0]
        sol1 = solve_ivp(func, t_span, y0, method=ForwardEulerSolver, num_t_steps=timesteps)
        np.testing.assert_allclose(sol1.y[-1][-1], expected_result, rtol=1e-13)


if __name__ == "__main__":
    unittest.main()
