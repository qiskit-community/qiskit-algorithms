# This code is part of a Qiskit project.
#
# (C) Copyright IBM 2019, 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Test of AQGD optimizer"""

import unittest

import numpy as np
from ddt import ddt, data
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp

from qiskit_algorithms import AlgorithmError
from qiskit_algorithms.gradients import LinCombEstimatorGradient
from qiskit_algorithms.optimizers import AQGD
from qiskit_algorithms.minimum_eigensolvers import VQE
from qiskit_algorithms.utils import algorithm_globals
from test import QiskitAlgorithmsTestCase, slow_test  # pylint: disable=wrong-import-order


@ddt
class TestOptimizerAQGD(QiskitAlgorithmsTestCase):
    """Test AQGD optimizer using RY for analytic gradient with VQE"""

    def setUp(self):
        super().setUp()
        algorithm_globals.random_seed = 50
        self.qubit_op = SparsePauliOp.from_list(
            [
                ("II", -1.052373245772859),
                ("IZ", 0.39793742484318045),
                ("ZI", -0.39793742484318045),
                ("ZZ", -0.01128010425623538),
                ("XX", 0.18093119978423156),
            ]
        )
        self.estimator = StatevectorEstimator()
        self.gradient = LinCombEstimatorGradient(self.estimator)

    def test_final_objective_and_evaluation_count(self):
        """The final value describes the returned point for both gradient paths."""
        evaluated = []

        def objective(x):
            evaluated.append(x.copy())
            return np.cos(x[0])

        for use_jac in (True, False):
            for budget in (0, 1, 3):
                with self.subTest(use_jac=use_jac, budget=budget):
                    evaluated.clear()
                    jac = (lambda x: -np.sin(x)) if use_jac else None
                    result = AQGD(maxiter=budget, momentum=0.0).minimize(objective, [1.0], jac)
                    self.assertAlmostEqual(result.fun, np.cos(result.x[0]))
                    self.assertEqual(result.nfev, len(evaluated))
                    self.assertEqual(result.nfev, budget * (1 if use_jac else 3) + 1)

    def test_final_objective_with_grouped_evaluations(self):
        """Preserve the batch dimension for the final singleton evaluation."""

        def objective(batch):
            return np.cos(batch[:, 0])

        result = AQGD(maxiter=1, max_evals_grouped=3).minimize(objective, [1.0])
        self.assertAlmostEqual(result.fun, np.cos(result.x[0]))
        self.assertEqual(result.nfev, 4)

    def test_final_objective_after_parameter_convergence(self):
        """A small final step can still change the objective."""
        result = AQGD(maxiter=5, param_tol=1.0, eta=0.1, momentum=0.0).minimize(
            lambda x: x[0], [1.0], jac=np.ones_like
        )
        self.assertAlmostEqual(result.x[0], 0.9)
        self.assertAlmostEqual(result.fun, 0.9)
        self.assertEqual(result.nfev, 2)

    def test_objective_convergence_reuses_current_value(self):
        """Stopping on an already evaluated point needs no extra objective call."""
        points = []

        def objective(x):
            points.append(x.copy())
            return 1.0

        result = AQGD(maxiter=5, averaging=1, param_tol=0.0).minimize(
            objective, [1.0], jac=np.ones_like
        )
        self.assertEqual(len(points), 2)
        self.assertEqual(result.nfev, 2)
        np.testing.assert_array_equal(result.x, points[-1])

    @slow_test
    def test_simple(self):
        """test AQGD optimizer with the parameters as single values."""

        aqgd = AQGD(momentum=0.0)

        vqe = VQE(
            self.estimator,
            ansatz=real_amplitudes(2),
            optimizer=aqgd,
            gradient=self.gradient,
        )
        result = vqe.compute_minimum_eigenvalue(operator=self.qubit_op)

        self.assertAlmostEqual(result.eigenvalue.real, -1.857, places=3)

    def test_list(self):
        """test AQGD optimizer with the parameters as lists."""

        aqgd = AQGD(maxiter=[1000, 1000, 1000], eta=[1.0, 0.5, 0.3], momentum=[0.0, 0.5, 0.75])

        vqe = VQE(
            self.estimator,
            ansatz=real_amplitudes(2),
            optimizer=aqgd,
        )
        result = vqe.compute_minimum_eigenvalue(operator=self.qubit_op)

        self.assertAlmostEqual(result.eigenvalue.real, -1.857, places=3)

    def test_raises_exception(self):
        """tests that AQGD raises an exception when incorrect values are passed."""
        self.assertRaises(AlgorithmError, AQGD, maxiter=[1000], eta=[1.0, 0.5], momentum=[0.0, 0.5])

    @slow_test
    def test_int_values(self):
        """test AQGD with int values passed as eta and momentum."""
        aqgd = AQGD(maxiter=1000, eta=1, momentum=0)

        vqe = VQE(
            self.estimator,
            ansatz=real_amplitudes(2),
            optimizer=aqgd,
            gradient=self.gradient,
        )
        result = vqe.compute_minimum_eigenvalue(operator=self.qubit_op)

        self.assertAlmostEqual(result.eigenvalue.real, -1.857, places=3)

    @data(1, 2, 3)  # Values for max_grouped_evals
    def test_max_grouped_evals_parallelizable(self, max_grouped_evals):
        """Tests max_grouped_evals for an objective function that can be parallelized"""
        aqgd = AQGD(momentum=0.0, max_evals_grouped=2)

        vqe = VQE(
            self.estimator,
            ansatz=real_amplitudes(2),
            optimizer=aqgd,
            gradient=self.gradient,
        )

        with self.subTest(max_grouped_evals=max_grouped_evals):
            aqgd.set_max_evals_grouped(max_grouped_evals)
            result = vqe.compute_minimum_eigenvalue(operator=self.qubit_op)
            self.assertAlmostEqual(result.eigenvalue.real, -1.857, places=3)

    def test_max_grouped_evals_non_parallelizable(self):
        """Tests max_grouped_evals for an objective function that cannot be parallelized"""

        # Define the objective function (toy example for functionality)
        def quadratic_objective(x: np.ndarray) -> float:
            # Check if only a single point as parameters is passed
            if np.array(x).ndim != 1:
                raise ValueError("The function expects a vector.")

            return x[0] ** 2 + x[1] ** 2 - 2 * x[0] * x[1]

        # Define initial point
        x0 = np.array([1, 2.23])
        # Test max_evals_grouped raises no error for max_evals_grouped=1
        aqgd = AQGD(maxiter=100, max_evals_grouped=1)
        x_new = aqgd.minimize(quadratic_objective, x0).x
        self.assertAlmostEqual(sum(np.round(x_new / max(x_new), 7)), 0)
        # Test max_evals_grouped raises an error for max_evals_grouped=2
        aqgd.set_max_evals_grouped(2)
        with self.assertRaises(ValueError):
            aqgd.minimize(quadratic_objective, x0)


if __name__ == "__main__":
    unittest.main()
