"""
Tests for Special Ordered Sets (SOS1 and SOS2) constraints
"""

import unittest
from pulp import LpProblem, LpVariable, LpMinimize, LpMaximize, lpSum
from pulp.constants import PulpError


class TestSOSConstraints(unittest.TestCase):
    """Test SOS1 and SOS2 constraint functionality"""

    def test_addSOS1_basic(self):
        """Test basic SOS1 constraint addition with list of variables"""
        prob = LpProblem("test_sos1", LpMinimize)
        x1 = LpVariable("x1", lowBound=0)
        x2 = LpVariable("x2", lowBound=0)
        x3 = LpVariable("x3", lowBound=0)

        # Add SOS1 constraint
        name = prob.addSOS1([x1, x2, x3], name="sos1_test")

        # Verify constraint was added
        self.assertEqual(name, "sos1_test")
        self.assertIn("sos1_test", prob.sos1)
        self.assertEqual(len(prob.sos1["sos1_test"]), 3)

        # Verify weights were assigned sequentially
        self.assertEqual(prob.sos1["sos1_test"][x1], 0.0)
        self.assertEqual(prob.sos1["sos1_test"][x2], 1.0)
        self.assertEqual(prob.sos1["sos1_test"][x3], 2.0)

    def test_addSOS2_basic(self):
        """Test basic SOS2 constraint addition with list of variables"""
        prob = LpProblem("test_sos2", LpMinimize)
        x1 = LpVariable("x1", lowBound=0)
        x2 = LpVariable("x2", lowBound=0)
        x3 = LpVariable("x3", lowBound=0)

        # Add SOS2 constraint
        name = prob.addSOS2([x1, x2, x3], name="sos2_test")

        # Verify constraint was added
        self.assertEqual(name, "sos2_test")
        self.assertIn("sos2_test", prob.sos2)
        self.assertEqual(len(prob.sos2["sos2_test"]), 3)

        # Verify weights were assigned sequentially
        self.assertEqual(prob.sos2["sos2_test"][x1], 0.0)
        self.assertEqual(prob.sos2["sos2_test"][x2], 1.0)
        self.assertEqual(prob.sos2["sos2_test"][x3], 2.0)

    def test_addSOS1_with_custom_weights(self):
        """Test SOS1 constraint with custom weights"""
        prob = LpProblem("test_sos1_weights", LpMinimize)
        x1 = LpVariable("x1", lowBound=0)
        x2 = LpVariable("x2", lowBound=0)
        x3 = LpVariable("x3", lowBound=0)

        # Add SOS1 constraint with custom weights
        weights = {x1: 0.5, x2: 1.5, x3: 2.5}
        name = prob.addSOS1(weights, name="sos1_custom")

        # Verify custom weights were used
        self.assertEqual(prob.sos1["sos1_custom"][x1], 0.5)
        self.assertEqual(prob.sos1["sos1_custom"][x2], 1.5)
        self.assertEqual(prob.sos1["sos1_custom"][x3], 2.5)

    def test_addSOS2_with_custom_weights(self):
        """Test SOS2 constraint with custom weights"""
        prob = LpProblem("test_sos2_weights", LpMinimize)
        x1 = LpVariable("x1", lowBound=0, upBound=1)
        x2 = LpVariable("x2", lowBound=0, upBound=1)
        x3 = LpVariable("x3", lowBound=0, upBound=1)

        # Add SOS2 constraint with custom weights (for piecewise linear)
        weights = {x1: 10.0, x2: 20.0, x3: 30.0}
        name = prob.addSOS2(weights, name="sos2_piecewise")

        # Verify custom weights were used
        self.assertEqual(prob.sos2["sos2_piecewise"][x1], 10.0)
        self.assertEqual(prob.sos2["sos2_piecewise"][x2], 20.0)
        self.assertEqual(prob.sos2["sos2_piecewise"][x3], 30.0)

    def test_addSOS_auto_naming(self):
        """Test automatic naming when no name is provided"""
        prob = LpProblem("test_auto_name", LpMinimize)
        x1 = LpVariable("x1", lowBound=0)
        x2 = LpVariable("x2", lowBound=0)

        # Add SOS1 without name
        name1 = prob.addSOS1([x1, x2])
        self.assertTrue(name1.startswith("_SOS1_"))
        self.assertIn(name1, prob.sos1)

        # Add SOS2 without name
        y1 = LpVariable("y1", lowBound=0)
        y2 = LpVariable("y2", lowBound=0)
        name2 = prob.addSOS2([y1, y2])
        self.assertTrue(name2.startswith("_SOS2_"))
        self.assertIn(name2, prob.sos2)

    def test_addSOS_duplicate_name_error(self):
        """Test that duplicate SOS constraint names raise an error"""
        prob = LpProblem("test_duplicate", LpMinimize)
        x1 = LpVariable("x1", lowBound=0)
        x2 = LpVariable("x2", lowBound=0)

        # Add first constraint
        prob.addSOS1([x1, x2], name="duplicate")

        # Attempt to add another with same name should raise error
        y1 = LpVariable("y1", lowBound=0)
        y2 = LpVariable("y2", lowBound=0)
        with self.assertRaises(PulpError):
            prob.addSOS1([y1, y2], name="duplicate")

        # Also test across SOS1 and SOS2
        with self.assertRaises(PulpError):
            prob.addSOS2([y1, y2], name="duplicate")

    def test_addSOS_invalid_type(self):
        """Test that invalid SOS types raise ValueError"""
        prob = LpProblem("test_invalid", LpMinimize)
        x1 = LpVariable("x1", lowBound=0)
        x2 = LpVariable("x2", lowBound=0)

        # Invalid sos_type should raise ValueError
        with self.assertRaises(ValueError):
            prob.addSOS([x1, x2], sos_type=3)

        with self.assertRaises(ValueError):
            prob.addSOS([x1, x2], sos_type=0)

    def test_addSOS_non_variable_error(self):
        """Test that non-LpVariable objects raise TypeError"""
        prob = LpProblem("test_non_var", LpMinimize)
        x1 = LpVariable("x1", lowBound=0)

        # Passing non-variable should raise TypeError
        with self.assertRaises(TypeError):
            prob.addSOS1([x1, "not a variable"])

        with self.assertRaises(TypeError):
            prob.addSOS1([x1, 42])

    def test_addSOS_variables_added_to_problem(self):
        """Test that SOS variables are added to the problem"""
        prob = LpProblem("test_var_addition", LpMinimize)
        x1 = LpVariable("x1", lowBound=0)
        x2 = LpVariable("x2", lowBound=0)
        x3 = LpVariable("x3", lowBound=0)

        # Add SOS1 constraint
        prob.addSOS1([x1, x2, x3], name="sos_vars")

        # Variables should be in the problem
        prob_vars = prob.variables()
        self.assertIn(x1, prob_vars)
        self.assertIn(x2, prob_vars)
        self.assertIn(x3, prob_vars)

    def test_multiple_sos_constraints(self):
        """Test adding multiple SOS constraints to same problem"""
        prob = LpProblem("test_multiple", LpMinimize)

        # Create variables for first constraint
        x1 = LpVariable("x1", lowBound=0)
        x2 = LpVariable("x2", lowBound=0)
        x3 = LpVariable("x3", lowBound=0)

        # Create variables for second constraint
        y1 = LpVariable("y1", lowBound=0)
        y2 = LpVariable("y2", lowBound=0)

        # Add multiple SOS constraints
        prob.addSOS1([x1, x2, x3], name="sos1_constraint1")
        prob.addSOS1([y1, y2], name="sos1_constraint2")
        prob.addSOS2([x1, x2], name="sos2_constraint1")

        # Verify all were added
        self.assertEqual(len(prob.sos1), 2)
        self.assertEqual(len(prob.sos2), 1)
        self.assertIn("sos1_constraint1", prob.sos1)
        self.assertIn("sos1_constraint2", prob.sos1)
        self.assertIn("sos2_constraint1", prob.sos2)

    def test_sos_with_problem_copy(self):
        """Test that SOS constraints are preserved when copying a problem"""
        prob1 = LpProblem("original", LpMinimize)
        x1 = LpVariable("x1", lowBound=0)
        x2 = LpVariable("x2", lowBound=0)

        prob1.addSOS1([x1, x2], name="sos_original")

        # Copy the problem
        prob2 = prob1.copy()

        # SOS constraint should be in the copy
        self.assertIn("sos_original", prob2.sos1)
        self.assertEqual(len(prob2.sos1["sos_original"]), 2)

    def test_sos_writeLP(self):
        """Test that SOS constraints are written to LP file format"""
        import tempfile
        import os

        prob = LpProblem("test_write", LpMinimize)
        x1 = LpVariable("x1", lowBound=0)
        x2 = LpVariable("x2", lowBound=0)
        x3 = LpVariable("x3", lowBound=0)

        # Add objective and constraints
        prob += x1 + x2 + x3, "obj"
        prob += x1 + x2 + x3 <= 10, "constraint1"

        # Add SOS constraints
        prob.addSOS1([x1, x2, x3], name="sos1_constraint")
        prob.addSOS2({x1: 1.0, x2: 2.0}, name="sos2_constraint")

        # Write to temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.lp', delete=False) as f:
            temp_file = f.name

        try:
            prob.writeLP(temp_file)

            # Read the file and check for SOS sections
            with open(temp_file, 'r') as f:
                content = f.read()

            self.assertIn("SOS", content)
            self.assertIn("S1::", content)
            self.assertIn("S2::", content)
        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.remove(temp_file)

    def test_sos_empty_list(self):
        """Test that empty variable list is handled correctly"""
        prob = LpProblem("test_empty", LpMinimize)

        # Empty list should still work (though not very useful)
        name = prob.addSOS1([])
        self.assertIn(name, prob.sos1)
        self.assertEqual(len(prob.sos1[name]), 0)


class TestSOSWithSolver(unittest.TestCase):
    """Integration tests - actually solve problems with SOS constraints"""

    def test_sos1_solver_integration(self):
        """Test that SOS1 constraint is enforced by the solver"""
        from pulp import PULP_CBC_CMD

        # Skip if CBC is not available
        solver = PULP_CBC_CMD(msg=0)
        if not solver.available():
            self.skipTest("CBC solver not available")

        # Create a maximization problem where without SOS1,
        # optimal would be all variables at their upper bound
        prob = LpProblem("test_sos1_solve", LpMaximize)
        x1 = LpVariable("x1", lowBound=0, upBound=10)
        x2 = LpVariable("x2", lowBound=0, upBound=10)
        x3 = LpVariable("x3", lowBound=0, upBound=10)

        # Maximize sum
        prob += x1 + x2 + x3, "objective"

        # Add SOS1 - at most one can be non-zero
        prob.addSOS1([x1, x2, x3], name="sos1_constraint")

        # Solve
        prob.solve(solver)

        # Check that only one variable is non-zero
        non_zero_count = sum(1 for v in [x1, x2, x3] if v.varValue and v.varValue > 0.001)
        self.assertLessEqual(non_zero_count, 1,
                            "SOS1 constraint violated - more than 1 variable is non-zero")

        # Should pick one variable at its max (10)
        self.assertAlmostEqual(prob.objective.value(), 10.0, places=4)

    def test_sos2_solver_integration(self):
        """Test that SOS2 constraint is enforced by the solver"""
        from pulp import PULP_CBC_CMD

        # Skip if CBC is not available
        solver = PULP_CBC_CMD(msg=0)
        if not solver.available():
            self.skipTest("CBC solver not available")

        # Create a maximization problem
        prob = LpProblem("test_sos2_solve", LpMaximize)
        y1 = LpVariable("y1", lowBound=0, upBound=10)
        y2 = LpVariable("y2", lowBound=0, upBound=10)
        y3 = LpVariable("y3", lowBound=0, upBound=10)

        # Maximize sum
        prob += y1 + y2 + y3, "objective"

        # Add SOS2 - at most two consecutive can be non-zero
        prob.addSOS2([y1, y2, y3], name="sos2_constraint")

        # Solve
        prob.solve(solver)

        # Check at most 2 variables are non-zero
        non_zero_vars = [(i, v.varValue) for i, v in enumerate([y1, y2, y3])
                        if v.varValue and v.varValue > 0.001]
        self.assertLessEqual(len(non_zero_vars), 2,
                           "SOS2 constraint violated - more than 2 variables are non-zero")

        # If 2 are non-zero, they must be consecutive
        if len(non_zero_vars) == 2:
            indices = sorted([i for i, _ in non_zero_vars])
            self.assertEqual(indices[1] - indices[0], 1,
                           "SOS2 constraint violated - non-consecutive variables are non-zero")

        # Should pick two consecutive variables at max (20)
        self.assertAlmostEqual(prob.objective.value(), 20.0, places=4)

    def test_sos2_piecewise_linear(self):
        """Test SOS2 for piecewise linear approximation"""
        from pulp import PULP_CBC_CMD

        # Skip if CBC is not available
        solver = PULP_CBC_CMD(msg=0)
        if not solver.available():
            self.skipTest("CBC solver not available")

        # Piecewise linear function example
        prob = LpProblem("piecewise", LpMinimize)

        # Breakpoints
        breakpoints = [0, 10, 20, 30]
        costs = [0, 5, 15, 30]  # Cost at each breakpoint

        # Lambda variables for SOS2
        lambdas = [LpVariable(f"lambda_{i}", lowBound=0, upBound=1)
                  for i in range(len(breakpoints))]

        # Output variables
        x = LpVariable("x", lowBound=0)
        cost = LpVariable("cost", lowBound=0)

        # SOS2 constraint
        prob.addSOS2(lambdas, name="piecewise_sos2")

        # Convexity
        prob += lpSum(lambdas) == 1, "convexity"

        # Define x and cost
        prob += x == lpSum([lambdas[i] * breakpoints[i] for i in range(len(breakpoints))]), "x_def"
        prob += cost == lpSum([lambdas[i] * costs[i] for i in range(len(breakpoints))]), "cost_def"

        # Require x = 15 (between breakpoints 1 and 2)
        prob += x == 15, "target"

        # Minimize cost
        prob += cost, "objective"

        # Solve
        prob.solve(solver)

        # Check solution
        self.assertEqual(prob.status, 1, "Problem should be optimal")
        self.assertAlmostEqual(x.varValue, 15.0, places=4)

        # Cost at x=15 should be interpolated between costs at 10 and 20
        # 15 is halfway between 10 and 20, so cost should be (5+15)/2 = 10
        expected_cost = 5 + (15 - 10) / (20 - 10) * (15 - 5)
        self.assertAlmostEqual(cost.varValue, expected_cost, places=4)


if __name__ == "__main__":
    unittest.main()
