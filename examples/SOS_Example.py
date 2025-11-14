"""
Special Ordered Sets (SOS) Example for PuLP

This example demonstrates the use of SOS1 and SOS2 constraints in PuLP.

SOS1 (Special Ordered Set of Type 1):
    At most one variable in the set can take a non-zero value.
    Common use: Choosing exactly one option from a discrete set of alternatives.

SOS2 (Special Ordered Set of Type 2):
    At most two variables in the set can take non-zero values, and they must
    be consecutive in the ordering defined by their weights.
    Common use: Piecewise linear approximations of non-linear functions.

Author: PuLP Development Team
"""

from pulp import *

print("=" * 70)
print("SOS1 Example: Facility Location Problem")
print("=" * 70)
print()
print("A company wants to build exactly one warehouse in one of three cities.")
print("Each city has different fixed costs and operational benefits.")
print()

# Create the problem
prob_sos1 = LpProblem("Facility_Location_SOS1", LpMinimize)

# Cities and their costs
cities = ["New_York", "Chicago", "Los_Angeles"]
fixed_costs = {"New_York": 1000000, "Chicago": 800000, "Los_Angeles": 1200000}
operating_costs = {"New_York": 50000, "Chicago": 45000, "Los_Angeles": 55000}

# Binary variables for each city (1 if selected, 0 otherwise)
x = LpVariable.dicts("City", cities, cat=LpBinary)

# Objective: Minimize total cost
prob_sos1 += lpSum([fixed_costs[c] + operating_costs[c] * x[c] for c in cities]), \
              "Total_Cost"

# SOS1 Constraint: At most one city can be selected
# (In this case, we want exactly one, so we also add a sum constraint)
prob_sos1.addSOS1([x[c] for c in cities], name="Choose_One_City")

# Ensure exactly one city is selected
prob_sos1 += lpSum([x[c] for c in cities]) == 1, "Exactly_One_City"

# Solve the problem
prob_sos1.solve()

# Print results
print(f"Status: {LpStatus[prob_sos1.status]}")
print(f"\nSelected City:")
for c in cities:
    if x[c].varValue > 0.5:
        print(f"  {c}: {x[c].varValue}")
        print(f"  Total Cost: ${value(prob_sos1.objective):,.0f}")
print()

print("=" * 70)
print("SOS2 Example: Piecewise Linear Cost Function")
print("=" * 70)
print()
print("A factory's electricity cost has a piecewise linear structure:")
print("  - 0-100 kWh: $0.10 per kWh")
print("  - 100-200 kWh: $0.15 per kWh")
print("  - 200+ kWh: $0.20 per kWh")
print()
print("We model this using SOS2 constraints for piecewise linear approximation.")
print()

# Create the problem
prob_sos2 = LpProblem("Electricity_Cost_SOS2", LpMinimize)

# Breakpoints for the piecewise linear function (kWh)
breakpoints = [0, 100, 200, 300]
n_breakpoints = len(breakpoints)

# Cost at each breakpoint
costs = [
    0,                      # 0 kWh: $0
    100 * 0.10,             # 100 kWh: $10
    100 * 0.10 + 100 * 0.15,  # 200 kWh: $10 + $15 = $25
    100 * 0.10 + 100 * 0.15 + 100 * 0.20  # 300 kWh: $10 + $15 + $20 = $45
]

# Lambda variables for piecewise linear approximation
# Each lambda represents the weight at a breakpoint
lambdas = [LpVariable(f"lambda_{i}", lowBound=0, upBound=1) for i in range(n_breakpoints)]

# The actual electricity consumption (in kWh)
electricity_used = LpVariable("Electricity_kWh", lowBound=0)

# The total cost (approximated piecewise)
total_cost = LpVariable("Total_Cost", lowBound=0)

# SOS2 Constraint: At most two consecutive lambda variables can be non-zero
# This ensures we're interpolating between adjacent breakpoints
prob_sos2.addSOS2(lambdas, name="Piecewise_Linear_SOS2")

# Convexity constraint: Sum of lambdas must equal 1
prob_sos2 += lpSum(lambdas) == 1, "Convexity"

# Define electricity consumption as weighted sum of breakpoints
prob_sos2 += electricity_used == lpSum([lambdas[i] * breakpoints[i]
                                        for i in range(n_breakpoints)]), \
             "Electricity_Definition"

# Define total cost as weighted sum of costs at breakpoints
prob_sos2 += total_cost == lpSum([lambdas[i] * costs[i]
                                  for i in range(n_breakpoints)]), \
             "Cost_Definition"

# Example: We need to use 150 kWh
prob_sos2 += electricity_used == 150, "Required_Consumption"

# Objective: Minimize cost (in this case it's determined by the constraint)
prob_sos2 += total_cost, "Minimize_Cost"

# Solve the problem
prob_sos2.solve()

# Print results
print(f"Status: {LpStatus[prob_sos2.status]}")
print(f"\nElectricity Consumption: {electricity_used.varValue:.2f} kWh")
print(f"Total Cost: ${total_cost.varValue:.2f}")
print(f"\nLambda values (convex combination weights):")
for i, lam in enumerate(lambdas):
    if lam.varValue > 0.001:
        print(f"  lambda_{i} (at {breakpoints[i]} kWh): {lam.varValue:.4f}")

print()
print("Interpretation:")
print(f"  The solution uses a convex combination of breakpoints at {breakpoints[1]} kWh")
print(f"  and {breakpoints[2]} kWh to represent {electricity_used.varValue} kWh.")
print(f"  This is enabled by the SOS2 constraint, which ensures only adjacent")
print(f"  breakpoints are active (have non-zero lambda values).")
print()

print("=" * 70)
print("SOS with Custom Weights Example")
print("=" * 70)
print()
print("Weights in SOS constraints define the ordering of variables.")
print("This is important for SOS2 where adjacency is based on weight order.")
print()

# Create a simple problem
prob_weights = LpProblem("Custom_Weights_Example", LpMinimize)

# Variables with custom ordering
y1 = LpVariable("y1", lowBound=0, upBound=10)
y2 = LpVariable("y2", lowBound=0, upBound=10)
y3 = LpVariable("y3", lowBound=0, upBound=10)

# Using custom weights (could represent time, distance, preference, etc.)
custom_weights = {y1: 1.5, y2: 3.7, y3: 5.2}

prob_weights.addSOS2(custom_weights, name="Custom_Weight_SOS2")

# Simple objective to prefer larger indices
prob_weights += y1 + 2*y2 + 3*y3, "Objective"

# Must use some amount
prob_weights += y1 + y2 + y3 >= 5, "Minimum_Usage"

prob_weights.solve()

print(f"Status: {LpStatus[prob_weights.status]}")
print(f"\nVariable values:")
print(f"  y1 (weight 1.5): {y1.varValue}")
print(f"  y2 (weight 3.7): {y2.varValue}")
print(f"  y3 (weight 5.2): {y3.varValue}")
print(f"\nNote: Due to SOS2, at most two consecutive variables (by weight order)")
print(f"      can be non-zero.")
print()

print("=" * 70)
print("Example complete!")
print("=" * 70)
