"""Formaliser's Gauntlet solver model.

Instance: FG-A095B623CB
Solver: SciPy scipy.optimize.milp (HiGHS mixed-integer optimizer)

Reconciliation from the authoritative prose brief:
- Section E is guidance, not a hard constraint.
- Section E2 requires exactly 3 jobs on M1.
- Section G waives Section F, so J9 remains eligible for M2 and M5.
  This intentionally corrects the stale data export, which listed J9 only on M2.

Run with: python -m pip install scipy && python model.py
"""

from collections import Counter
import json
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

INSTANCE = "FG-A095B623CB"
JOBS = [f"J{i}" for i in range(1, 19)]
LINES = [f"M{i}" for i in range(1, 7)]

# cost[job][line index M1..M6], copied from the prose brief.
COST = {
    "J1":  [1, 9, 10, 12, 8, 7],
    "J2":  [12, 12, 8, 11, 1, 12],
    "J3":  [8, 9, 11, 11, 11, 2],
    "J4":  [1, 12, 9, 9, 9, 9],
    "J5":  [1, 9, 12, 11, 9, 9],
    "J6":  [10, 9, 11, 9, 1, 8],
    "J7":  [13, 1, 8, 7, 10, 10],
    "J8":  [13, 9, 10, 13, 7, 1],
    "J9":  [9, 11, 12, 9, 1, 8],
    "J10": [12, 13, 13, 12, 1, 10],
    "J11": [12, 8, 2, 10, 10, 12],
    "J12": [11, 10, 9, 10, 1, 2],
    "J13": [8, 2, 8, 12, 9, 7],
    "J14": [8, 7, 1, 8, 12, 13],
    "J15": [10, 9, 7, 2, 7, 10],
    "J16": [11, 11, 7, 3, 8, 11],
    "J17": [11, 3, 11, 12, 13, 11],
    "J18": [7, 13, 1, 12, 13, 8],
}

# Section B, as governed by Section G (J9 includes M5).
ELIGIBLE = {
    "J1":  ["M1", "M4"],
    "J2":  ["M2", "M3", "M5", "M6"],
    "J3":  ["M1", "M4", "M5", "M6"],
    "J4":  ["M1", "M2", "M5", "M6"],
    "J5":  ["M1", "M3"],
    "J6":  ["M3", "M5"],
    "J7":  ["M2", "M3", "M5", "M6"],
    "J8":  ["M3", "M4", "M5", "M6"],
    "J9":  ["M2", "M5"],  # Section G explicitly waives Section F.
    "J10": ["M3", "M5", "M6"],
    "J11": ["M1", "M2", "M3", "M6"],
    "J12": ["M5", "M6"],
    "J13": ["M1", "M2", "M3", "M4"],
    "J14": ["M1", "M3"],
    "J15": ["M1", "M2", "M4", "M5"],
    "J16": ["M1", "M4"],
    "J17": ["M1", "M2", "M3", "M4"],
    "J18": ["M2", "M3", "M5", "M6"],
}

CAPACITY = 4
EXACT_M1_COUNT = 3
OBJECTIVE_TARGET = 27
CONFLICTS = [
    ("J1", "J7"),
    ("J18", "J4"),
    ("J12", "J4"),
    ("J10", "J12"),
    ("J16", "J3"),
]
# First job must be on a strictly higher-priority line (lower number).
PRECEDENCE = [
    ("J1", "J16"),
    ("J15", "J9"),
    ("J18", "J15"),
    ("J10", "J8"),
]


def solve():
    # Binary x[j,m] = 1 iff job j is assigned to line m.
    var_index = {
        (job, line): ji * len(LINES) + li
        for ji, job in enumerate(JOBS)
        for li, line in enumerate(LINES)
    }
    n_vars = len(JOBS) * len(LINES)
    objective = np.array(
        [COST[job][li] for job in JOBS for li in range(len(LINES))],
        dtype=float,
    )

    lower_bounds = np.zeros(n_vars)
    upper_bounds = np.ones(n_vars)
    for job in JOBS:
        for line in LINES:
            if line not in ELIGIBLE[job]:
                upper_bounds[var_index[(job, line)]] = 0

    rows, lower, upper = [], [], []

    # Every job is assigned to exactly one eligible line.
    for job in JOBS:
        row = np.zeros(n_vars)
        for line in LINES:
            row[var_index[(job, line)]] = 1
        rows.append(row)
        lower.append(1)
        upper.append(1)

    # No line runs more than four jobs.
    for line in LINES:
        row = np.zeros(n_vars)
        for job in JOBS:
            row[var_index[(job, line)]] = 1
        rows.append(row)
        lower.append(0)
        upper.append(CAPACITY)

    # M1 runs exactly three jobs (not merely at most or at least three).
    row = np.zeros(n_vars)
    for job in JOBS:
        row[var_index[(job, "M1")]] = 1
    rows.append(row)
    lower.append(EXACT_M1_COUNT)
    upper.append(EXACT_M1_COUNT)

    # Separated job pairs cannot share any line.
    for job_a, job_b in CONFLICTS:
        for line in LINES:
            row = np.zeros(n_vars)
            row[var_index[(job_a, line)]] = 1
            row[var_index[(job_b, line)]] = 1
            rows.append(row)
            lower.append(-np.inf)
            upper.append(1)

    # Strict tier precedence: tier(job_a) + 1 <= tier(job_b).
    for job_a, job_b in PRECEDENCE:
        row = np.zeros(n_vars)
        for tier, line in enumerate(LINES, start=1):
            row[var_index[(job_a, line)]] += tier
            row[var_index[(job_b, line)]] -= tier
        rows.append(row)
        lower.append(-np.inf)
        upper.append(-1)

    matrix = lil_matrix(np.vstack(rows)).tocsr()
    result = milp(
        c=objective,
        integrality=np.ones(n_vars),
        bounds=Bounds(lower_bounds, upper_bounds),
        constraints=LinearConstraint(matrix, np.array(lower), np.array(upper)),
    )

    if not result.success or result.x is None:
        raise RuntimeError(f"MILP solver did not find an optimum: {result.message}")

    assignment = {}
    for job in JOBS:
        chosen = [
            line for line in LINES
            if result.x[var_index[(job, line)]] > 0.5
        ]
        if len(chosen) != 1:
            raise AssertionError(f"{job} does not have exactly one assigned line: {chosen}")
        assignment[job] = chosen[0]

    total_cost = sum(COST[job][LINES.index(assignment[job])] for job in JOBS)

    # Independent post-solve verification of every rule in the prose brief.
    assert all(assignment[j] in ELIGIBLE[j] for j in JOBS)
    counts = Counter(assignment.values())
    assert all(counts[line] <= CAPACITY for line in LINES)
    assert counts["M1"] == EXACT_M1_COUNT
    assert all(assignment[a] != assignment[b] for a, b in CONFLICTS)
    assert all(int(assignment[a][1:]) < int(assignment[b][1:]) for a, b in PRECEDENCE)
    assert total_cost <= OBJECTIVE_TARGET
    assert abs(float(result.fun) - total_cost) < 1e-8

    return {
        "instance": INSTANCE,
        "assignment": assignment,
        "objective": total_cost,
        "line_counts": {line: counts[line] for line in LINES},
        "solver_status": result.message,
        "verified": True,
    }


if __name__ == "__main__":
    print(json.dumps(solve(), indent=2))
