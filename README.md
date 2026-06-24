# AI-Optimized University Timetable Scheduling System

An academic-grade, modular Python implementation of a university timetable scheduling system. The system assigns classes to rooms and time slots while satisfying multiple operational constraints, minimizing room capacity waste, and identifying scheduling conflicts.

This system is built as a multi-stage solver, comparing four algorithmic paradigms:
1. **Stage 1: Greedy Scheduling** (Largest first, best-fit slot/room).
2. **Stage 2: Graph Theory Scheduling** (Welsh-Powell Graph Coloring for time slots).
3. **Stage 3: Dynamic Programming (DP) Room Allocation** (Lexicographical maximization of scheduling and minimization of seat waste).
4. **Stage 4: Recursive Backtracking with Pruning** (Constraint Satisfaction Problem (CSP) formulation using MRV, Degree Heuristic, LCV, and Forward Checking).

---

## Project Structure

```
project/
│
├── data/
│   └── constraints.json      # JSON constraint configuration file
│
├── src/
│   ├── models.py             # Domain models (Class, Room, Schedule, ScheduleEntry)
│   ├── greedy_solver.py      # Stage 1 Greedy Solver
│   ├── graph_engine.py       # Stage 2 Welsh-Powell Graph Engine
│   ├── optimizer.py          # Stage 3 Dynamic Programming Room Optimizer
│   ├── backtracker.py        # Stage 4 Recursive Backtracking Solver
│   └── main.py               # Main CLI and Comparison Entrypoint
│
├── tests/
│   └── test_scheduler.py     # Unit test suite
│
└── README.md                 # Project README documentation
```

---

## Features

- **Hard Constraints Resolved**:
  - No professor can teach two classes at the same time.
  - No student group can attend two classes at the same time.
  - No room can be double-booked.
  - Every class must fit within room capacity.
- **Optimization Objective**:
  - Minimize wasted room capacity (wasted seats).
- **Diagnostics**:
  - Full conflict reporting for unscheduled classes.
  - Best-effort fallback scheduling when complete allocation is mathematically impossible.

---

## Installation & Setup

This project uses only the **Python Standard Library** (Python 3.7+) and has no third-party dependencies (no pip install required).

### Prerequisites
- Python 3.7 or higher installed on your system.

---

## Running the Application

### 1. Execute the main scheduling CLI:
Navigate to the root directory and run the main entry point:
```bash
python src/main.py
```

### 2. Run the automated unit tests:
To execute the comprehensive unit test suite, run:
```bash
python -m unittest tests/test_scheduler.py
```

