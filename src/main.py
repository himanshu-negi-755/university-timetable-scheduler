import os
import sys
import json
import time
from typing import Dict, List, Set, Tuple

# Adjust python path if necessary to find modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Class, Room, InputData, Schedule, ScheduleEntry
from src.greedy_solver import GreedySolver
from src.graph_engine import GraphEngine
from src.optimizer import DPRoomOptimizer
from src.backtracker import BacktrackingSolver

def load_constraints(filepath: str) -> InputData:
    """Loads and validates constraints from a JSON file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Constraints file not found at: {filepath}")
        
    with open(filepath, 'r') as f:
        data = json.load(f)
        
    classes = [
        Class(id=c['id'], students=c['students'], professor=c['professor'])
        for c in data['classes']
    ]
    rooms = [
        Room(id=r['id'], capacity=r['capacity'])
        for r in data['rooms']
    ]
    time_slots = data['time_slots']
    student_groups = data['student_groups']
    
    return InputData(
        classes=classes,
        rooms=rooms,
        time_slots=time_slots,
        student_groups=student_groups
    )

def solve_graph_theory_dp(data: InputData) -> Schedule:
    """
    Stage 3: Integrates Graph Coloring (Stage 2) with DP Room Allocation (Stage 3).
    Groups classes by colors (time slots) and applies DP optimization 
    to allocate rooms in each time slot to minimize capacity waste.
    """
    engine = GraphEngine(data)
    colors = engine.welsh_powell_color()
    
    schedule = Schedule()
    color_groups: Dict[int, List[str]] = {}
    for cls_id, color in colors.items():
        if color not in color_groups:
            color_groups[color] = []
        color_groups[color].append(cls_id)
        
    time_slots = data.time_slots
    num_slots = len(time_slots)
    
    for color, class_ids in color_groups.items():
        if color >= num_slots:
            for cid in class_ids:
                schedule.unscheduled.add(cid)
            continue
            
        slot = time_slots[color]
        slot_classes = [data.class_map[cid] for cid in class_ids]
        
        # Optimize room allocation using DP for this time slot
        # (All rooms are available to be assigned to at most one class in this slot)
        assignments, unscheduled = DPRoomOptimizer.optimize_room_allocation(
            slot_classes, data.rooms
        )
        
        for cid, room in assignments.items():
            cls = data.class_map[cid]
            wasted = room.capacity - cls.students
            entry = ScheduleEntry(
                class_id=cid,
                time_slot=slot,
                room_id=room.id,
                wasted_seats=wasted
            )
            schedule.add_entry(entry, cls, room, data.student_groups)
            
        for cls in unscheduled:
            schedule.unscheduled.add(cls.id)
            
    return schedule

def run_solver(name: str, solver_func, all_class_ids: List[str]) -> Tuple[Schedule, float]:
    """Runs a solver function, measures execution time, and displays outputs."""
    print("=" * 60)
    print(f" RUNNING: {name}")
    print("=" * 60)
    
    start_time = time.perf_counter()
    schedule = solver_func()
    elapsed = (time.perf_counter() - start_time) * 1000  # in ms
    
    output = schedule.format_output(all_class_ids)
    print(output)
    print("-" * 60)
    print(f"Scheduled: {len(schedule.entries)}/{len(all_class_ids)}")
    print(f"Total Room Capacity Waste: {schedule.get_total_waste()} Seats")
    print(f"Execution Time: {elapsed:.3f} ms")
    print("\n")
    return schedule, elapsed

def main() -> None:
    # Determine constraints filepath
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    constraints_path = os.path.join(base_dir, 'data', 'constraints.json')
    
    print("AI-Optimized University Timetable Scheduling System")
    print(f"Loading constraints from: {constraints_path}\n")
    
    try:
        data = load_constraints(constraints_path)
    except Exception as e:
        print(f"Error loading constraints: {e}", file=sys.stderr)
        sys.exit(1)
        
    all_class_ids = [c.id for c in data.classes]
    
    # Track statistics for comparison
    stats: Dict[str, dict] = {}
    
    # Stage 1: Greedy
    greedy_solver = GreedySolver(data)
    sched_greedy, time_greedy = run_solver(
        "Stage 1: Greedy Scheduling Solver",
        greedy_solver.solve,
        all_class_ids
    )
    stats["Stage 1: Greedy"] = {
        "scheduled": len(sched_greedy.entries),
        "waste": sched_greedy.get_total_waste(),
        "time": time_greedy
    }
    
    # Stage 2: Graph Theory (Welsh-Powell + Greedy Rooms)
    graph_solver = GraphEngine(data)
    sched_graph, time_graph = run_solver(
        "Stage 2: Graph Theory Solver (Welsh-Powell + Greedy Room Matching)",
        graph_solver.solve,
        all_class_ids
    )
    stats["Stage 2: Graph Engine"] = {
        "scheduled": len(sched_graph.entries),
        "waste": sched_graph.get_total_waste(),
        "time": time_graph
    }
    
    # Stage 3: Graph Theory + DP Optimizer (Welsh-Powell + DP Rooms)
    sched_graph_dp, time_graph_dp = run_solver(
        "Stage 3: Graph Engine + DP Room Allocation Optimizer",
        lambda: solve_graph_dp_wrapper(data),
        all_class_ids
    )
    stats["Stage 3: Graph + DP Room Allocation"] = {
        "scheduled": len(sched_graph_dp.entries),
        "waste": sched_graph_dp.get_total_waste(),
        "time": time_graph_dp
    }
    
    # Stage 4: Recursive Backtracking
    backtracker = BacktrackingSolver(data)
    sched_backtrack, time_backtrack = run_solver(
        "Stage 4: Recursive Backtracking Solver (MRV + LCV + Forward Checking)",
        backtracker.solve,
        all_class_ids
    )
    stats["Stage 4: Backtracking Solver"] = {
        "scheduled": len(sched_backtrack.entries),
        "waste": sched_backtrack.get_total_waste(),
        "time": time_backtrack
    }
    
    # Comparative Report
    print("=" * 60)
    print(" ALGORITHMIC COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Algorithm':<40} | {'Scheduled':<10} | {'Waste (Seats)':<14} | {'Time (ms)':<10}")
    print("-" * 83)
    for name, data_stats in stats.items():
        print(
            f"{name:<40} | "
            f"{data_stats['scheduled']:^10} | "
            f"{data_stats['waste']:^14} | "
            f"{data_stats['time']:^10.3f}"
        )
    print("=" * 83)

def solve_graph_dp_wrapper(data: InputData) -> Schedule:
    """Wrapper to handle the DP Room allocation for Graph Engine."""
    return solve_graph_theory_dp(data)

if __name__ == '__main__':
    main()
