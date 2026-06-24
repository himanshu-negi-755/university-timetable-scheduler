import unittest
import os
import sys

# Ensure project src path is in the sys path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Class, Room, InputData, Schedule, ScheduleEntry
from src.greedy_solver import GreedySolver
from src.graph_engine import GraphEngine
from src.optimizer import DPRoomOptimizer
from src.backtracker import BacktrackingSolver

class TestSchedulerSystem(unittest.TestCase):
    def setUp(self):
        # Set up a small mock dataset for testing
        self.classes = [
            Class(id="CS101", students=100, professor="P1"),
            Class(id="MATH201", students=40, professor="P2"),
            Class(id="PHYS101", students=120, professor="P3"),
            Class(id="CS201", students=50, professor="P1"),   # Conflict: shares P1 with CS101
        ]
        self.rooms = [
            Room(id="R1", capacity=150),
            Room(id="R2", capacity=60),
            Room(id="R3", capacity=30),  # Cannot fit CS101 or PHYS101
        ]
        self.time_slots = ["09:00", "10:00", "11:00"]
        self.student_groups = {
            "G1": ["CS101", "MATH201"],  # Conflict: shares student group
            "G2": ["PHYS101"]
        }
        self.data = InputData(
            classes=self.classes,
            rooms=self.rooms,
            time_slots=self.time_slots,
            student_groups=self.student_groups
        )

    def test_models_constraints(self):
        """Verifies that schedule constraints validation works correctly."""
        schedule = Schedule()
        
        # Test capacity constraint
        cls_large = Class(id="HUGE", students=200, professor="P9")
        self.assertFalse(schedule.is_valid_assignment(cls_large, self.rooms[0], "09:00", {})) # 200 > 150
        
        # Add normal assignment
        cls_ok = self.classes[0] # CS101 (100 students)
        room_ok = self.rooms[0]  # R1 (150 capacity)
        slot = "09:00"
        
        self.assertTrue(schedule.is_valid_assignment(cls_ok, room_ok, slot, self.student_groups))
        
        entry = ScheduleEntry(class_id=cls_ok.id, time_slot=slot, room_id=room_ok.id, wasted_seats=50)
        schedule.add_entry(entry, cls_ok, room_ok, self.student_groups)
        
        # Test double booking of same room in same slot
        cls_other = self.classes[1] # MATH201
        self.assertFalse(schedule.is_valid_assignment(cls_other, room_ok, slot, self.student_groups))
        
        # Test room booking is free in a different slot
        self.assertTrue(schedule.is_valid_assignment(cls_other, room_ok, "10:00", self.student_groups))
        
        # Test professor double-booking
        cls_same_prof = self.classes[3] # CS201 (P1, same as CS101)
        room_other = self.rooms[1]      # R2
        self.assertFalse(schedule.is_valid_assignment(cls_same_prof, room_other, slot, self.student_groups))
        
        # Test student group double-booking
        # G1 contains CS101 and MATH201. CS101 is scheduled at 09:00.
        # Thus, MATH201 cannot be scheduled at 09:00.
        self.assertFalse(schedule.is_valid_assignment(cls_other, room_other, slot, self.student_groups))

    def test_greedy_solver(self):
        """Verifies greedy solver completes scheduling and respects constraints."""
        solver = GreedySolver(self.data)
        schedule = solver.solve()
        
        # Verify classes scheduled don't violate professor constraints
        prof_slots = {}
        for entry in schedule.entries.values():
            cls = self.data.class_map[entry.class_id]
            key = (cls.professor, entry.time_slot)
            self.assertNotIn(key, prof_slots)
            prof_slots[key] = entry.class_id
            
        # Verify rooms are not double-booked
        room_slots = {}
        for entry in schedule.entries.values():
            key = (entry.room_id, entry.time_slot)
            self.assertNotIn(key, room_slots)
            room_slots[key] = entry.class_id
            
        # Verify student groups do not double-book
        for group, cids in self.data.student_groups.items():
            group_slots = set()
            for entry in schedule.entries.values():
                if entry.class_id in cids:
                    self.assertNotIn(entry.time_slot, group_slots)
                    group_slots.add(entry.time_slot)

    def test_graph_engine_welsh_powell(self):
        """Verifies conflict graph and Welsh-Powell coloring results."""
        engine = GraphEngine(self.data)
        
        # Check conflict graph edges
        # CS101 and CS201 share prof P1 -> edge
        self.assertIn("CS201", engine.graph["CS101"])
        # CS101 and MATH201 share student group G1 -> edge
        self.assertIn("MATH201", engine.graph["CS101"])
        # PHYS101 has no conflicts
        self.assertEqual(len(engine.graph["PHYS101"]), 0)
        
        colors = engine.welsh_powell_color()
        
        # Check coloring constraints (conflicting classes must have different colors)
        self.assertNotEqual(colors["CS101"], colors["CS201"])
        self.assertNotEqual(colors["CS101"], colors["MATH201"])

    def test_dp_room_optimizer(self):
        """Verifies that the DP Optimizer minimizes room capacity waste."""
        classes = [
            Class(id="C1", students=45, professor="P1"),
            Class(id="C2", students=90, professor="P2"),
            Class(id="C3", students=120, professor="P3"),
        ]
        rooms = [
            Room(id="R1", capacity=100),
            Room(id="R2", capacity=50),
            Room(id="R3", capacity=150),
        ]
        
        assignments, unscheduled = DPRoomOptimizer.optimize_room_allocation(classes, rooms)
        
        # Assertions
        self.assertEqual(len(unscheduled), 0)
        # Optimal assignment to minimize waste:
        # C1 (45) -> R2 (50) [waste: 5]
        # C2 (90) -> R1 (100) [waste: 10]
        # C3 (120) -> R3 (150) [waste: 30]
        # Total waste: 45. Any other mapping (like C1->R1, C2->R3) would waste more capacity.
        self.assertEqual(assignments["C1"].id, "R2")
        self.assertEqual(assignments["C2"].id, "R1")
        self.assertEqual(assignments["C3"].id, "R3")
        
        # Test when classes don't fit
        large_class = Class(id="C4", students=200, professor="P4")
        assignments2, unscheduled2 = DPRoomOptimizer.optimize_room_allocation([large_class], rooms)
        self.assertIn(large_class, unscheduled2)

    def test_backtracking_solver(self):
        """Verifies that BacktrackingSolver finds solutions and applies heuristics."""
        solver = BacktrackingSolver(self.data)
        schedule = solver.solve()
        
        # Verify the backtrack schedule is valid
        # All classes in setup should be schedulable
        self.assertEqual(len(schedule.entries) + len(schedule.unscheduled), len(self.classes))
        
        for entry in schedule.entries.values():
            cls = self.data.class_map[entry.class_id]
            room = self.data.room_map[entry.room_id]
            self.assertTrue(room.capacity >= cls.students)

    def test_backtracking_best_effort(self):
        """Verifies that BacktrackingSolver returns best-effort schedules for impossible layouts."""
        # Create an impossible dataset (3 large classes, but only 1 room that fits them, and 1 slot)
        impossible_classes = [
            Class(id="CX1", students=100, professor="P1"),
            Class(id="CX2", students=100, professor="P2"),
            Class(id="CX3", students=100, professor="P3"),
        ]
        impossible_rooms = [
            Room(id="R_BIG", capacity=120)
        ]
        impossible_slots = ["09:00"]
        
        data = InputData(
            classes=impossible_classes,
            rooms=impossible_rooms,
            time_slots=impossible_slots,
            student_groups={}
        )
        
        solver = BacktrackingSolver(data)
        schedule = solver.solve()
        
        # Out of 3, only 1 should be scheduled because only 1 room and 1 slot exist
        self.assertEqual(len(schedule.entries), 1)
        self.assertEqual(len(schedule.unscheduled), 2)

if __name__ == '__main__':
    unittest.main()
