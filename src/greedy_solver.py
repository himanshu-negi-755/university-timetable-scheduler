from typing import List
from src.models import InputData, Schedule, ScheduleEntry, Class, Room

class GreedySolver:
    """
    Implements Stage 1: Greedy Scheduling Algorithm.
    
    Strategy:
    - Sort classes by size (students) in descending order (largest classes first).
    - Sort rooms by capacity in ascending order (best-fit room heuristic).
    - For each class, assign the first available time slot and room combination 
      that satisfies all scheduling constraints.
    """
    def __init__(self, data: InputData):
        self.data = data

    def solve(self) -> Schedule:
        schedule = Schedule()
        
        # Sort classes by difficulty: number of students descending
        sorted_classes = sorted(self.data.classes, key=lambda c: c.students, reverse=True)
        
        # Sort rooms by capacity ascending to favor smaller rooms first (minimizes capacity waste)
        sorted_rooms = sorted(self.data.rooms, key=lambda r: r.capacity)
        
        for cls in sorted_classes:
            scheduled = False
            for slot in self.data.time_slots:
                for room in sorted_rooms:
                    # Check if assignment is valid
                    if schedule.is_valid_assignment(cls, room, slot, self.data.student_groups):
                        # Create entry
                        wasted = room.capacity - cls.students
                        entry = ScheduleEntry(
                            class_id=cls.id,
                            time_slot=slot,
                            room_id=room.id,
                            wasted_seats=wasted
                        )
                        schedule.add_entry(entry, cls, room, self.data.student_groups)
                        scheduled = True
                        break # Move to next class once scheduled
                if scheduled:
                    break
            
            if not scheduled:
                # Class couldn't be scheduled under any slot/room combination
                schedule.unscheduled.add(cls.id)
                
        return schedule
