import copy
from typing import Dict, List, Set, Tuple, Optional
from src.models import InputData, Schedule, ScheduleEntry, Class, Room

class BacktrackingSolver:
    """
    Implements Stage 4: Recursive Backtracking Solver.
    
    Features:
    - Resolves difficult scheduling conflicts using depth-first search.
    - MRV (Minimum Remaining Values) heuristic: Picks the unassigned class with the fewest valid slot/room choices.
    - Degree Heuristic (Tie-breaker): Picks the class with the most conflict edges in the graph.
    - LCV (Least Constraining Value) / Best-Fit heuristic: Tries rooms that minimize capacity waste first.
    - Forward Checking: Prunes search branches early if any remaining class has zero valid choices left.
    - Best-Effort Fallback: Tracks the globally best schedule found and returns it if a complete solution is impossible.
    - Step Limiter: Prevents infinite loops or excessive computation times on large or unsolvable schedules.
    """
    def __init__(self, data: InputData, max_steps: int = 5000):
        self.data = data
        self.max_steps = max_steps
        self.steps = 0
        self.conflict_degrees: Dict[str, int] = {}
        self._calculate_conflict_degrees()

    def _calculate_conflict_degrees(self) -> None:
        """Calculates the number of conflicting classes (degree in conflict graph) for each class."""
        classes = self.data.classes
        for c1 in classes:
            degree = 0
            for c2 in classes:
                if c1.id == c2.id:
                    continue
                same_prof = (c1.professor == c2.professor)
                shared_group = False
                for group, cls_list in self.data.student_groups.items():
                    if c1.id in cls_list and c2.id in cls_list:
                        shared_group = True
                        break
                if same_prof or shared_group:
                    degree += 1
            self.conflict_degrees[c1.id] = degree

    def _copy_schedule(self, sched: Schedule) -> Schedule:
        """Creates a deep copy of the schedule for saving the best-effort state."""
        new_sched = Schedule()
        new_sched.entries = dict(sched.entries)
        new_sched.unscheduled = set(sched.unscheduled)
        new_sched._room_bookings = {r: dict(slots) for r, slots in sched._room_bookings.items()}
        new_sched._prof_bookings = {p: dict(slots) for p, slots in sched._prof_bookings.items()}
        new_sched._group_bookings = {g: dict(slots) for g, slots in sched._group_bookings.items()}
        return new_sched

    def _get_valid_options(self, cls: Class, schedule: Schedule) -> List[Tuple[str, Room]]:
        """Returns list of valid (time_slot, room) pairs for a class under the current schedule."""
        options = []
        for slot in self.data.time_slots:
            for room in self.data.rooms:
                if schedule.is_valid_assignment(cls, room, slot, self.data.student_groups):
                    options.append((slot, room))
        return options

    def _select_mrv_class(self, unassigned: Set[str], schedule: Schedule) -> Class:
        """
        Selects the next class to assign using the Minimum Remaining Values (MRV) heuristic.
        Breaks ties using the Degree Heuristic, then class size (descending).
        """
        best_cls: Optional[Class] = None
        min_remaining = float('inf')
        
        for cid in unassigned:
            cls = self.data.class_map[cid]
            # Count valid options remaining
            options_count = len(self._get_valid_options(cls, schedule))
            
            # MRV comparison
            if options_count < min_remaining:
                min_remaining = options_count
                best_cls = cls
            elif options_count == min_remaining:
                # Tie-breakers: Higher degree first, then larger class size
                curr_degree = self.conflict_degrees[cls.id]
                best_degree = self.conflict_degrees[best_cls.id] if best_cls else -1
                
                if curr_degree > best_degree:
                    best_cls = cls
                elif curr_degree == best_degree:
                    if best_cls is None or cls.students > best_cls.students:
                        best_cls = cls
                        
        return best_cls  # type: ignore

    def _forward_checking(self, unassigned: Set[str], schedule: Schedule) -> bool:
        """
        Performs forward checking.
        Returns False if any unassigned class has 0 valid options remaining, True otherwise.
        """
        for cid in unassigned:
            cls = self.data.class_map[cid]
            if len(self._get_valid_options(cls, schedule)) == 0:
                return False
        return True

    def solve(self) -> Schedule:
        """
        Runs the backtracking search.
        Returns the best schedule found (complete if possible, best-effort otherwise).
        """
        self.steps = 0
        schedule = Schedule()
        
        # Preprocessing: Identify classes that cannot fit in ANY room capacity
        max_room_capacity = max((r.capacity for r in self.data.rooms), default=0)
        search_classes: Set[str] = set()
        
        for cls in self.data.classes:
            if cls.students > max_room_capacity:
                schedule.unscheduled.add(cls.id)
            else:
                search_classes.add(cls.id)
                
        best_schedule = self._copy_schedule(schedule)
        
        def backtrack(unassigned: Set[str]) -> bool:
            nonlocal best_schedule
            self.steps += 1
            
            # Base Case: All classes processed
            if not unassigned:
                best_schedule = self._copy_schedule(schedule)
                return True
                
            if self.steps >= self.max_steps:
                return False
                
            # Select class to schedule
            cls = self._select_mrv_class(unassigned, schedule)
            options = self._get_valid_options(cls, schedule)
            
            # Sort options by room capacity waste ascending (Least Constraining Value / Best-Fit)
            options.sort(key=lambda opt: opt[1].capacity - cls.students)
            
            for slot, room in options:
                # Make assignment
                wasted = room.capacity - cls.students
                entry = ScheduleEntry(
                    class_id=cls.id,
                    time_slot=slot,
                    room_id=room.id,
                    wasted_seats=wasted
                )
                schedule.add_entry(entry, cls, room, self.data.student_groups)
                
                # Update best-effort tracker if we scheduled more classes
                current_scheduled = len(schedule.entries)
                best_scheduled = len(best_schedule.entries)
                
                if current_scheduled > best_scheduled:
                    best_schedule = self._copy_schedule(schedule)
                elif current_scheduled == best_scheduled:
                    if schedule.get_total_waste() < best_schedule.get_total_waste():
                        best_schedule = self._copy_schedule(schedule)
                
                # Forward Checking: recursion only if no unassigned class is left with 0 options
                remaining = unassigned - {cls.id}
                if self._forward_checking(remaining, schedule):
                    if backtrack(remaining):
                        return True
                        
                # Backtrack
                schedule.remove_entry(cls.id, cls, room.id, slot, self.data.student_groups)
                
            # If we couldn't schedule the class, we also explore the branch where we leave it unscheduled
            # to support best-effort results when a 100% solution is impossible.
            schedule.unscheduled.add(cls.id)
            remaining = unassigned - {cls.id}
            
            # Forward check still applies to remaining classes
            if self._forward_checking(remaining, schedule):
                backtrack(remaining)
                
            # Clean up unscheduled state for backtracking up the call stack
            schedule.unscheduled.remove(cls.id)
            return False

        # Start search
        backtrack(search_classes)
        
        # Ensure all classes not in entries are in unscheduled for the final returned schedule
        for cls in self.data.classes:
            if cls.id not in best_schedule.entries:
                best_schedule.unscheduled.add(cls.id)
                
        return best_schedule
