from dataclasses import dataclass, field
from typing import Dict, List, Set, Optional

@dataclass(frozen=True)
class Class:
    """Represents a university class to be scheduled."""
    id: str
    students: int
    professor: str

@dataclass(frozen=True)
class Room:
    """Represents a classroom with a specific seating capacity."""
    id: str
    capacity: int

@dataclass(frozen=True)
class ScheduleEntry:
    """Represents a successful scheduling assignment for a class."""
    class_id: str
    time_slot: str
    room_id: str
    wasted_seats: int

@dataclass
class Schedule:
    """
    Represents the complete timetable schedule.
    Provides methods to validate constraints and track current allocations.
    """
    # Mapping of class_id -> ScheduleEntry
    entries: Dict[str, ScheduleEntry] = field(default_factory=dict)
    # Set of classes that couldn't be scheduled
    unscheduled: Set[str] = field(default_factory=set)
    
    # Internal index structures for fast O(1) constraint checks
    _room_bookings: Dict[str, Dict[str, str]] = field(default_factory=dict)       # {room_id: {time_slot: class_id}}
    _prof_bookings: Dict[str, Dict[str, str]] = field(default_factory=dict)       # {prof_id: {time_slot: class_id}}
    _group_bookings: Dict[str, Dict[str, str]] = field(default_factory=dict)      # {group_name: {time_slot: class_id}}
    
    def add_entry(self, entry: ScheduleEntry, cls: Class, room: Room, student_groups: Dict[str, List[str]]) -> None:
        """
        Adds a scheduling entry and updates indexing structures.
        Does not perform validation; validation should be done using is_valid_assignment first.
        """
        self.entries[entry.class_id] = entry
        
        # Update room booking
        if room.id not in self._room_bookings:
            self._room_bookings[room.id] = {}
        self._room_bookings[room.id][entry.time_slot] = entry.class_id
        
        # Update professor booking
        if cls.professor not in self._prof_bookings:
            self._prof_bookings[cls.professor] = {}
        self._prof_bookings[cls.professor][entry.time_slot] = entry.class_id
        
        # Update student group bookings
        for group, classes in student_groups.items():
            if cls.id in classes:
                if group not in self._group_bookings:
                    self._group_bookings[group] = {}
                self._group_bookings[group][entry.time_slot] = entry.class_id
                
        # Remove from unscheduled if it was there
        if cls.id in self.unscheduled:
            self.unscheduled.remove(cls.id)

    def remove_entry(self, class_id: str, cls: Class, room_id: str, time_slot: str, student_groups: Dict[str, List[str]]) -> None:
        """Removes a scheduling entry and cleans up index structures (used during backtracking)."""
        if class_id in self.entries:
            del self.entries[class_id]
            
        if room_id in self._room_bookings and time_slot in self._room_bookings[room_id]:
            del self._room_bookings[room_id][time_slot]
            
        if cls.professor in self._prof_bookings and time_slot in self._prof_bookings[cls.professor]:
            del self._prof_bookings[cls.professor][time_slot]
            
        for group, classes in student_groups.items():
            if cls.id in classes:
                if group in self._group_bookings and time_slot in self._group_bookings[group]:
                    del self._group_bookings[group][time_slot]
                    
        self.unscheduled.add(class_id)

    def is_valid_assignment(self, cls: Class, room: Room, time_slot: str, student_groups: Dict[str, List[str]]) -> bool:
        """
        Verifies if assigning a class to a room at a given time slot satisfies all constraints.
        Returns True if valid, False otherwise.
        """
        # Constraint 4: Every class must fit within room capacity.
        if cls.students > room.capacity:
            return False
            
        # Constraint 3: No room can be double-booked.
        if room.id in self._room_bookings and time_slot in self._room_bookings[room.id]:
            return False
            
        # Constraint 1: No professor can teach two classes at the same time.
        if cls.professor in self._prof_bookings and time_slot in self._prof_bookings[cls.professor]:
            return False
            
        # Constraint 2: No student group can attend two classes at the same time.
        for group, classes in student_groups.items():
            if cls.id in classes:
                if group in self._group_bookings and time_slot in self._group_bookings[group]:
                    return False
                    
        return True

    def get_total_waste(self) -> int:
        """Calculates the total wasted capacity across all scheduled rooms."""
        return sum(entry.wasted_seats for entry in self.entries.values())

    def format_output(self, all_class_ids: List[str]) -> str:
        """Formats the schedule details according to the required output specifications."""
        lines = []
        for class_id in all_class_ids:
            if class_id in self.entries:
                entry = self.entries[class_id]
                waste = entry.wasted_seats
                if waste == 0:
                    lines.append(f"Scheduled {class_id} {entry.time_slot} {entry.room_id} Perfect Fit")
                else:
                    lines.append(f"Scheduled {class_id} {entry.time_slot} {entry.room_id} Waste {waste} Seats")
            else:
                lines.append(f"Unscheduled {class_id}")
        return "\n".join(lines)


@dataclass
class InputData:
    """Container for data loaded from constraints.json."""
    classes: List[Class]
    rooms: List[Room]
    time_slots: List[str]
    student_groups: Dict[str, List[str]]
    
    # Fast lookups
    class_map: Dict[str, Class] = field(init=False)
    room_map: Dict[str, Room] = field(init=False)
    
    def __post_init__(self) -> None:
        self.class_map = {c.id: c for c in self.classes}
        self.room_map = {r.id: r for r in self.rooms}
