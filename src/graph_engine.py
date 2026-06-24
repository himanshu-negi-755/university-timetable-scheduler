from typing import Dict, List, Set, Tuple
from src.models import InputData, Schedule, ScheduleEntry, Class, Room

class GraphEngine:
    """
    Implements Stage 2: Graph Theory Scheduling.
    
    Strategy:
    - Construct a conflict graph where nodes are classes and edges represent 
      conflicts (same professor OR shared student groups).
    - Color the conflict graph using the Welsh-Powell Graph Coloring algorithm.
    - Map colors (independent sets) to available time slots.
    - Allocate rooms to classes scheduled in the same time slot using a greedy best-fit heuristic.
    """
    def __init__(self, data: InputData):
        self.data = data
        self.graph: Dict[str, Set[str]] = {c.id: set() for c in data.classes}
        self._build_conflict_graph()

    def _build_conflict_graph(self) -> None:
        """Constructs edges between conflicting classes in the graph."""
        classes = self.data.classes
        n = len(classes)
        
        for i in range(n):
            c1 = classes[i]
            for j in range(i + 1, n):
                c2 = classes[j]
                
                # Conflict condition 1: Same professor
                same_prof = (c1.professor == c2.professor)
                
                # Conflict condition 2: Shared student groups
                shared_group = False
                for group, cls_list in self.data.student_groups.items():
                    if c1.id in cls_list and c2.id in cls_list:
                        shared_group = True
                        break
                        
                if same_prof or shared_group:
                    self.graph[c1.id].add(c2.id)
                    self.graph[c2.id].add(c1.id)

    def welsh_powell_color(self) -> Dict[str, int]:
        """
        Applies Welsh-Powell Graph Coloring to the conflict graph.
        Returns a dictionary mapping class IDs to color IDs (0, 1, 2, ...).
        """
        # Step 1: Calculate degree of each node
        degrees = {node: len(neighbors) for node, neighbors in self.graph.items()}
        
        # Step 2: Sort nodes in descending order of degrees
        # (Tie-breaker: node ID to ensure deterministic behavior)
        sorted_nodes = sorted(self.graph.keys(), key=lambda node: (degrees[node], node), reverse=True)
        
        # Step 3: Color nodes
        colors: Dict[str, int] = {}
        current_color = 0
        
        while len(colors) < len(self.graph):
            # Find all nodes that can be colored with current_color
            colored_in_this_round: List[str] = []
            
            for node in sorted_nodes:
                if node in colors:
                    continue
                
                # Check if this node is adjacent to any node already colored with current_color
                can_color = True
                for assigned_node in colored_in_this_round:
                    if assigned_node in self.graph[node]:
                        can_color = False
                        break
                
                if can_color:
                    colors[node] = current_color
                    colored_in_this_round.append(node)
            
            current_color += 1
            
        return colors

    def solve(self) -> Schedule:
        """
        Schedules classes using Graph Coloring and maps them to time slots and rooms.
        """
        schedule = Schedule()
        colors = self.welsh_powell_color()
        
        # Group class IDs by their assigned colors
        color_groups: Dict[int, List[str]] = {}
        for cls_id, color in colors.items():
            if color not in color_groups:
                color_groups[color] = []
            color_groups[color].append(cls_id)
            
        # Map colors to available time slots
        time_slots = self.data.time_slots
        num_slots = len(time_slots)
        
        # Sort rooms by capacity ascending to favor smaller rooms first (greedy best-fit)
        sorted_rooms = sorted(self.data.rooms, key=lambda r: r.capacity)
        
        for color, class_ids in color_groups.items():
            # If colors exceed time slots, these classes are unscheduled
            if color >= num_slots:
                for cid in class_ids:
                    schedule.unscheduled.add(cid)
                continue
                
            slot = time_slots[color]
            
            # Sort classes in this slot by size descending to schedule larger classes first
            slot_classes = [self.data.class_map[cid] for cid in class_ids]
            slot_classes.sort(key=lambda c: c.students, reverse=True)
            
            # Allocate rooms for classes scheduled in this time slot
            # Note: since they are in the same time slot, each room can be used at most once.
            available_rooms_for_slot = list(sorted_rooms)
            
            for cls in slot_classes:
                assigned = False
                for r in available_rooms_for_slot:
                    if schedule.is_valid_assignment(cls, r, slot, self.data.student_groups):
                        # Create entry
                        wasted = r.capacity - cls.students
                        entry = ScheduleEntry(
                            class_id=cls.id,
                            time_slot=slot,
                            room_id=r.id,
                            wasted_seats=wasted
                        )
                        schedule.add_entry(entry, cls, r, self.data.student_groups)
                        available_rooms_for_slot.remove(r)
                        assigned = True
                        break
                
                if not assigned:
                    schedule.unscheduled.add(cls.id)
                    
        return schedule
