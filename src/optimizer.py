from typing import Dict, List, Tuple
from src.models import Class, Room

class DPRoomOptimizer:
    """
    Implements Stage 3: Dynamic Programming Optimization for room allocation.
    
    Objective:
    - Given a set of classes and a set of available rooms, allocate rooms to classes 
      such that room capacity constraints are satisfied, the number of scheduled classes 
      is maximized (primary objective), and the total wasted capacity is minimized (secondary objective).
      
    DP Formulation:
    - Sort classes by size ascending: C = [c_1, ..., c_n]
    - Sort rooms by capacity ascending: R = [r_1, ..., r_m]
    - Let dp[i][j] represent the minimum cost of assigning a subset of the first i classes 
      to a subset of the first j rooms.
    - We define a composite cost function: Cost = (-count * 1,000,000,000) + waste.
      This ensures that maximizing the number of scheduled classes is strictly prioritized 
      over minimizing waste.
      
    Recurrence Relation:
      dp[i][j] = min(
          dp[i][j-1],                           # Option 1: Skip room j
          dp[i-1][j],                           # Option 2: Skip class i
          dp[i-1][j-1] - 1,000,000,000 + waste  # Option 3: Match class i with room j (if capacity(r_j) >= size(c_i))
      )
      
    Complexity:
      - Time Complexity: O(N * M) where N is the number of classes and M is the number of rooms.
      - Space Complexity: O(N * M) to store the DP table.
    """
    LARGE_CONSTANT = 1_000_000_000

    @staticmethod
    def optimize_room_allocation(
        classes: List[Class], 
        rooms: List[Room]
    ) -> Tuple[Dict[str, Room], List[Class]]:
        """
        Performs DP optimization for room allocation.
        Returns:
            - Dict[str, Room]: Mapping of class_id to assigned Room.
            - List[Class]: List of classes that could not be assigned to any room.
        """
        if not classes or not rooms:
            return {}, list(classes)

        # Sort classes and rooms ascending by size/capacity
        sorted_classes = sorted(classes, key=lambda c: c.students)
        sorted_rooms = sorted(rooms, key=lambda r: r.capacity)

        n = len(sorted_classes)
        m = len(sorted_rooms)

        # Initialize DP table with 0 (cost for no assignments is 0)
        dp = [[0] * (m + 1) for _ in range(n + 1)]

        # DP Fill
        for i in range(1, n + 1):
            cls = sorted_classes[i - 1]
            for j in range(1, m + 1):
                room = sorted_rooms[j - 1]
                
                # Option 1: Skip room j
                opt_skip_room = dp[i][j - 1]
                # Option 2: Skip class i
                opt_skip_class = dp[i - 1][j]
                
                best_cost = min(opt_skip_room, opt_skip_class)
                
                # Option 3: Match class i with room j if it fits
                if room.capacity >= cls.students:
                    waste = room.capacity - cls.students
                    match_cost = dp[i - 1][j - 1] - DPRoomOptimizer.LARGE_CONSTANT + waste
                    best_cost = min(best_cost, match_cost)
                    
                dp[i][j] = best_cost

        # Reconstruction (Traceback)
        assignments: Dict[str, Room] = {}
        i, j = n, m
        
        while i > 0 and j > 0:
            cls = sorted_classes[i - 1]
            room = sorted_rooms[j - 1]
            
            # Check which option was chosen
            if dp[i][j] == dp[i][j - 1]:
                j -= 1
            elif dp[i][j] == dp[i - 1][j]:
                i -= 1
            else:
                # Class i matched with room j
                assignments[cls.id] = room
                i -= 1
                j -= 1

        # Determine unscheduled classes
        unscheduled_classes = [c for c in classes if c.id not in assignments]

        return assignments, unscheduled_classes
