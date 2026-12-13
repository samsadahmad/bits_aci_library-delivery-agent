# -*- coding -*-
import math
import sys

# =====================================================================
# 1. CONSTANTS & CONFIGURATIONS
# =====================================================================
MOVE_COST = 1
CROWDED_PENALTY = 2
CROWDED_TOTAL_COST = MOVE_COST + CROWDED_PENALTY

GRID_SYMBOLS = {
    'START': 'S',
    'GOAL': 'G',
    'OBSTACLE': 'X',
    'CROWDED': 'C',
    'EMPTY': ' '
}

# =====================================================================
# 2. UTILITY & DATA MODEL CLASSES
# =====================================================================
class SearchNode:
    """Represents a state node in the Local Beam Search tree."""
    def __init__(self, position, path=None, g_cost=0, h_cost=0):
        self.position = position  # Tuple (row, col)
        self.path = path if path is not None else [position]
        self.g_cost = g_cost      # Path cost from start to current
        self.h_cost = h_cost      # Heuristic cost to goal
        self.f_cost = g_cost + h_cost # Evaluation function value f(n)

    def __repr__(self):
        return f"SearchNode(pos={self.position}, f={self.f_cost}, g={self.g_cost}, h={self.h_cost})"


class CoordinateMath:
    """Utility functions for calculating distance matrices and metrics."""
    @staticmethod
    def manhattan_distance(p1, p2):
        """Calculates L1 distance metric: |x1 - x2| + |y1 - y2|"""
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


# =====================================================================
# 3. ENVIRONMENT CLASS
# =====================================================================
class GridMap:
    """Handles validation, boundaries, and representation of the library grid."""
    def __init__(self, raw_grid):
        self.grid = raw_grid
        self.rows = len(raw_grid) if raw_grid else 0
        self.cols = len(raw_grid[0]) if self.rows > 0 else 0
        self.start = None
        self.goal = None
        self._validate_and_initialize()

    def _validate_and_initialize(self):
        """Validates grid constraints and dynamically locates Start and Goal states."""
        if self.rows == 0 or self.cols == 0:
            raise ValueError("Error: Grid cannot be empty.")

        starts_found = 0
        goals_found = 0

        for r in range(self.rows):
            if len(self.grid[r]) != self.cols:
                raise ValueError(f"Error: Row {r} has inconsistent dimension structure.")

            for c in range(self.cols):
                val = self.grid[r][c]
                # Validate character tokens
                if val not in GRID_SYMBOLS.values() and not val.isspace():
                    raise ValueError(f"Error: Invalid symbol '{val}' at position ({r}, {c}).")

                if val == GRID_SYMBOLS['START']:
                    starts_found += 1
                    self.start = (r, c)
                elif val == GRID_SYMBOLS['GOAL']:
                    goals_found += 1
                    self.goal = (r, c)

        if starts_found != 1:
            raise ValueError(f"Error: Expected exactly 1 start state, found {starts_found}.")
        if goals_found != 1:
            raise ValueError(f"Error: Expected exactly 1 goal state, found {goals_found}.")

    def is_within_bounds(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols

    def get_value(self, r, c):
        return self.grid[r][c]


# =====================================================================
# 4. SOLVER CLASSES
# =====================================================================
class BeamSearchSolver:
    """Executes Local Beam Search algorithm on a given GridMap."""
    def __init__(self, grid_map, beam_width=2):
        self.map = grid_map
        self.k = beam_width
        self.visited = set()

    def solve(self):
        """Runs the Local Beam Search to find the goal state."""
        start = self.map.start
        goal = self.map.goal

        # Initialize beam
        h_start = CoordinateMath.manhattan_distance(start, goal)
        start_node = SearchNode(start, g_cost=0, h_cost=h_start)

        beams = [start_node]
        self.visited.add(start)

        iteration = 1
        print(f"Initial Beam: S = {start}, G = {goal}\n")

        while beams:
            print(f"--- Iteration {iteration} ---")

            # Immediate goal check on current beam
            for node in beams:
                if node.position == goal:
                    self._print_results(node)
                    return node

            successors = []
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1)] # Up, Down, Left, Right

            # Generate successors
            for node in beams:
                r, c = node.position

                for dr, dc in directions:
                    nr, nc = r + dr, c + dc
                    if self.map.is_within_bounds(nr, nc):
                        val = self.map.get_value(nr, nc)
                        if val == GRID_SYMBOLS['OBSTACLE'] or (nr, nc) in self.visited:
                            continue

                        # Evaluate cost step
                        step_cost = CROWDED_TOTAL_COST if val == GRID_SYMBOLS['CROWDED'] else MOVE_COST
                        new_g = node.g_cost + step_cost
                        new_h = CoordinateMath.manhattan_distance((nr, nc), goal)
                        new_path = node.path + [(nr, nc)]

                        successors.append(SearchNode((nr, nc), new_path, new_g, new_h))

            if not successors:
                print("Search failed: No unvisited, unblocked pathways left.")
                return None

            # Eliminate duplicates by keeping the one with minimum f_cost
            unique_successors = {}
            for succ in successors:
                pos = succ.position
                if pos not in unique_successors or succ.f_cost < unique_successors[pos].f_cost:
                    unique_successors[pos] = succ

            # Sort and select best k
            sorted_successors = sorted(unique_successors.values(), key=lambda n: n.f_cost)

            print("Candidate Successors:")
            for succ in sorted_successors:
                print(f"  State {succ.position}: Path={succ.path}, Cost={succ.g_cost}, h={succ.h_cost}, f={succ.f_cost}")

            next_beams = sorted_successors[:self.k]
            for succ in next_beams:
                self.visited.add(succ.position)

            beams = next_beams
            print(f"Selected Beam States (k={self.k}): {[node.position for node in beams]}\n")
            iteration += 1

            # Check if any selected node is the goal
            for node in beams:
                if node.position == goal:
                    self._print_results(node)
                    return node

        print("Search completed. No path found.")
        return None

    def _print_results(self, final_node):
        """Formats evaluation outputs exactly as required."""
        print("\n--- Goal Reached! ---")
        print("Final Path from Start to Goal:")
        print(" → ".join([str(p) for p in final_node.path]))

        total_moves = len(final_node.path) - 1
        crowded_count = sum(1 for pos in final_node.path[1:] if self.map.get_value(pos[0], pos[1]) == GRID_SYMBOLS['CROWDED'])

        print(f"\nCost Calculation:")
        print(f"{total_moves} normal moves: {total_moves}")
        print(f"{crowded_count} crowded cells penalty: {crowded_count * 2}")
        print(f"Total Traversal Cost = {final_node.g_cost} units")
        print(f"Total Number of Moves = {total_moves}")


class FileIOBeamSearchSolver(BeamSearchSolver):
    """Extended solver to intercept standard output and redirect it to a file."""
    def solve_to_file(self, output_filepath):
        with open(output_filepath, 'w', encoding='utf-8') as f_out:
            original_stdout = sys.stdout

            class DualWriter:
                def __init__(self, *files):
                    self.files = files
                def write(self, obj):
                    for f in self.files:
                        f.write(obj)
                def flush(self):
                    for f in self.files:
                        f.flush()

            try:
                sys.stdout = DualWriter(original_stdout, f_out)
                self.solve()
            finally:
                sys.stdout = original_stdout

# =====================================================================
# 5. INPUT UTILITIES & ENTRY POINT
# =====================================================================
def load_grid_from_file(filepath):
    """Reads a text file and converts it into a 2D grid list."""
    grid = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            cleaned_line = line.rstrip('\r\n')
            if cleaned_line:
                if ',' in cleaned_line:
                    row = [cell.strip() if cell.strip() != '' else ' ' for cell in cleaned_line.split(',')]
                else:
                    row = list(cleaned_line)
                grid.append(row)
    return grid


if __name__ == "__main__":
    input_path = 'inputPS12.txt'
    output_path = 'outputPS12.txt'

    # Generate template grid file
    with open(input_path, 'w', encoding='utf-8') as f_in:
        f_in.write("S, ,X, ,C\n")
        f_in.write("X, , ,C, \n")
        f_in.write(" ,C, ,X,C\n")
        f_in.write(" ,X, , ,X\n")
        f_in.write("X, ,X,G, \n")

    print(f"Using input grid file: {input_path}\n")

    try:
        loaded_grid = load_grid_from_file(input_path)
        library_map = GridMap(loaded_grid)

        solver = FileIOBeamSearchSolver(library_map, beam_width=2)
        solver.solve_to_file(output_path)

        print(f"\nSuccess! The search trace has been successfully dumped to: {output_path}")

    except Exception as err:
        print(f"Processing Failure: {err}")

# Cell combined and merged into cell d076e7d2 above.