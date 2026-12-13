"""PS12 Automated Library Book Delivery System.

Group number: 28

**Team members**
| # | Name | BITS ID |
|---|------|---------|
| 1 | Shivam Guha | 2025ac05048 |
| 2 | Samsad Ahmmad | 2025ac05040 |
| 3 | Saurabh Malik | 2025ac05583 |
| 4 | Mohak Goel | 2025ac05746 |
| 5 | Kunapuli Pravallika | 2025ac05118 |

Using one row per line with S (start), G (goal), X (blocked), C (crowded)
and . (ordinary). Spaces between symbols are optional. Optional Start and
Goal declarations are checked against the map. The default beam width is 2.
Run: python library_delivery.py [inputPS12.txt] -k 2 -o outputPS12.txt
"""
import argparse
import re
import sys
from pathlib import Path


MOVE_COST = 1
CROWDED_PENALTY = 2
CROWDED_TOTAL_COST = MOVE_COST + CROWDED_PENALTY

GRID_SYMBOLS = {
    'START': 'S',
    'GOAL': 'G',
    'OBSTACLE': 'X',
    'CROWDED': 'C',
    'EMPTY': '.'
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
    """Manhattan heuristic for four-directional movement."""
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
        self.validate_and_initialize()

    # validate_and_initialize checks for grid consistency and locates Start and Goal positions.
    def validate_and_initialize(self):
        """Validates grid constraints and dynamically locates Start and Goal states."""
        if self.rows == 0 or self.cols == 0:
            raise ValueError("Grid is empty. Supply at least one row.")

        starts_found = 0
        goals_found = 0

        for r in range(self.rows):
            if len(self.grid[r]) != self.cols:
                raise ValueError("All grid rows must have the same number of cells.")

            for c in range(self.cols):
                val = self.grid[r][c]
                # Validate character tokens
                if val not in GRID_SYMBOLS.values() and val != " ":
                    raise ValueError(f"Invalid grid symbol '{val}' at position ({r}, {c}).")

                if val == GRID_SYMBOLS['START']:
                    starts_found += 1
                    self.start = (r, c)
                elif val == GRID_SYMBOLS['GOAL']:
                    goals_found += 1
                    self.goal = (r, c)

        if starts_found != 1:
            raise ValueError(f"Expected exactly one Start (S), found {starts_found}.")
        if goals_found != 1:
            raise ValueError(f"Expected exactly one Goal (G), found {goals_found}.")

    # is_within_bounds checks if a given row and column are within the grid boundaries.
    def is_within_bounds(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols

    # get_value retrieves the symbol at a specific grid position.
    def get_value(self, r, c):
        return self.grid[r][c]


# =====================================================================
# 4. SOLVER CLASSES
# =====================================================================
class BeamSearchSolver:
    """Pool all legal successors and select at most k states per round."""

    def __init__(self, grid_map, beam_width=2):
        if type(beam_width) is not int or beam_width < 1:
            raise ValueError("Beam width must be a positive integer.")
        self.map = grid_map
        self.k = beam_width

    # search implements the core beam search algorithm, maintaining a beam of k best nodes at each iteration.
    def search(self, emit=print):
        """Search for the goal using beam search.
        Arguments:
            emit: a callable to log messages (default: print)       
        """
        start, goal = self.map.start, self.map.goal
        parent = {start: None}
        beam = [SearchNode(start, h_cost=CoordinateMath.manhattan_distance(start, goal))]
        iteration = 0
        while beam:
            emit(f"Iteration {iteration}")
            for node in beam:
                emit(f"  {node.position}  g={node.g_cost}  h={node.h_cost}  f={node.f_cost}")

            # Reconstruct the selected route once, after logging the complete beam.
            for node in beam:
                if node.position == goal:
                    path = []
                    cell = goal
                    while cell is not None:
                        path.append(cell)
                        cell = parent[cell]
                    node.path = path[::-1]
                    return node

            candidates = {}
            for node in beam:
                r, c = node.position
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    pos = (r + dr, c + dc)
                    if not self.map.is_within_bounds(*pos) or pos in parent:
                        continue
                    symbol = self.map.get_value(*pos)
                    if symbol == GRID_SYMBOLS["OBSTACLE"]:
                        continue
                    step = CROWDED_TOTAL_COST if symbol == GRID_SYMBOLS["CROWDED"] else MOVE_COST
                    new_g = node.g_cost + step
                    # All arrivals at pos share h, so the smallest g wins.
                    if pos not in candidates or new_g < candidates[pos][0]:
                        candidates[pos] = (new_g, node.position)

            def rank(pos):
                cost, _ = candidates[pos]
                distance = CoordinateMath.manhattan_distance(pos, goal)
                return cost + distance, distance, pos[0], pos[1]

            beam = []
            for pos in sorted(candidates, key=rank)[:self.k]:
                cost, previous = candidates[pos]
                parent[pos] = previous
                distance = CoordinateMath.manhattan_distance(pos, goal)
                beam.append(SearchNode(pos, g_cost=cost, h_cost=distance))
            iteration += 1
        return None

    # solve executes the search and emits a detailed trace of the process, returning the goal node or None if not found.
    def solve(self, emit=print):
        """Display the complete trace and return the goal node, or None on failure."""
        emit(f"Start: {format_cell(self.map.start)}")
        emit(f"Goal: {format_cell(self.map.goal)}")
        emit(f"Beam width: {self.k}")
        result = self.search(emit)
        for line in summarize(self.map.grid, result.path if result else []):
            emit(line)
        return result


class FileIOBeamSearchSolver(BeamSearchSolver):
    """Write the same trace to the output file and console."""

    def solve_to_file(self, output_filepath):
        """Run the solver and write the trace to a file.
        arguments:
            output_filepath: path to the output file (str or Path)
        returns:
            the goal node if found, or None on failure
        """
        lines = []
        result = self.solve(lines.append)
        report = "\n".join(lines)
        Path(output_filepath).write_text(report + "\n", encoding="utf-8")
        try:
            print(report)
        except UnicodeEncodeError:
            print(report.replace("→", "->"))
        return result

# format_cell formats a grid cell's coordinates for display.
def format_cell(cell):
    return f"({cell[0]},{cell[1]})"

# summarize computes the total cost of the path, accounting for moves and penalties for crowded cells.
def summarize(grid, path):
    """Count each move once and add the surcharge only for crowded entries.
    Arguments:
        grid: the 2D list of grid symbols
        path: the list of coordinates representing the path
    Returns:
        a list of strings summarizing the path and its cost
    """
    if not path:
        return ["Search failed: the beam was exhausted before reaching the goal."]
    moves = len(path) - 1
    crowded = sum(grid[r][c] == "C" for r, c in path[1:])
    penalty = CROWDED_PENALTY * crowded
    base_cost = MOVE_COST * moves
    total = base_cost + penalty
    unit = "unit" if total == 1 else "units"
    return [
        "\n\nBeam Search Result Path:",
        " → ".join(map(format_cell, path)),
        "Cost Calculation:",
        f"Normal moves = {moves - crowded}",
        f"Crowded cells entered = {crowded}",
        f"Base cost of all moves = {base_cost}",
        f"Additional penalty = {penalty}",
        f"Total Number of Moves = {moves}",
        f"Total Traversal Cost = {total} {unit}",
    ]

# parse_grid reads the grid from a string, validates it, and returns a GridMap object.
def parse_grid(text):
    """Read grid rows and optional Start/Goal declarations, in any order.
    Arguments:
        text: the string content of the grid file
    Returns:
        a GridMap object with validated rows and located Start/Goal positions
    Raises:
        ValueError: if the grid is malformed or declarations are inconsistent
    """
    rows, declared = [], {}
    # In the original fixed-width format, literal spaces are ordinary cells.
    # A dot or a coordinate header selects the report's tokenized format.
    if not text.strip():
        raise ValueError("Grid is empty. Supply at least one row.")
    lines = text.splitlines()
    tokenized = any("." in line or ":" in line for line in lines)
    # Uniformly separated symbols also work on maps without ordinary cells.
    if not tokenized:
        tokenized = all(re.fullmatch(r"[SGCX](?:\s+[SGCX])*", line)
                        for line in lines if line)
    for raw_line in lines:
        line = raw_line.strip()
        if not raw_line or (not line and tokenized):
            continue
        if ":" in line:
            match = re.fullmatch(r"(Start|Goal):\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", line)
            if not match:
                raise ValueError(f"Malformed coordinate declaration: {line}")
            label, r, c = match.groups()
            if label in declared:
                raise ValueError(f"Repeated {label} declaration.")
            declared[label] = (int(r), int(c))
        else:
            if "," in raw_line:
                row = [value.strip() or "." for value in raw_line.split(",")]
            elif tokenized:
                row = list("".join(line.split()))
            else:
                row = list(raw_line.replace(" ", "."))
            rows.append(row)

    grid = GridMap(rows)
    for label, position in (("Start", grid.start), ("Goal", grid.goal)):
        if label in declared and declared[label] != position:
            raise ValueError(f"{label} declaration disagrees with the grid.")
    return grid

# load_grid_from_file reads the grid from a file, validates it, and returns a GridMap object.
def load_grid_from_file(filepath):
    """Return validated rows for callers of the original file loader.
    Arguments:
        filepath: path to the input file (str or Path)
    Returns:
        a GridMap object with validated rows and located Start/Goal positions
    Raises:
        ValueError: if the grid is malformed or declarations are inconsistent"""
    return parse_grid(Path(filepath).read_text(encoding="utf-8-sig")).grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("inputPS12.txt"))
    parser.add_argument("-o", "--output", type=Path, default=Path("outputPS12.txt"))
    parser.add_argument("-k", type=int, default=2, help="beam width (default 2)")
    args = parser.parse_args()
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError("Choose different input and output files.")
        if args.output.exists() and args.input.samefile(args.output):
            raise ValueError("Choose different input and output files.")
        grid = parse_grid(args.input.read_text(encoding="utf-8-sig"))
        solver = FileIOBeamSearchSolver(grid, args.k)
        return 0 if solver.solve_to_file(args.output) else 1
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
