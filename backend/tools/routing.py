from langchain_core.tools import tool
from typing import List, Tuple, Dict, Any
import heapq


@tool
def calculate_route(
    start: Tuple[int, int],
    end: Tuple[int, int],
    obstacles: List[Tuple[int, int]],
    grid_width: int = 20,
    grid_height: int = 20,
) -> Dict[str, Any]:
    blocked = set(obstacles)

    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    open_set = [(0, start)]
    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == end:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return {
                "path": path,
                "distance": len(path) - 1,
                "feasible": True,
                "next_move": path[1] if len(path) > 1 else start,
            }

        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            neighbor = (current[0] + dx, current[1] + dy)

            if not (0 <= neighbor[0] < grid_width and 0 <= neighbor[1] < grid_height):
                continue

            if neighbor in blocked:
                continue

            tentative_g = g_score[current] + 1

            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, end)
                heapq.heappush(open_set, (f_score, neighbor))

    return {
        "path": [],
        "distance": -1,
        "feasible": False,
        "next_move": None,
        "error": "No path found",
    }


@tool
def get_adjacent_cells(
    position: Tuple[int, int], grid_width: int = 20, grid_height: int = 20
) -> List[Tuple[int, int]]:
    x, y = position
    adjacent = []

    for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
        nx, ny = x + dx, y + dy
        if 0 <= nx < grid_width and 0 <= ny < grid_height:
            adjacent.append((nx, ny))

    return adjacent


@tool
def is_position_blocked(
    position: Tuple[int, int], obstacles: List[Tuple[int, int]]
) -> bool:
    return position in set(obstacles)
