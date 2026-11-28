"""Jump Point Search 演示，采用允许对角穿角的网格模型。"""

import heapq
import math
import matplotlib.pyplot as plt
from itertools import count
from matplotlib.colors import ListedColormap

from .a_star import build_map

Point = tuple[int, int]
Grid = list[list[int]]


def octile_distance(a: Point, b: Point) -> float:
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc)


def sign(x: int) -> int:
    return (x > 0) - (x < 0)


def walkable(grid: Grid, row: int, col: int) -> bool:
    return 0 <= row < len(grid) and 0 <= col < len(grid[0]) and grid[row][col] == 0


def jump(grid: Grid, row: int, col: int, dr: int, dc: int, goal: Point, searched: list[Point]) -> Point | None:
    nr, nc = row + dr, col + dc
    if not walkable(grid, nr, nc):
        return None
    searched.append((nr, nc))
    if (nr, nc) == goal:
        return nr, nc

    # 对角方向检查强制邻居
    if dr != 0 and dc != 0:
        if walkable(grid, nr - dr, nc + dc) and not walkable(grid, nr - dr, nc):
            return nr, nc
        if walkable(grid, nr + dr, nc - dc) and not walkable(grid, nr, nc - dc):
            return nr, nc
        if jump(grid, nr, nc, dr, 0, goal, searched) is not None:
            return nr, nc
        if jump(grid, nr, nc, 0, dc, goal, searched) is not None:
            return nr, nc

    # 垂直方向检查强制邻居
    elif dr != 0:
        if walkable(grid, nr + dr, nc + 1) and not walkable(grid, nr, nc + 1):
            return nr, nc
        if walkable(grid, nr + dr, nc - 1) and not walkable(grid, nr, nc - 1):
            return nr, nc

    # 水平方向检查强制邻居
    else:
        if walkable(grid, nr + 1, nc + dc) and not walkable(grid, nr + 1, nc):
            return nr, nc
        if walkable(grid, nr - 1, nc + dc) and not walkable(grid, nr - 1, nc):
            return nr, nc

    return jump(grid, nr, nc, dr, dc, goal, searched)


def pruned_directions(grid: Grid, current: Point, parent: Point | None) -> list[tuple[int, int]]:
    row, col = current
    directions = []

    if parent is None:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr != 0 or dc != 0) and walkable(grid, row + dr, col + dc):
                    directions.append((dr, dc))
        return directions

    dr, dc = sign(row - parent[0]), sign(col - parent[1])

    if dr != 0 and dc != 0:
        if walkable(grid, row + dr, col + dc):
            directions.append((dr, dc))
        if walkable(grid, row + dr, col):
            directions.append((dr, 0))
        if walkable(grid, row, col + dc):
            directions.append((0, dc))
        if not walkable(grid, row - dr, col) and walkable(grid, row - dr, col + dc):
            directions.append((-dr, dc))
        if not walkable(grid, row, col - dc) and walkable(grid, row + dr, col - dc):
            directions.append((dr, -dc))

    elif dr != 0:
        if walkable(grid, row + dr, col):
            directions.append((dr, 0))
        if not walkable(grid, row, col + 1) and walkable(grid, row + dr, col + 1):
            directions.append((dr, 1))
        if not walkable(grid, row, col - 1) and walkable(grid, row + dr, col - 1):
            directions.append((dr, -1))

    else:
        if walkable(grid, row, col + dc):
            directions.append((0, dc))
        if not walkable(grid, row + 1, col) and walkable(grid, row + 1, col + dc):
            directions.append((1, dc))
        if not walkable(grid, row - 1, col) and walkable(grid, row - 1, col + dc):
            directions.append((-1, dc))

    return directions


def reconstruct_path(came_from: dict[Point, Point], goal: Point) -> list[Point]:
    path = [goal]
    while path[-1] in came_from:
        path.append(came_from[path[-1]])
    path.reverse()
    return path


def expand_path(jump_path: list[Point]) -> list[Point]:
    if not jump_path:
        return []
    path = [jump_path[0]]
    for start, end in zip(jump_path, jump_path[1:]):
        row, col = start
        dr, dc = sign(end[0] - row), sign(end[1] - col)
        while (row, col) != end:
            row, col = row + dr, col + dc
            path.append((row, col))
    return path


def jps(grid: Grid, start: Point, goal: Point) -> tuple[list[Point], list[Point], list[Point], float]:
    open_heap = []
    tie_break = count()
    came_from: dict[Point, Point] = {}
    g_score: dict[Point, float] = {start: 0.0}
    closed: set[Point] = set()
    searched: list[Point] = []

    start_h = octile_distance(start, goal)
    heapq.heappush(open_heap, (start_h, start_h, next(tie_break), start))

    while open_heap:
        _, _, _, current = heapq.heappop(open_heap)

        if current in closed:
            continue

        if current == goal:
            jump_path = reconstruct_path(came_from, goal)
            return expand_path(jump_path), jump_path, searched, g_score[goal]

        closed.add(current)

        for dr, dc in pruned_directions(grid, current, came_from.get(current)):
            jump_point = jump(grid, current[0], current[1], dr, dc, goal, searched)

            if jump_point is None or jump_point in closed:
                continue

            new_g = g_score[current] + octile_distance(current, jump_point)

            if new_g >= g_score.get(jump_point, math.inf):
                continue

            came_from[jump_point] = current
            g_score[jump_point] = new_g

            h = octile_distance(jump_point, goal)

            heapq.heappush(open_heap, (new_g + h, h, next(tie_break), jump_point))

    return [], [], searched, math.inf


def visualize(grid: Grid, start: Point, goal: Point, path: list[Point], jump_points: list[Point], searched: list[Point]) -> None:
    display = [row.copy() for row in grid]

    for row, col in set(searched):
        if display[row][col] == 0:
            display[row][col] = 2

    for row, col in path: display[row][col] = 3

    display[start[0]][start[1]] = 4
    display[goal[0]][goal[1]] = 5

    colors = ["#ffffff", "#252525", "#b8dcff", "#ffd43b", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.imshow(display, cmap=ListedColormap(colors), vmin=0, vmax=5, origin="upper")

    if jump_points:
        ax.scatter([p[1] for p in jump_points], [p[0] for p in jump_points], s=70, facecolors="none", edgecolors="blue", linewidths=1.8, label="Jump Point")

    ax.set_title("JPS Grid Path Planning")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_xticks([x - 0.5 for x in range(1, len(grid[0]))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(grid))], minor=True)
    ax.grid(which="minor", color="#d0d0d0", linewidth=0.35)

    if jump_points:
        ax.legend()

    plt.tight_layout()
    plt.show()


def main() -> None:
    grid = build_map()
    start: Point = (1, 1)
    goal: Point = (18, 28)

    path, jump_points, searched, cost = jps(grid, start, goal)

    if path:
        print("JPS搜索成功！")
        print(f"起点：{start}")
        print(f"终点：{goal}")
        print(f"路径节点数：{len(path)}")
        print(f"跳点数：{len(jump_points)}")
        print(f"路径总代价：{cost:.3f}")
        print("跳点路径：")
        print(" -> ".join(map(str, jump_points)))
    else:
        print("JPS搜索失败！")

    visualize(grid, start, goal, path, jump_points, searched)

if __name__ == "__main__":
    main()
