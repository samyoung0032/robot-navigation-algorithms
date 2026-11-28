"""圆形障碍与线段的几何计算。"""

import math


def circle_segment_clear(start, end, obstacles, padding=0.0):
    """线段与所有膨胀圆均不相交时返回 True，切触视为碰撞。"""
    dx, dy = end.x - start.x, end.y - start.y
    length_squared = dx * dx + dy * dy
    for x, y, radius in obstacles:
        offset_x, offset_y = x - start.x, y - start.y
        projection = 0.0
        if length_squared:
            projection = (offset_x * dx + offset_y * dy) / length_squared
            projection = max(0.0, min(1.0, projection))
        if math.hypot(offset_x - projection * dx, offset_y - projection * dy) <= radius + padding:
            return False
    return True
