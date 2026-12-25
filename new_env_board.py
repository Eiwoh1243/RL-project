from quoridor_sim.board import Board  # adjust import to match how you import Board
from typing import Tuple


class NewBoard(Board):
    def is_valid_wall(self, x: int, y: int, orientation: str) -> bool:
        if not self._fits(x, y, orientation):
            return False
        # a horizontal and a vertical wall can't cross at the same point
        other = self.vert_walls if orientation == "h" else self.horiz_walls
        return not other[x, y]
    
    def clone(self):
        # keep the copy a NewBoard, so the path check uses 2-square walls
        board = type(self)(self.size)
        board.horiz_walls = self.horiz_walls.copy()
        board.vert_walls = self.vert_walls.copy()
        return board
        
    def _fits(self, x: int, y: int, orientation: str) -> bool:
        if orientation not in ["h", "v"]:
            return False

        if x < 0 or y < 0 or x >= self.size - 1 or y >= self.size - 1:
            return False

        if orientation == "h":
            if self.horiz_walls[x, y]:
                return False
            if x > 0 and self.horiz_walls[x - 1, y]:
                return False
            if x < self.size - 2 and self.horiz_walls[x + 1, y]:
                return False
            return True

        elif orientation == "v":
            if self.vert_walls[x, y]:
                return False
            if y > 0 and self.vert_walls[x, y - 1]:
                return False
            if y < self.size - 2 and self.vert_walls[x, y + 1]:
                return False
            return True

        return False

    def wall_blocks(self, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        x1, y1 = a
        x2, y2 = b
        dx, dy = x2 - x1, y2 - y1

        if abs(dx) + abs(dy) != 1:
            return False

        if not (
            0 <= x1 < self.size
            and 0 <= y1 < self.size
            and 0 <= x2 < self.size
            and 0 <= y2 < self.size
        ):
            return False

        if dy != 0:
            wy = min(y1, y2)
            if wy < self.size - 1:
                if x1 < self.size - 1 and self.horiz_walls[x1, wy]:
                    return True
                if x1 > 0 and self.horiz_walls[x1 - 1, wy]:
                    return True
            return False

        if dx != 0:
            wx = min(x1, x2)
            if wx < self.size - 1:
                if y1 < self.size - 1 and self.vert_walls[wx, y1]:
                    return True
                if y1 > 0 and self.vert_walls[wx, y1 - 1]:
                    return True
            return False

        return False