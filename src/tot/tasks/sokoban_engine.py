"""
Pure Sokoban game engine — no LLM, no I/O beyond file loading.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Tile constants
# ---------------------------------------------------------------------------
WALL = "#"
FLOOR = " "
TARGET = "."
BOX = "$"
BOX_ON_TARGET = "*"
PLAYER = "@"
PLAYER_ON_TARGET = "+"

# ---------------------------------------------------------------------------
# Direction vectors (row-delta, col-delta)
# ---------------------------------------------------------------------------
MOVES: dict[str, Tuple[int, int]] = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}


# ---------------------------------------------------------------------------
# SokobanState
# ---------------------------------------------------------------------------
class SokobanState:
    """Immutable-ish Sokoban state.  apply_move always returns a new instance."""

    board: List[List[str]]
    player: Tuple[int, int]
    boxes: frozenset
    targets: frozenset
    rows: int
    cols: int

    # ------------------------------------------------------------------
    def __init__(self, board_lines: List[str]) -> None:
        """Parse a Sokoban puzzle from a list of ASCII strings."""
        self.rows = len(board_lines)
        # Normalise row widths so we always have a rectangular grid.
        self.cols = max(len(row) for row in board_lines) if board_lines else 0

        raw: List[List[str]] = []
        player: Tuple[int, int] | None = None
        boxes: list[Tuple[int, int]] = []
        targets: list[Tuple[int, int]] = []

        for r, row in enumerate(board_lines):
            # Pad short rows with spaces.
            padded = row + " " * (self.cols - len(row))
            cells: List[str] = []
            for c, ch in enumerate(padded):
                if ch == PLAYER:          # @ — player on floor
                    player = (r, c)
                    cells.append(FLOOR)
                elif ch == PLAYER_ON_TARGET:  # + — player on target
                    player = (r, c)
                    targets.append((r, c))
                    cells.append(TARGET)
                elif ch == TARGET:        # . — empty target square
                    targets.append((r, c))
                    cells.append(TARGET)
                elif ch == BOX:           # $ — box on floor
                    boxes.append((r, c))
                    cells.append(FLOOR)
                elif ch == BOX_ON_TARGET: # * — box on target
                    boxes.append((r, c))
                    targets.append((r, c))
                    cells.append(TARGET)
                else:
                    cells.append(ch)
            raw.append(cells)

        if player is None:
            raise ValueError("Board has no player tile (@  or +)")

        self.board = raw
        self.player = player
        self.boxes = frozenset(boxes)
        self.targets = frozenset(targets)

    @classmethod
    def from_string(cls, board: str) -> "SokobanState":
        """Create a state from a newline-separated ASCII board."""
        lines = board.splitlines()
        if not lines:
            raise ValueError("Board must contain at least one row")
        return cls(lines)

    # ------------------------------------------------------------------
    def clone(self) -> "SokobanState":
        """Return a deep copy of this state."""
        new = object.__new__(SokobanState)
        new.board = [row[:] for row in self.board]
        new.player = self.player
        new.boxes = self.boxes          # frozensets are immutable — share safely
        new.targets = self.targets
        new.rows = self.rows
        new.cols = self.cols
        return new

    # ------------------------------------------------------------------
    def is_won(self) -> bool:
        """All boxes rest on target squares."""
        return self.boxes == self.targets

    # ------------------------------------------------------------------
    def render(self) -> str:
        """Return the current board as a multi-line ASCII string."""
        rows: List[str] = []
        for r in range(self.rows):
            row_chars: List[str] = []
            for c in range(self.cols):
                cell = self.board[r][c]
                pos = (r, c)
                is_target = cell == TARGET
                if pos == self.player:
                    row_chars.append(PLAYER_ON_TARGET if is_target else PLAYER)
                elif pos in self.boxes:
                    row_chars.append(BOX_ON_TARGET if is_target else BOX)
                else:
                    row_chars.append(cell)
            rows.append("".join(row_chars))
        return "\n".join(rows)

    # ------------------------------------------------------------------
    def to_hash(self) -> str:
        """SHA-256 of a canonical representation of the state."""
        canonical = (
            f"player={self.player};"
            f"boxes={sorted(self.boxes)};"
            f"targets={sorted(self.targets)};"
            f"rows={self.rows};cols={self.cols}"
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    # ------------------------------------------------------------------
    def apply_move(self, direction: str) -> Tuple["SokobanState", bool]:
        """
        Apply *direction* (one of MOVES keys) and return (new_state, valid).

        A move is *invalid* when:
        - The destination cell is a wall, OR
        - The destination has a box AND the cell behind that box is a wall
          or another box.

        self is never modified.
        """
        if direction not in MOVES:
            return self.clone(), False

        dr, dc = MOVES[direction]
        pr, pc = self.player
        nr, nc = pr + dr, pc + dc  # player destination

        # Out-of-bounds → invalid
        if not (0 <= nr < self.rows and 0 <= nc < self.cols):
            return self.clone(), False

        dest_cell = self.board[nr][nc]

        # Wall → invalid
        if dest_cell == WALL:
            return self.clone(), False

        new_state = self.clone()
        new_boxes = set(self.boxes)

        if (nr, nc) in self.boxes:
            # Trying to push a box
            br, bc = nr + dr, nc + dc  # where the box would land

            # Out-of-bounds → invalid
            if not (0 <= br < self.rows and 0 <= bc < self.cols):
                return self.clone(), False

            box_dest_cell = self.board[br][bc]

            # Wall or another box → invalid
            if box_dest_cell == WALL or (br, bc) in self.boxes:
                return self.clone(), False

            # Push the box
            new_boxes.discard((nr, nc))
            new_boxes.add((br, bc))

        new_state.player = (nr, nc)
        new_state.boxes = frozenset(new_boxes)
        return new_state, True


# ---------------------------------------------------------------------------
# SokobanTask
# ---------------------------------------------------------------------------
class SokobanTask:
    """Puzzle loader and helper utilities for Sokoban."""

    puzzles: List[dict]

    # ------------------------------------------------------------------
    def __init__(self, file: str = "puzzles.json") -> None:
        """
        Load puzzles from *file*.  If *file* is not an absolute path, the
        loader searches in this order:
          1. file as-is (relative to CWD)
          2. Next to this module (src/tot/tasks/)
          3. src/tot/data/sokoban/ (canonical data dir)
        """
        candidates = [
            file,
            os.path.join(os.path.dirname(__file__), file),
            os.path.join(
                os.path.dirname(__file__), "..", "data", "sokoban", file
            ),
            os.path.join(
                os.path.dirname(__file__), "..", "data", "sokoban", "puzzles.json"
            ),
        ]

        loaded = False
        for path in candidates:
            norm = os.path.normpath(path)
            if os.path.isfile(norm):
                with open(norm, "r", encoding="utf-8") as fh:
                    self.puzzles = json.load(fh)
                loaded = True
                break

        if not loaded:
            raise FileNotFoundError(
                f"puzzles.json not found; searched: {candidates}"
            )

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.puzzles)

    # ------------------------------------------------------------------
    def get_puzzle(self, idx: int) -> dict:
        """Return the puzzle dict at *idx*."""
        return self.puzzles[idx]

    # ------------------------------------------------------------------
    def make_state(self, idx: int) -> SokobanState:
        """Parse and return the initial SokobanState for puzzle *idx*."""
        return SokobanState(self.puzzles[idx]["board_lines"])

    # ------------------------------------------------------------------
    def is_simple_deadlock(self, state: SokobanState) -> bool:
        """
        Return True if any box is stuck in a corner that is not a target.

        A *corner* means both a horizontal neighbour and a vertical neighbour
        are walls (four possible corner orientations).
        """
        b = state.board
        rows, cols = state.rows, state.cols

        for br, bc in state.boxes:
            if (br, bc) in state.targets:
                continue  # on a target → fine

            # Check the four corner orientations: (up|down) × (left|right)
            for dr in (-1, 1):
                for dc in (-1, 1):
                    vert_wall = (
                        not (0 <= br + dr < rows)
                        or b[br + dr][bc] == WALL
                    )
                    horiz_wall = (
                        not (0 <= bc + dc < cols)
                        or b[br][bc + dc] == WALL
                    )
                    if vert_wall and horiz_wall:
                        return True  # deadlocked corner

        return False
