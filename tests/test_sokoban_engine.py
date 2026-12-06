"""
Unit tests for src/tot/tasks/sokoban_engine.py

Uses pytest.importorskip so tests are gracefully skipped when the engine
module has not yet been written.
"""
import pytest

sokoban_engine = pytest.importorskip(
    "tot.tasks.sokoban_engine",
    reason="sokoban_engine not yet written",
)

SokobanState = sokoban_engine.SokobanState
SokobanTask = sokoban_engine.SokobanTask

# ---------------------------------------------------------------------------
# Shared fixtures / constants
# ---------------------------------------------------------------------------

# 5-column board so the '#####' rows are consistent.
# Player @(1,1), box $(1,2), target .(1,3)
SIMPLE_BOARD = [
    "#####",
    "#@$.#",
    "#####",
]

# Board with two boxes in a row to test double-push rejection.
# Player @(1,1), box1 $(1,2), box2 $(1,3), target .(1,4)
DOUBLE_BOX_BOARD = [
    "######",
    "#@$$.#",
    "######",
]

# Board with a box already in a corner (deadlock).
# Corner box at (1,1), no target there.
CORNER_DEADLOCK_BOARD = [
    "######",
    "#$ . #",
    "#    #",
    "#  @ #",
    "######",
]

# Board where the player can move up/down/left as well.
CROSS_BOARD = [
    "#######",
    "#  .  #",
    "#  $  #",
    "#  @  #",
    "#     #",
    "#######",
]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def make_simple() -> SokobanState:
    return SokobanState(SIMPLE_BOARD)


# ---------------------------------------------------------------------------
# TestSokobanState
# ---------------------------------------------------------------------------

class TestSokobanState:

    def test_parse_board(self):
        """Player, box, and target positions are parsed correctly."""
        s = make_simple()
        assert s.player == (1, 1), f"Expected player at (1,1), got {s.player}"
        assert (1, 2) in s.boxes, f"Expected box at (1,2), got {s.boxes}"
        assert (1, 3) in s.targets, f"Expected target at (1,3), got {s.targets}"

    def test_valid_move_right(self):
        """Moving right pushes the box onto the target → game is won."""
        s = make_simple()
        new_s, valid = s.apply_move("RIGHT")
        assert valid, "Move RIGHT should be valid"
        assert new_s.is_won(), "Box pushed onto target → should be won"

    def test_invalid_move_wall(self):
        """Moving into a wall is invalid; state is unchanged."""
        s = make_simple()
        # Player is at (1,1). Moving UP hits the wall at (0,1).
        new_s, valid = s.apply_move("UP")
        assert not valid, "Move UP into wall should be invalid"
        assert new_s.player == s.player, "Player should not move on wall collision"

    def test_invalid_double_push(self):
        """Two boxes in a row cannot be pushed → invalid move."""
        s = SokobanState(DOUBLE_BOX_BOARD)
        # Player at (1,1), boxes at (1,2) and (1,3). RIGHT would double-push.
        new_s, valid = s.apply_move("RIGHT")
        assert not valid, "Double-box push should be invalid"

    def test_win_condition(self):
        """is_won() returns True only when every box is on a target."""
        s = make_simple()
        assert not s.is_won(), "Initially not won"
        won_s, _ = s.apply_move("RIGHT")
        assert won_s.is_won(), "After pushing box onto last target, is_won() == True"

    def test_state_hash_deterministic(self):
        """to_hash() returns the same value for the same logical state."""
        s1 = make_simple()
        s2 = make_simple()
        assert s1.to_hash() == s2.to_hash(), "Same state must hash identically"

    def test_render_round_trip(self):
        """render() then re-parse gives the same hash."""
        s = make_simple()
        rendered = s.render()
        lines = rendered.splitlines()
        s2 = SokobanState(lines)
        assert s.to_hash() == s2.to_hash(), "Round-trip render/parse must preserve state hash"

    def test_clone_independence(self):
        """Mutating the clone's internal state does not affect the original."""
        s = make_simple()
        c = s.clone()
        # Apply a move on the clone only.
        c2, _ = c.apply_move("RIGHT")
        # Original should be unchanged.
        assert s.player == (1, 1), "Original player position should be unchanged after clone move"
        assert s.boxes == frozenset({(1, 2)}), "Original boxes should be unchanged after clone move"

    def test_move_up_down_left(self):
        """Basic UP / DOWN / LEFT directional moves don't crash and return (state, bool)."""
        s = SokobanState(CROSS_BOARD)
        for direction in ("UP", "DOWN", "LEFT"):
            result = s.apply_move(direction)
            assert isinstance(result, tuple) and len(result) == 2, (
                f"apply_move('{direction}') must return (state, bool)"
            )
            new_s, valid = result
            assert isinstance(new_s, SokobanState)
            assert isinstance(valid, bool)


# ---------------------------------------------------------------------------
# TestSokobanTask  (engine-level task helpers)
# ---------------------------------------------------------------------------

class TestSokobanTask:

    def test_load_puzzles(self):
        """SokobanTask() loads at least 1 puzzle from the data file."""
        task = SokobanTask()
        assert len(task) >= 1, "SokobanTask must load at least 1 puzzle"

    def test_make_state(self):
        """make_state(0) returns a SokobanState instance."""
        task = SokobanTask()
        state = task.make_state(0)
        assert isinstance(state, SokobanState), (
            f"make_state(0) must return SokobanState, got {type(state)}"
        )

    def test_is_simple_deadlock(self):
        """A box trapped in a corner with no target is detected as a deadlock."""
        task = SokobanTask()
        # Build a state where a box is in the top-left interior corner.
        deadlock_state = SokobanState(CORNER_DEADLOCK_BOARD)
        result = task.is_simple_deadlock(deadlock_state)
        assert isinstance(result, bool), "is_simple_deadlock must return bool"
        # (1,1) is walled top and left → corner deadlock.
        assert result is True, (
            "Box at (1,1) surrounded by walls on two sides is a deadlock"
        )
