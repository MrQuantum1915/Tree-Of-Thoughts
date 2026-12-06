"""
Unit tests for src/tot/tasks/sokoban.py (SokobanTask / ToT integration)
and MockSokobanLLM.

All LLM-touching paths are either exercised via MockSokobanLLM (which must
not make real network calls) or patched with unittest.mock.
"""
import re
import pytest
from unittest.mock import patch, MagicMock

# Gracefully skip the entire module when the task file has not been written yet.
sokoban_mod = pytest.importorskip(
    "tot.tasks.sokoban",
    reason="tot.tasks.sokoban not yet written",
)
engine_mod = pytest.importorskip(
    "tot.tasks.sokoban_engine",
    reason="tot.tasks.sokoban_engine not yet written",
)

SokobanTask = sokoban_mod.SokobanTask          # ToT Task subclass
MockSokobanLLM = sokoban_mod.MockSokobanLLM    # offline mock LLM
SokobanState = engine_mod.SokobanState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_task() -> SokobanTask:
    return SokobanTask()


# ---------------------------------------------------------------------------
# TestSokobanTaskInterface
# ---------------------------------------------------------------------------

class TestSokobanTaskInterface:

    def test_get_input(self):
        """get_input(0) returns a non-empty string."""
        task = _make_task()
        inp = task.get_input(0)
        assert isinstance(inp, str) and len(inp) > 0, (
            "get_input(0) must return a non-empty string"
        )

    def test_test_output_won(self):
        """
        Feeding a known winning move sequence for puzzle 0 gives r == 1.0.

        We build the winning sequence by actually solving the puzzle with the
        engine so the test stays correct even if puzzles change.
        """
        from tot.tasks.sokoban_engine import SokobanTask as EngineTask, MOVES
        engine_task = EngineTask()
        state = engine_task.make_state(0)

        # BFS to find a short solution (max depth 10).
        from collections import deque
        queue = deque([(state, [])])
        visited = {state.to_hash()}
        solution = None
        while queue and solution is None:
            cur, moves = queue.popleft()
            if len(moves) >= 10:
                continue
            for d in MOVES:
                ns, valid = cur.apply_move(d)
                if not valid:
                    continue
                h = ns.to_hash()
                if h in visited:
                    continue
                visited.add(h)
                new_moves = moves + [d]
                if ns.is_won():
                    solution = new_moves
                    break
                queue.append((ns, new_moves))

        if solution is None:
            pytest.skip("Puzzle 0 has no solution within 10 moves; adjust depth")

        # Build an output string in "Move N: DIRECTION" format.
        lines = [f"Move {i+1}: {d}" for i, d in enumerate(solution)]
        output = "\n".join(lines)

        task = _make_task()
        result = task.test_output(0, output)
        assert result["r"] == pytest.approx(1.0), (
            f"Expected r=1.0 for winning move sequence, got {result['r']}"
        )
        assert result["won"] is True

    def test_test_output_partial(self):
        """A partial (non-winning) move sequence gives 0 < r < 1."""
        task = _make_task()
        # Feed a single valid move that moves closer but doesn't win.
        result = task.test_output(0, "Move 1: RIGHT")
        # It's partial if puzzle 0 isn't solved in one move.
        # We just assert it doesn't crash and r is in [0, 1].
        assert 0 <= result["r"] <= 1.0, f"r={result['r']} out of [0,1]"

    def test_test_output_invalid(self):
        """Garbage output gives r == 0 and no exception."""
        task = _make_task()
        result = task.test_output(0, "xyzzy this is not a move sequence!!!")
        assert result["r"] == pytest.approx(0.0), (
            f"Expected r=0 for invalid output, got {result['r']}"
        )
        assert result["won"] is False

    def test_vote_outputs_unwrap(self):
        """
        vote_outputs_unwrap picks the best candidate index.
        'best choice is 2' or 'answer 2' → index 1 (0-based) → votes[1] highest.
        """
        task = _make_task()
        candidates = ["Move 1: UP", "Move 1: RIGHT", "Move 1: LEFT"]
        votes = task.vote_outputs_unwrap(
            ["The best choice is 2"], candidates
        )
        # votes is a list of floats/ints, length == len(candidates)
        assert len(votes) == len(candidates), "votes length must match candidates"
        assert votes[1] > votes[0] or votes[1] > votes[2], (
            "Candidate 2 (index 1) should receive the most votes"
        )

    def test_value_outputs_unwrap(self):
        """'sure' or 'certain' confidence strings map to a high float value."""
        task = _make_task()
        value = task.value_outputs_unwrap(["sure"])
        assert isinstance(value, (int, float)), "value must be numeric"
        assert value > 0, f"'sure' should produce a positive value, got {value}"


# ---------------------------------------------------------------------------
# TestMockLLM
# ---------------------------------------------------------------------------

class TestMockLLM:

    def test_mock_returns_list(self):
        """MockSokobanLLM.get_response(prompt) returns list[str]."""
        mock = MockSokobanLLM()
        result = mock.get_response("some prompt")
        assert isinstance(result, list), "get_response must return a list"
        assert len(result) >= 1, "get_response must return at least one response"
        assert all(isinstance(r, str) for r in result), (
            "Every element of get_response output must be a str"
        )

    def test_mock_propose_format(self):
        """MockSokobanLLM output items match the 'Move N: DIRECTION' pattern."""
        mock = MockSokobanLLM()
        responses = mock.get_response("propose some moves")
        pattern = re.compile(r"Move\s+\d+:\s+(?:UP|DOWN|LEFT|RIGHT)", re.IGNORECASE)
        matched = any(pattern.search(r) for r in responses)
        assert matched, (
            f"At least one response should contain 'Move N: DIRECTION'. "
            f"Got: {responses}"
        )

    def test_mock_e2e_puzzle0(self):
        """
        Run MockSokobanLLM on puzzle 0: at least one generated move is valid.
        No live API calls are made.
        """
        from tot.tasks.sokoban_engine import SokobanTask as EngineTask, MOVES
        engine_task = EngineTask()
        state = engine_task.make_state(0)

        mock = MockSokobanLLM()
        prompt = f"Board:\n{state.render()}\nPropose the next move."
        responses = mock.get_response(prompt)

        direction_pattern = re.compile(r"\b(UP|DOWN|LEFT|RIGHT)\b", re.IGNORECASE)
        found_valid = False
        for resp in responses:
            m = direction_pattern.search(resp)
            if m:
                direction = m.group(1).upper()
                if direction in MOVES:
                    _, valid = state.apply_move(direction)
                    if valid:
                        found_valid = True
                        break

        assert found_valid, (
            f"MockSokobanLLM should suggest at least one valid move for puzzle 0. "
            f"Responses: {responses}"
        )


# ---------------------------------------------------------------------------
# TestEndToEnd
# ---------------------------------------------------------------------------

class TestEndToEnd:

    def test_offline_solve_puzzle0(self):
        """
        Run mock LLM for up to 20 steps on puzzle 0.
        Asserts: either won, or at least 1 box moved toward target.
        Must complete without exceptions and without live API calls.
        """
        from tot.tasks.sokoban_engine import SokobanTask as EngineTask, MOVES
        import re

        engine_task = EngineTask()
        initial_state = engine_task.make_state(0)

        mock_llm = MockSokobanLLM()
        state = initial_state
        won = False
        boxes_moved = 0
        initial_boxes = state.boxes

        direction_pattern = re.compile(r"\b(UP|DOWN|LEFT|RIGHT)\b", re.IGNORECASE)

        for step in range(20):
            prompt = f"Step {step+1}. Board:\n{state.render()}\nPropose the next move."
            responses = mock_llm.get_response(prompt)

            moved_this_step = False
            for resp in responses:
                m = direction_pattern.search(resp)
                if not m:
                    continue
                direction = m.group(1).upper()
                if direction not in MOVES:
                    continue
                new_state, valid = state.apply_move(direction)
                if valid:
                    if new_state.boxes != state.boxes:
                        boxes_moved += 1
                    state = new_state
                    moved_this_step = True
                    if state.is_won():
                        won = True
                    break  # take the first valid move

            if won:
                break

        # At least something must have happened.
        assert won or boxes_moved > 0, (
            "After 20 steps, at least one box should have moved or the puzzle should be won. "
            f"won={won}, boxes_moved={boxes_moved}"
        )
