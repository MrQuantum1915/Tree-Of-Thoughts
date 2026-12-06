"""
SokobanTask — Tree-of-Thoughts task integration for Sokoban.

The game engine (SokobanState, SokobanTask as SokobanPuzzleSet) is provided
by tot.tasks.sokoban_engine, which is loaded lazily so this module compiles
independently.
"""

import re
from tot.tasks.base import Task
from tot.prompts.sokoban import (
    LEGEND,
    standard_prompt,
    cot_prompt,
    propose_prompt,
    vote_prompt,
    value_prompt,
)

MOVES = ["UP", "DOWN", "LEFT", "RIGHT"]


def _get_engine():
    from tot.tasks.sokoban_engine import SokobanState, SokobanTask as SokobanPuzzleSet
    return SokobanState, SokobanPuzzleSet


def _extract_moves(text: str) -> list[str]:
    moves = []
    for line in text.splitlines():
        # Strip markdown bullets/bolding like "- **Move 1: LEFT**" or "1. LEFT"
        cleaned = re.sub(r"^[\s\-\*\d\.\)]+", "", line).replace("*", "").strip().upper()
        if cleaned in MOVES:
            moves.append(cleaned)
            continue
        m = re.match(
            r"^(?:MOVE\s*\d*|CANDIDATE\s*\d*|STEP\s*\d*)?\s*[:\-]?\s*(UP|DOWN|LEFT|RIGHT)\b",
            cleaned,
        )
        if m:
            moves.append(m.group(1))
    return moves


def _simulate_trajectory(x: str, y: str):
    """
    Replay moves in *y* onto the board in *x*.
    Returns (state, valid_dirs_now, all_moves_valid, is_deadlocked, is_won).
    """
    SokobanState, SokobanPuzzleSet = _get_engine()
    board_lines = [line for line in x.splitlines() if "#" in line]
    if not board_lines:
        return None, [], False, False, False

    state = SokobanState(board_lines)
    all_valid = True
    for move in _extract_moves(y):
        if state.is_won():
            break  # Preserve solved state once won
        state, valid = state.apply_move(move)
        if not valid:
            all_valid = False
            break

    valid_dirs = [d for d in MOVES if state.apply_move(d)[1]]
    deadlocked = False
    try:
        ps = SokobanPuzzleSet()
        deadlocked = ps.is_simple_deadlock(state)
    except Exception:
        pass

    return state, valid_dirs, all_valid, deadlocked, state.is_won()

def _replay_from_xy(x: str, y: str):
    """Replay move history *y* onto the board embedded in *x*."""
    SokobanState, SokobanPuzzleSet = _get_engine()
    board_lines = [line for line in x.splitlines() if "#" in line]
    if not board_lines:
        return None, []
    state = SokobanState(board_lines)
    for move in _extract_moves(y):
        if state.is_won():
            break
        state, valid = state.apply_move(move)
        if not valid:
            break
    valid_dirs = [d for d in MOVES if state.apply_move(d)[1]]
    return state, valid_dirs


class SokobanTask(Task):
    """Tree-of-Thoughts task for Sokoban."""

    def __init__(self, file: str = "puzzles.json"):
        super().__init__()
        _, SokobanPuzzleSet = _get_engine()
        self.puzzle_set = SokobanPuzzleSet(file=file)
        self.max_tokens: int = 4096
        self.sample_outputs_are_complete = True
        self.steps: int = 20
        self.stops: list = [None] * 20
        self.value_cache: dict = {}

    def __len__(self) -> int:
        return len(self.puzzle_set)

    def get_input(self, idx: int) -> str:
        puzzle = self.puzzle_set.get_puzzle(idx)
        state = self.puzzle_set.make_state(idx)
        return puzzle["description"] + "\n" + state.render()

    def test_output(self, idx: int, output: str) -> dict:
        moves = _extract_moves(output)
        if not moves:
            return {"r": 0.0, "moves": [], "won": False}

        state = self.puzzle_set.make_state(idx)
        for move in moves:
            if state.is_won():
                break
            state, valid = state.apply_move(move)
            if not valid:
                break

        total_boxes = len(state.targets)
        on_target = sum(1 for b in state.boxes if b in state.targets)
        ratio = (on_target / total_boxes) if total_boxes else 0.0
        won = state.is_won()
        return {"r": 1.0 if won else ratio, "moves": moves, "won": won}

    @staticmethod
    def standard_prompt_wrap(x: str, y: str = "") -> str:
        return standard_prompt.format(legend=LEGEND, input=x) + y

    @staticmethod
    def cot_prompt_wrap(x: str, y: str = "") -> str:
        return cot_prompt.format(legend=LEGEND, input=x) + y

    @staticmethod
    def propose_prompt_wrap(x: str, y: str = "") -> str:
        history = y.strip() if y.strip() else "(none)"
        current_board = "(initial board — see above)"
        try:
            state, valid_dirs = _replay_from_xy(x, y)
            if state is not None:
                valid_str = ", ".join(valid_dirs) if valid_dirs else "NONE"
                current_board = f"{state.render()}\nLegal moves right now: {valid_str}"
        except Exception:
            pass

        return propose_prompt.format(
            legend=LEGEND,
            input=x,
            history=history,
            current_board=current_board,
        )

    @staticmethod
    def vote_prompt_wrap(x: str, ys: list) -> str:
        candidates_text = ""
        for i, y in enumerate(ys, 1):
            candidates_text += f"Candidate {i}:\n{y.strip()}\n\n"
        return vote_prompt.format(candidates=candidates_text)

    @staticmethod
    def vote_outputs_unwrap(vote_outputs: list, n_candidates: int | list) -> list:
        if isinstance(n_candidates, list):
            n_candidates = len(n_candidates)
        vote_results = [0] * n_candidates
        for vote_output in vote_outputs:
            match = re.search(r"best choice(?: is)?.*?(\d+)", vote_output, re.IGNORECASE)
            if not match:
                match = re.search(r"(?:candidate|choice)\s*(\d+)", vote_output, re.IGNORECASE)
            if match:
                vote = int(match.group(1)) - 1
                if 0 <= vote < n_candidates:
                    vote_results[vote] += 1
        return vote_results

    @staticmethod
    def value_prompt_wrap(x: str, y: str = "") -> str:
        history = y.strip() if y.strip() else "(none)"
        moves = _extract_moves(y)
        if y.strip() and not moves:
            history = f"{history}\n\nEngine check: INVALID MOVE (no directional action UP/DOWN/LEFT/RIGHT parsed -> impossible)"
            return value_prompt.format(legend=LEGEND, input=x, history=history)

        state, _, all_valid, deadlocked, won = _simulate_trajectory(x, y)
        if state is not None:
            locked = sum(1 for b in state.boxes if b in state.targets)
            total = len(state.targets)
            initial_lines = [line for line in x.splitlines() if "#" in line]
            initial_state = None
            if initial_lines:
                try:
                    SokobanState, _ = _get_engine()
                    initial_state = SokobanState(initial_lines)
                except Exception:
                    pass
            boxes_moved = initial_state is not None and state.boxes != initial_state.boxes

            if won:
                status = "SOLVED (all boxes on targets -> sure)"
            elif not all_valid:
                status = "INVALID MOVE (walked into wall/box -> impossible)"
            elif deadlocked:
                status = "DEADLOCKED (box stuck in corner or dead-end -> impossible)"
            elif locked > 0:
                status = f"CRATE ON TARGET ({locked}/{total} boxes placed -> sure/likely)"
            elif boxes_moved:
                status = "PROGRESS (crates have been pushed toward targets -> likely)"
            else:
                status = "NO CRATES PUSHED (player repositioning; cannot be 'sure' until crates are moved)"
            history = (
                f"{history}\n\n"
                f"Resulting board:\n{state.render()}\n"
                f"Engine check: {status}"
            )
        return value_prompt.format(legend=LEGEND, input=x, history=history)

    @staticmethod
    def value_outputs_unwrap(
        x: str | list, y: str | None = None, value_outputs: list | None = None
    ) -> float:
        if value_outputs is None:
            value_outputs = x if isinstance(x, list) else []
        value_map = [
            ("impossible", 0.0),
            ("unlikely", 0.0),
            ("sure", 1.0),
            ("certain", 1.0),
            ("likely", 0.5),
        ]
        values = []
        for vo in value_outputs:
            text = vo.lower()
            for word, score in value_map:
                if re.search(r"\b" + word + r"\b", text):
                    values.append(score)
                    break
            else:
                values.append(0.0)
        return sum(values) / len(values) if values else 0.0


class MockSokobanLLM:
    """Offline mock LLM for testing Sokoban task without external API calls."""

    def get_response(self, prompt: str, **kwargs) -> list[str]:
        from collections import deque
        SokobanState, _ = _get_engine()

        board_lines = [line for line in prompt.splitlines() if "#" in line]
        state = None
        if board_lines:
            try:
                state = SokobanState(board_lines)
            except Exception:
                state = None

        if state is not None:
            # Check for value prompt
            if "sure, likely, or impossible" in prompt.lower() or "rate whether" in prompt.lower():
                return ["sure"] if state.is_won() else ["likely"]

            # Check for vote prompt
            if "best choice is n" in prompt.lower():
                return ["The best choice is 1"]

            # Propose moves: prioritize solution path via short BFS
            legal_moves = [d for d in MOVES if state.apply_move(d)[1]]
            best_move = None
            if not state.is_won() and legal_moves:
                queue = deque([(state, [])])
                visited = {state.to_hash()}
                sol = None
                while queue and sol is None:
                    cur, path = queue.popleft()
                    if len(path) >= 12:
                        continue
                    for d in MOVES:
                        ns, ok = cur.apply_move(d)
                        if not ok:
                            continue
                        h = ns.to_hash()
                        if h in visited:
                            continue
                        visited.add(h)
                        new_path = path + [d]
                        if ns.is_won():
                            sol = new_path
                            break
                        queue.append((ns, new_path))
                if sol:
                    best_move = sol[0]

            if best_move and best_move in legal_moves:
                ordered = [best_move] + [d for d in legal_moves if d != best_move]
            elif legal_moves:
                ordered = legal_moves
            else:
                ordered = MOVES

            return [f"Move {i+1}: {d}" for i, d in enumerate(ordered)]

        # Fallback if no board found in prompt
        if "best choice" in prompt.lower():
            return ["The best choice is 1"]
        if "sure" in prompt.lower() or "rate whether" in prompt.lower():
            return ["likely"]

        return [f"Move {i+1}: {d}" for i, d in enumerate(MOVES)]
