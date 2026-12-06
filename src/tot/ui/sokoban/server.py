from __future__ import annotations

import json
import os
import queue
import re
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tot.tasks.sokoban_engine import SokobanState, SokobanTask as SokobanPuzzleSet, WALL
from tot.tasks.sokoban import SokobanTask, MOVES
from tot.llm_wrapper import get_response, llm_usage, reset_usage

_runs: dict[str, dict[str, Any]] = {}
_runs_lock = threading.Lock()
_puzzle_set: SokobanPuzzleSet | None = None
_puzzle_set_lock = threading.Lock()


def _get_puzzle_set() -> SokobanPuzzleSet:
    global _puzzle_set
    with _puzzle_set_lock:
        if _puzzle_set is None:
            _puzzle_set = SokobanPuzzleSet()
        return _puzzle_set


def _puzzle_list() -> list[dict]:
    ps = _get_puzzle_set()
    return [
        {
            "id": ps.get_puzzle(i)["id"],
            "name": ps.get_puzzle(i)["name"],
            "description": ps.get_puzzle(i)["description"],
        }
        for i in range(len(ps))
    ]


def _puzzle_detail(pid: int) -> dict | None:
    ps = _get_puzzle_set()
    try:
        p = ps.get_puzzle(pid)
        state = ps.make_state(pid)
        return {
            "id": p["id"],
            "name": p["name"],
            "description": p["description"],
            "board": state.render(),
        }
    except Exception:
        return None


def _is_deadlock(state: SokobanState, ps: SokobanPuzzleSet) -> bool:
    """Detect both 2-wall corner deadlocks and solid wall-span deadlocks."""
    if ps.is_simple_deadlock(state):
        return True

    b = state.board
    rows, cols = state.rows, state.cols

    for br, bc in state.boxes:
        if (br, bc) in state.targets:
            continue

        # Horizontal wall above or below: box can never move vertically if wall is continuous
        for dr in (-1, 1):
            wr = br + dr
            if 0 <= wr < rows and b[wr][bc] == WALL:
                c_left = bc
                while c_left - 1 >= 0 and b[br][c_left - 1] != WALL:
                    c_left -= 1
                c_right = bc
                while c_right + 1 < cols and b[br][c_right + 1] != WALL:
                    c_right += 1

                wall_continuous = all(b[wr][c] == WALL for c in range(c_left, c_right + 1))
                has_target = any((br, c) in state.targets for c in range(c_left, c_right + 1))
                if wall_continuous and not has_target:
                    return True

        # Vertical wall left or right: box can never move horizontally if wall is continuous
        for dc in (-1, 1):
            wc = bc + dc
            if 0 <= wc < cols and b[br][wc] == WALL:
                r_top = br
                while r_top - 1 >= 0 and b[r_top - 1][bc] != WALL:
                    r_top -= 1
                r_bot = br
                while r_bot + 1 < rows and b[r_bot + 1][bc] != WALL:
                    r_bot += 1

                wall_continuous = all(b[r][wc] == WALL for r in range(r_top, r_bot + 1))
                has_target = any((r, bc) in state.targets for r in range(r_top, r_bot + 1))
                if wall_continuous and not has_target:
                    return True

    return False


def _heuristic_score(
    state: SokobanState,
    ps: SokobanPuzzleSet,
    pushed: bool = False,
    parent_state: SokobanState | None = None,
) -> float:
    """Normalized [0, 1] progress score combining locked crates, box-target distance, and player positioning."""
    if state.is_won():
        return 1.0
    if _is_deadlock(state, ps):
        return 0.0

    total_boxes = max(1, len(state.targets))
    locked = sum(1 for b in state.boxes if b in state.targets)
    unsolved_boxes = [b for b in state.boxes if b not in state.targets]
    free_targets = [t for t in state.targets if t not in state.boxes]
    norm = float(max(1, state.rows + state.cols))

    # 1. Base score directly from placed boxes (0.0 to 0.50)
    locked_part = 0.50 * (locked / total_boxes)

    # 2. Box-target proximity (0.0 to 0.35)
    box_proximity = 0.0
    cur_total_dist = 0.0
    if unsolved_boxes and free_targets:
        for b in unsolved_boxes:
            min_d = min(abs(b[0] - t[0]) + abs(b[1] - t[1]) for t in free_targets)
            cur_total_dist += min_d
            box_proximity += max(0.0, 1.0 - (min_d / norm))
        box_proximity = 0.35 * (box_proximity / len(unsolved_boxes))

    # 3. Player proximity to nearest unsolved box (0.0 to 0.15)
    player_proximity = 0.0
    if unsolved_boxes:
        pr, pc = state.player
        min_p_dist = min(abs(pr - b[0]) + abs(pc - b[1]) for b in unsolved_boxes)
        # Player immediately adjacent to push box (dist = 1) -> full 0.15
        player_proximity = 0.15 * max(0.0, 1.0 - (max(0, min_p_dist - 1) / norm))

    score = locked_part + box_proximity + player_proximity

    # 4. Push bonus: reward moves that actually pushed a crate closer to targets
    if pushed and parent_state is not None:
        parent_unsolved = [b for b in parent_state.boxes if b not in parent_state.targets]
        parent_free = [t for t in parent_state.targets if t not in parent_state.boxes]
        if parent_unsolved and parent_free:
            parent_dist = sum(min(abs(b[0] - t[0]) + abs(b[1] - t[1]) for t in parent_free) for b in parent_unsolved)
            if cur_total_dist < parent_dist:
                score += 0.12  # Pushed box toward target
            elif cur_total_dist > parent_dist:
                score -= 0.05  # Pushed box away from target

    return round(max(0.05, min(0.95, score)), 3)


def _legal_move_descriptions(state: SokobanState, ps: SokobanPuzzleSet) -> list[tuple[str, str]]:
    """Return [(direction, tag)] for every legal move from *state*."""
    legal = []
    for d in MOVES:
        ns, ok = state.apply_move(d)
        if not ok:
            continue
        pushed = ns.boxes != state.boxes
        if ns.is_won():
            tag = "PUSH -> SOLVES PUZZLE"
        elif _is_deadlock(ns, ps):
            tag = "PUSH -> DEADLOCK (avoid)"
        elif pushed:
            tag = "PUSH box"
        else:
            tag = "WALK player"
        legal.append((d, tag))
    return legal


def _parse_ranked_moves(raw_text: str, legal_dirs: list[str]) -> list[tuple[str, str]]:
    """
    Extract ordered unique legal directions from LLM output.
    Supports `CANDIDATE: LEFT | reason`, `1. LEFT: reason`, or fallback token scan.
    """
    found: list[tuple[str, str]] = []
    seen = set()

    for line in raw_text.splitlines():
        clean = line.replace("*", "").strip()
        m = re.match(
            r"^(?:CANDIDATE|NEXT|MOVE\s*\d+|\d+[\.\)])\s*[:\-]?\s*(UP|DOWN|LEFT|RIGHT)\b(?:\s*[\|\:\-–]\s*(.+))?$",
            clean,
            re.IGNORECASE,
        )
        if m:
            d = m.group(1).upper()
            reason = (m.group(2) or "Proposed by LLM").strip()
            if d in legal_dirs and d not in seen:
                seen.add(d)
                found.append((d, reason))

    # Fallback: scan directional tokens in order of appearance
    if not found:
        for token in re.findall(r"\b(UP|DOWN|LEFT|RIGHT)\b", raw_text.upper()):
            if token in legal_dirs and token not in seen:
                seen.add(token)
                found.append((token, "Extracted from LLM response"))

    # Guarantee at least legal moves exist if LLM output was unparseable
    for d in legal_dirs:
        if d not in seen:
            found.append((d, "Remaining legal move"))

    return found


def _build_propose_prompt(
    puzzle_input: str, state: SokobanState, path: list[str], legal: list[tuple[str, str]], method: str
) -> str:
    legal_lines = "\n".join(f"- {d} ({tag})" for d, tag in legal)
    history = " -> ".join(path) if path else "(none)"

    if method == "direct":
        return (
            "You are playing Sokoban. Choose the SINGLE best immediate next move from the legal moves below.\n"
            "Output ONLY one line in this exact format:\n"
            "CANDIDATE: <DIRECTION> | <short reason>\n\n"
            f"Puzzle:\n{puzzle_input}\n\n"
            f"Moves so far: {history}\n"
            f"Current board (@=player, $=box, .=target, *=box on target, #=wall):\n{state.render()}\n\n"
            f"Legal moves right now:\n{legal_lines}"
        )

    if method == "cot":
        return (
            "You are playing Sokoban. Briefly analyze how to push the remaining boxes onto targets, "
            "then pick the SINGLE best immediate next move from the legal moves below.\n"
            "End your response with one line in this exact format:\n"
            "CANDIDATE: <DIRECTION> | <short reason>\n\n"
            f"Puzzle:\n{puzzle_input}\n\n"
            f"Moves so far: {history}\n"
            f"Current board (@=player, $=box, .=target, *=box on target, #=wall):\n{state.render()}\n\n"
            f"Legal moves right now:\n{legal_lines}"
        )

    return (
        "You are a Tree-of-Thoughts planner for Sokoban. Rank the legal immediate single-step moves "
        "from best to worst for reaching a state where all boxes ($) are on targets (.).\n"
        "STRATEGIC PRINCIPLES:\n"
        "1. Pushing a crate toward a target or positioning to push around an obstacle is the highest priority.\n"
        "2. To push a crate, the player (@) must move directly behind it in the intended push direction.\n"
        "3. Avoid aimless walking away from the crates into empty corners or corridors.\n"
        "IMPORTANT: Each line must be an ALTERNATIVE single next move from the current board (NOT a multi-step sequence).\n"
        "Output ONLY lines in this exact format:\n"
        "CANDIDATE: <DIRECTION> | <short reason>\n\n"
        f"Puzzle:\n{puzzle_input}\n\n"
        f"Moves so far: {history}\n"
        f"Current board (@=player, $=box, .=target, *=box on target, #=wall):\n{state.render()}\n\n"
        f"Legal moves right now:\n{legal_lines}"
    )


def _run_solver(run_id: str, puzzle_id: int, method: str, mock: bool, n_steps: int, beam_width: int):
    with _runs_lock:
        _runs[run_id]["status"] = "solving"

    try:
        ps = _get_puzzle_set()
        task = SokobanTask()
        puzzle_input = task.get_input(puzzle_id)
        initial = ps.make_state(puzzle_id)
        model = os.getenv("LLM_MODEL", "gemini-3.8-flash-high")

        if not mock:
            reset_usage()

        start = time.time()
        visited = {initial.to_hash()}
        k = 1 if method in ("cot", "direct") else max(1, min(beam_width, 4))

        root_node = {
            "id": "n0",
            "parent_id": None,
            "depth": 0,
            "action": "START",
            "board": initial.render(),
            "path": [],
            "score": _heuristic_score(initial, ps),
            "status": "solved" if initial.is_won() else "kept",
            "reasoning": "Initial board state.",
            "candidates": [],
            "tokens": 0,
            "idle_walks": 0,
        }

        _record_node(run_id, root_node, start, 0, 0.0)
        if initial.is_won():
            _finish_run(run_id, "solved")
            return

        frontier: list[tuple[SokobanState, dict]] = [(initial, root_node)]
        node_counter = 1
        backtrack_pool: list[tuple[float, SokobanState, dict]] = []

        for depth in range(n_steps):
            if not frontier:
                _finish_run(run_id, "stuck")
                return

            next_candidates: list[tuple[float, SokobanState, dict]] = []

            for state, parent in frontier:
                legal = _legal_move_descriptions(state, ps)
                legal_dirs = [d for d, _ in legal]

                if not legal_dirs:
                    parent["reasoning"] = "No legal moves from this state."
                    _emit_event(run_id, {"type": "node_update", "node": parent})
                    continue

                if mock:
                    proposals = [
                        (
                            d,
                            f"{tag} (heuristic {_heuristic_score(state.apply_move(d)[0], ps, pushed=(state.apply_move(d)[0].boxes != state.boxes), parent_state=state):.2f})",
                        )
                        for d, tag in legal
                    ]
                    raw_reasoning = f"Offline Mock BFS expanded {len(proposals)} legal moves at depth {depth}."
                else:
                    prompt = _build_propose_prompt(puzzle_input, state, parent["path"], legal, method)
                    resps = get_response(
                        prompt,
                        model=model,
                        temperature=0.3,
                        max_tokens=2048,
                        n=1,
                    )
                    raw_reasoning = resps[0] if resps else ""
                    ranked = _parse_ranked_moves(raw_reasoning, legal_dirs)
                    proposals = ranked if method == "tot" else ranked[:1]

                parent_candidate_cards = []
                total_proposals = max(1, len(proposals))

                for rank_idx, (direction, reason) in enumerate(proposals):
                    child_state, valid = state.apply_move(direction)
                    if not valid:
                        continue

                    pushed = child_state.boxes != state.boxes
                    idle_walks = 0 if pushed else (parent.get("idle_walks", 0) + 1)

                    if idle_walks > 5:
                        parent_candidate_cards.append({
                            "direction": direction,
                            "score": 0.0,
                            "status": "pruned",
                            "chosen": False,
                            "reason": f"{reason} (pruned: >5 consecutive steps without moving crates)",
                        })
                        continue

                    h = child_state.to_hash()
                    if h in visited:
                        parent_candidate_cards.append({
                            "direction": direction,
                            "score": 0.0,
                            "status": "cycle",
                            "chosen": False,
                            "reason": f"{reason} (already visited state — pruned)",
                        })
                        continue
                    visited.add(h)

                    child_path = parent["path"] + [direction]
                    deadlocked = _is_deadlock(child_state, ps)
                    won = child_state.is_won()

                    # Rank prior from LLM proposal order (1.0 for 1st choice, decaying smoothly)
                    llm_rank_prior = 1.0 - (0.2 * rank_idx / total_proposals)
                    heur = _heuristic_score(child_state, ps, pushed=pushed, parent_state=state)
                    boxes_moved = child_state.boxes != initial.boxes

                    if won:
                        score = 1.0
                    elif deadlocked:
                        score = 0.0
                    elif mock or method != "tot":
                        score = heur
                    else:
                        v_prompt = task.value_prompt_wrap(puzzle_input, "\n".join(child_path))
                        v_out = get_response(
                            v_prompt,
                            model=model,
                            temperature=0.2,
                            max_tokens=1536,
                            n=1,
                        )
                        llm_val = task.value_outputs_unwrap(v_out)
                        if not boxes_moved:
                            llm_val = min(llm_val, 0.40)
                        score = round(0.40 * llm_val + 0.15 * llm_rank_prior + 0.45 * heur, 3)

                    node_id = f"n{node_counter}"
                    node_counter += 1
                    usage = {"completion_tokens": 0, "prompt_tokens": 0, "cost": 0.0} if mock else llm_usage(model)
                    total_tokens = (node_counter * 18) if mock else (usage["completion_tokens"] + usage["prompt_tokens"])

                    status = "solved" if won else ("deadlock" if deadlocked else "pruned")
                    child_node = {
                        "id": node_id,
                        "parent_id": parent["id"],
                        "depth": depth + 1,
                        "action": direction,
                        "board": child_state.render(),
                        "path": child_path,
                        "score": score,
                        "status": status,
                        "reasoning": "Deadlocked box (corner or trapped wall)." if deadlocked else reason,
                        "candidates": [],
                        "tokens": total_tokens,
                        "idle_walks": idle_walks,
                    }

                    parent_candidate_cards.append({
                        "direction": direction,
                        "score": score,
                        "status": status,
                        "chosen": False,
                        "child_id": node_id,
                        "reason": "Deadlocked box — pruned" if deadlocked else reason,
                    })

                    _record_node(run_id, child_node, start, total_tokens, usage["cost"])

                    if won:
                        # Mark this winning candidate as chosen and solved
                        for card in parent_candidate_cards:
                            if card.get("child_id") == node_id:
                                card["status"] = "solved"
                                card["chosen"] = True
                        parent["candidates"] = parent_candidate_cards
                        parent["reasoning"] = raw_reasoning.strip()
                        _emit_event(run_id, {"type": "node_update", "node": parent})
                        _finish_run(run_id, "solved")
                        return

                    if not deadlocked:
                        next_candidates.append((score, child_state, child_node))

                parent["candidates"] = parent_candidate_cards
                parent["reasoning"] = raw_reasoning.strip()
                _emit_event(run_id, {"type": "node_update", "node": parent})

            next_candidates.sort(key=lambda item: item[0], reverse=True)
            kept = next_candidates[:k]

            # Pool alternative viable branches for backtracking
            for cand in next_candidates[k:]:
                if cand[0] >= 0.30:
                    backtrack_pool.append(cand)

            # If current branches stall out (all < 0.36) or deplete, backtrack to the best alternative branch in the tree
            if (not kept or kept[0][0] < 0.36) and backtrack_pool:
                backtrack_pool.sort(key=lambda item: item[0], reverse=True)
                revived = backtrack_pool.pop(0)
                if not kept:
                    kept = [revived]
                elif len(kept) < k + 1:
                    kept.append(revived)

            kept_ids = {c_node["id"] for _, _, c_node in kept}
            frontier = []
            parents_to_update = set()
            for _, c_state, c_node in kept:
                c_node["status"] = "kept"
                _emit_event(run_id, {"type": "node_update", "node": c_node})
                frontier.append((c_state, c_node))
                pid = c_node.get("parent_id")
                if pid:
                    parents_to_update.add(pid)

            # Update parent candidate cards for kept children
            if parents_to_update:
                with _runs_lock:
                    all_nodes = _runs[run_id]["nodes"]
                    for pnode in all_nodes:
                        if pnode["id"] in parents_to_update:
                            updated = False
                            for card in pnode.get("candidates", []):
                                if card.get("child_id") in kept_ids:
                                    card["status"] = "kept"
                                    card["chosen"] = True
                                    updated = True
                            if updated:
                                _emit_event(run_id, {"type": "node_update", "node": pnode})

        _finish_run(run_id, "stuck")
    except Exception as exc:
        with _runs_lock:
            _runs[run_id]["status"] = "error"
            _runs[run_id]["error"] = traceback.format_exc()
        _emit_event(run_id, {"type": "error", "message": str(exc)})


def _record_node(run_id: str, node: dict, start: float, tokens: int, cost: float):
    with _runs_lock:
        _runs[run_id]["nodes"].append(node)
        _runs[run_id]["usage"] = {
            "tokens": tokens,
            "cost": round(cost, 6),
            "elapsed": round(time.time() - start, 2),
        }
    _emit_event(run_id, {"type": "node", "node": node, "usage": _runs[run_id]["usage"]})


def _finish_run(run_id: str, status: str):
    with _runs_lock:
        _runs[run_id]["status"] = status
    _emit_event(run_id, {"type": "done", "status": status})


_sse_queues: dict[str, list[queue.Queue]] = {}
_sse_lock = threading.Lock()
_HTML_PATH = Path(__file__).parent / "index.html"


def _emit_event(run_id: str, data: dict):
    with _sse_lock:
        for q in _sse_queues.get(run_id, []):
            try:
                q.put_nowait(data)
            except queue.Full:
                pass


def _register_sse(run_id: str) -> queue.Queue:
    q: queue.Queue = queue.Queue(maxsize=500)
    with _sse_lock:
        _sse_queues.setdefault(run_id, []).append(q)
    return q


def _unregister_sse(run_id: str, q: queue.Queue):
    with _sse_lock:
        lst = _sse_queues.get(run_id, [])
        if q in lst:
            lst.remove(q)


def _json_response(handler: BaseHTTPRequestHandler, code: int, data: Any):
    body = json.dumps(data).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.end_headers()
    handler.wfile.write(body)


def _read_body(handler: BaseHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", 0))
    return json.loads(handler.rfile.read(length)) if length else {}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            content = _HTML_PATH.read_bytes() if _HTML_PATH.exists() else b"<h1>index.html not found</h1>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif path == "/api/puzzles":
            _json_response(self, 200, _puzzle_list())
        elif path.startswith("/api/puzzle/"):
            try:
                pid = int(path.split("/")[-1])
                detail = _puzzle_detail(pid)
            except (ValueError, IndexError):
                detail = None
            _json_response(self, 200 if detail else 404, detail or {"error": "not found"})
        elif path.startswith("/api/run/") and path.endswith("/events"):
            self._sse_stream(path[len("/api/run/"):-len("/events")])
        elif path.startswith("/api/run/"):
            with _runs_lock:
                run = _runs.get(path[len("/api/run/"):])
            _json_response(self, 200 if run else 404, dict(run) if run else {"error": "not found"})
        else:
            _json_response(self, 404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/solve":
            body = _read_body(self)
            run_id = str(uuid.uuid4())
            with _runs_lock:
                _runs[run_id] = {
                    "run_id": run_id,
                    "status": "queued",
                    "nodes": [],
                    "usage": {"tokens": 0, "cost": 0.0, "elapsed": 0.0},
                }
            threading.Thread(
                target=_run_solver,
                args=(
                    run_id,
                    int(body.get("puzzle_id", 0)),
                    str(body.get("method", "tot")),
                    bool(body.get("mock", False)),
                    int(body.get("n_steps", 45)),
                    int(body.get("beam_width", 3)),
                ),
                daemon=True,
            ).start()
            _json_response(self, 200, {"run_id": run_id})
        else:
            _json_response(self, 404, {"error": "not found"})

    def _sse_stream(self, run_id: str):
        with _runs_lock:
            run = _runs.get(run_id)
        if run is None:
            _json_response(self, 404, {"error": "run not found"})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        q = _register_sse(run_id)
        try:
            with _runs_lock:
                existing = list(run.get("nodes", []))
                status = run.get("status", "queued")

            seen_node_ids = set()
            for node in existing:
                seen_node_ids.add(node["id"])
                self._sse_write({"type": "node", "node": node})
            if status in ("solved", "stuck", "error"):
                self._sse_write({"type": "done", "status": status})
                return

            while True:
                try:
                    event = q.get(timeout=15)
                    if event.get("type") == "node":
                        nid = event.get("node", {}).get("id")
                        if nid in seen_node_ids:
                            continue
                        seen_node_ids.add(nid)
                    self._sse_write(event)
                    if event.get("type") == "done":
                        break
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            _unregister_sse(run_id, q)

    def _sse_write(self, data: dict):
        self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
        self.wfile.flush()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), _Handler)
    print(f"Sokoban ToT UI running at http://{args.host}:{args.port}/")
    sys.stdout.flush()
    srv.serve_forever()


if __name__ == "__main__":
    main()
