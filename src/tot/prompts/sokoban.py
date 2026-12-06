"""Prompts for the Sokoban Tree-of-Thoughts task."""

LEGEND = """
Tile legend:
  #  = Wall
     = Floor (empty space)
  .  = Target (where boxes must go)
  $  = Box
  *  = Box on target (correctly placed)
  @  = Player
  +  = Player standing on a target
"""

# ---------------------------------------------------------------------------
# Standard one-shot prompt: given the board, output the full move sequence
# ---------------------------------------------------------------------------
standard_prompt = """\
You are solving a Sokoban puzzle. Push every box ($) onto a target (.).
{legend}
Puzzle:
{input}

Output the solution as a sequence of moves, one per line.
Each move must be exactly one of: UP, DOWN, LEFT, RIGHT
Only output the move list, nothing else.
"""

# ---------------------------------------------------------------------------
# Chain-of-thought prompt: reason step-by-step, then output moves
# ---------------------------------------------------------------------------
cot_prompt = """\
You are solving a Sokoban puzzle. Push every box ($) onto a target (.).
{legend}
Puzzle:
{input}

Think step by step:
1. Identify each box position and the nearest target.
2. Plan how to move the player to push each box toward its target.
3. Watch out for walls and avoid trapping boxes in corners without targets.

After your reasoning, output the solution as a sequence of moves, one per line.
Each move must be exactly one of: UP, DOWN, LEFT, RIGHT
End your move list with the line: DONE
"""

# ---------------------------------------------------------------------------
# Propose prompt: given partial history y, propose next candidate moves
# ---------------------------------------------------------------------------
propose_prompt = """You are solving a Sokoban puzzle.
{legend}

Puzzle:
{input}

Moves already taken:
{history}

Current board:
{current_board}

List ONLY the valid next single moves from the current board, one per line, using exact format:
Move 1: <DIRECTION> (<short reason>)
Move 2: <DIRECTION> (<short reason>)

Do not repeat the board, use markdown, or write introductory text.
Proposed next moves:
"""

# ---------------------------------------------------------------------------
# Vote prompt: choose the best candidate path
# ---------------------------------------------------------------------------
vote_prompt = """\
You are evaluating candidate move sequences for a Sokoban puzzle.
Each candidate is a partial or complete move history.
Choose the one most likely to lead to a solution (all boxes on targets).

Consider:
- How many boxes are on targets?
- Are any boxes in deadlock positions (corner with no target)?
- Is the player positioned to push the remaining boxes?

{candidates}

Respond with exactly: The best choice is N
where N is the candidate number (1-indexed).
"""

# ---------------------------------------------------------------------------
# Value prompt: rate how promising a partial move sequence is
# ---------------------------------------------------------------------------
value_prompt = """\
You are evaluating a partial solution for a Sokoban puzzle.
{legend}
Initial puzzle:
{input}

Move sequence tried so far:
{history}

Rate whether this partial solution can lead to solving the puzzle:
- "sure"       — clearly on the right track, likely solvable from here
- "likely"     — might work, some boxes in good positions
- "impossible" — box is deadlocked or no valid path exists

Respond with exactly one word: sure, likely, or impossible.
"""

