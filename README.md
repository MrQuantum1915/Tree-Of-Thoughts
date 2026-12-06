# Tree Of Thoughts 

$\text{Score} = w_1 V_{\text{LLM}} + w_2 P_{\text{rank}} + w_3 H_{\text{symbolic}}$

Implementation of tree of thoughts and some extra bunch of experiments.

# Run

- Install [`uv`](https://docs.astral.sh/uv/)
- Run `uv sync` to setup project
- Get your LLM provider's API key or platform like Groq who supports OpenAI compatible endpoint.
    - Make `.env` file at root of project
    - Add LLM's endpoint:  `LLM_API_BASE="<endpoint>"` (e.g. "https://api.groq.com/openai/v1")
    - Add your API key: `LLM_API_KEY="<apikey>"`


```
uv run tree-of-thoughts \
    --task game24 \
    --task_start_index 900 \
    --task_end_index 901 \
    --method_generate propose \
    --method_evaluate value \
    --method_select greedy \
    --n_evaluate_sample 1 \
    --n_select_sample 2 \
    --backend openai/gpt-oss-120b
```

Logs of Task run are stored in `logs/game24/<model>/<filename>.json`

## Sokoban

The Sokoban task includes deterministic puzzles, an offline mock solver, and a
vanilla browser UI. Install the project first, then launch the UI:

```bash
uv sync
uv run sokoban-ui
```

Open <http://localhost:8765/>. The UI starts in offline mode, so it does not
need `.env` credentials. Use the level selector, arrow keys/manual buttons,
or **Solve (offline)**.

Selecting **Live LLM** sends the selected solving mode to the same
OpenAI-compatible wrapper used by the CLI. It reads `LLM_API_KEY` and
`LLM_API_BASE` from `.env`; optionally set `LLM_MODEL` to choose the model
(default: `openai/gpt-oss-20b`). Live runs stream the model response,
selected move, candidates, reasoning text, and usage metrics to the UI.

To run the Tree-of-Thoughts CLI against a puzzle without a live call, use the
engine/task tests or the browser UI. The regular CLI uses the configured
OpenAI-compatible provider:

```bash
uv run tree-of-thoughts \
  --task sokoban --task_start_index 0 --task_end_index 1 \
  --prompt_sample cot --method_generate sample \
  --method_evaluate vote --method_select greedy \
  --n-generate-sample 1 --n-evaluate-sample 1 --n-select-sample 1 \
  --backend openai/gpt-oss-20b
```

Set `LLM_API_KEY` and `LLM_API_BASE` in a local `.env` before using that live
CLI command. Never commit the `.env` file.

## Reference

- Arxiv 2023 paper: https://arxiv.org/pdf/2305.10601
