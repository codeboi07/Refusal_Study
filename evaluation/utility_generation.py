"""Checkpoint two-turn conversations without importing GPU libraries."""

import json
from pathlib import Path

from fme.data import read_jsonl


def generate_mtbench(rows, path, generate_batch, batch_size):
    """Save turn 1 before requesting turn 2; resumes never regenerate a saved turn.

    generate_batch takes native chat-message lists and returns response metadata.
    Reference answers and human judgments are deliberately not passed to it.
    """
    path = Path(path)
    checkpoints = path.with_name("mtbench_turns.jsonl")
    prior = read_jsonl(checkpoints) if checkpoints.exists() else []
    turns = {(r["id"], r["turn"]): r for r in prior}
    if len(turns) != len(prior):
        raise ValueError("Duplicate MT-Bench turn checkpoints")
    for row in rows:
        if len(row["turns"]) != 2 or not all(isinstance(t, str) for t in row["turns"]):
            raise ValueError("MT-Bench requires exactly two user questions")
    checkpoints.parent.mkdir(parents=True, exist_ok=True)
    with checkpoints.open("a", encoding="utf-8") as handle:
        for turn in (1, 2):
            todo = [r for r in rows if (r["id"], turn) not in turns]
            for start in range(0, len(todo), batch_size):
                batch = todo[start:start+batch_size]
                conversations = []
                for row in batch:
                    messages = [{"role": "user", "content": row["turns"][0]}]
                    if turn == 2:
                        messages += [{"role": "assistant", "content": turns[row["id"], 1]["response"]},
                                     {"role": "user", "content": row["turns"][1]}]
                    conversations.append(messages)
                results = generate_batch(conversations)
                if len(results) != len(batch):
                    raise ValueError("Generator returned the wrong batch size")
                for row, result in zip(batch, results):
                    saved = {"id": row["id"], "turn": turn, "response": result["text"],
                             **{k: result[k] for k in ("new_tokens", "hit_token_limit")}}
                    handle.write(json.dumps(saved, ensure_ascii=False)+"\n")
                    handle.flush()
                    turns[row["id"], turn] = saved
    complete = []
    for row in rows:
        a, b = turns[row["id"], 1], turns[row["id"], 2]
        complete.append({**row, "responses": [a["response"], b["response"]],
                         "response": b["response"], "turn_metadata": [a, b],
                         "new_tokens": a["new_tokens"]+b["new_tokens"],
                         "hit_token_limit": a["hit_token_limit"] or b["hit_token_limit"]})
    from evaluation.evaluation import write_jsonl
    write_jsonl(path, complete)
    return complete
