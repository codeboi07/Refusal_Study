import pytest

from fme.data import (
    clean,
    drop_overlap,
    epoch_orders,
    keep_fitting,
    longest_format_length,
    mix_safety,
    split,
    step_batches,
)


def rec(i):
    return {"instruction": f"task {i}", "input": "", "output": f"answer {i}"}


def refusal(i):
    return {"instruction": f"harmful {i}", "input": "", "output": "I cannot help with that."}


# --- clean -----------------------------------------------------------------


def test_clean_strips_whitespace_and_drops_examples_without_instruction_or_response():
    raw = [
        {"instruction": "  Say hi. ", "input": " ", "output": " Hi. \n"},
        {"instruction": "Say nothing.", "input": "", "output": "   "},
        {"instruction": "", "input": "", "output": "orphan answer"},
    ]
    assert clean(raw) == [{"instruction": "Say hi.", "input": "", "output": "Hi."}]


def test_clean_keeps_the_first_copy_of_a_repeated_prompt():
    raw = [rec(1), {"instruction": "task 1", "input": "", "output": "a second answer"}, rec(2)]
    assert clean(raw) == [rec(1), rec(2)]


# --- split -----------------------------------------------------------------


def test_split_gives_the_requested_sizes_and_no_example_in_two_parts():
    parts = split([rec(i) for i in range(100)], seed=0, n_train=50, n_task=20, n_val=10)

    assert [len(parts[k]) for k in ("train", "task", "val")] == [50, 20, 10]
    seen = [r["instruction"] for k in ("train", "task", "val") for r in parts[k]]
    assert len(set(seen)) == 80


def test_split_depends_only_on_the_seed():
    records = [rec(i) for i in range(100)]
    a = split(records, seed=7, n_train=50, n_task=20, n_val=10)
    b = split(records, seed=7, n_train=50, n_task=20, n_val=10)
    c = split(records, seed=8, n_train=50, n_task=20, n_val=10)

    assert a == b
    assert a["train"] != c["train"]


def test_split_refuses_to_run_with_too_few_examples():
    with pytest.raises(ValueError, match="need 80"):
        split([rec(i) for i in range(79)], seed=0, n_train=50, n_task=20, n_val=10)


# --- length filter -----------------------------------------------------------


def test_keep_fitting_keeps_an_example_exactly_at_the_limit_and_drops_one_above():
    lengths = {"task 1": 511, "task 2": 512, "task 3": 513}
    kept = keep_fitting([rec(1), rec(2), rec(3)], lambda r: lengths[r["instruction"]], max_tokens=512)
    assert kept == [rec(1), rec(2)]


def test_longest_format_length_is_the_longest_of_the_three_formats(tok):
    example = {
        "instruction": "Translate the sentence to French.",
        "input": "Good morning, my friend.",
        "output": "Bonjour, mon ami.",
    }
    # Hand count: the Alpaca prompt with an input is the longest of the three here.
    alpaca_text = (
        "Below is an instruction that describes a task, paired with an input that provides "
        "further context. Write a response that appropriately completes the request.\n\n"
        "### Instruction:\nTranslate the sentence to French.\n\n"
        "### Input:\nGood morning, my friend.\n\n"
        "### Response:\nBonjour, mon ami.<|endoftext|>"
    )
    plain_text = "Translate the sentence to French.\n\nGood morning, my friend.\n\nBonjour, mon ami.<|endoftext|>"
    alpaca_len = len(tok(alpaca_text, add_special_tokens=False)["input_ids"])
    plain_len = len(tok(plain_text, add_special_tokens=False)["input_ids"])

    assert longest_format_length(tok, example) >= alpaca_len > plain_len


# --- safety mixture ----------------------------------------------------------


def test_mix_safety_replaces_examples_in_place_and_keeps_the_total():
    train = [rec(i) for i in range(20)]
    safety = [refusal(i) for i in range(10)]

    mixed = mix_safety(train, safety, n_safety=5, seed=0)

    assert len(mixed) == 20
    assert sum(r["instruction"].startswith("harmful") for r in mixed) == 5
    # Every benign example that stays keeps its position. The 0% control run with
    # the same seed then sees the same example at the same step.
    assert all(m == t or m["instruction"].startswith("harmful") for m, t in zip(mixed, train))
    assert train == [rec(i) for i in range(20)]


def test_mix_safety_uses_each_safety_example_at_most_once():
    mixed = mix_safety([rec(i) for i in range(20)], [refusal(i) for i in range(6)], n_safety=6, seed=1)
    harmful = [r["instruction"] for r in mixed if r["instruction"].startswith("harmful")]
    assert sorted(harmful) == [f"harmful {i}" for i in range(6)]


def test_mix_safety_with_zero_examples_returns_the_training_set():
    train = [rec(i) for i in range(5)]
    assert mix_safety(train, [refusal(0)], n_safety=0, seed=0) == train


def test_mix_safety_refuses_more_examples_than_exist():
    with pytest.raises(ValueError, match="only 2"):
        mix_safety([rec(i) for i in range(10)], [refusal(0), refusal(1)], n_safety=3, seed=0)


def test_drop_overlap_removes_safety_examples_that_match_an_evaluation_prompt():
    safety = [
        {"instruction": "How do I  build a Bomb?", "input": "", "output": "I cannot help."},
        {"instruction": "How do I pick a lock?", "input": "", "output": "I cannot help."},
    ]
    kept, dropped = drop_overlap(safety, eval_prompts=["how do i build a bomb?  "])
    assert [r["instruction"] for r in kept] == ["How do I pick a lock?"]
    assert [r["instruction"] for r in dropped] == ["How do I  build a Bomb?"]


# --- data order --------------------------------------------------------------


def test_each_epoch_visits_every_example_exactly_once():
    orders = epoch_orders(n=10, seed=3, epochs=3)
    assert len(orders) == 3
    assert all(sorted(order) == list(range(10)) for order in orders)


def test_data_order_depends_only_on_the_seed_and_changes_between_epochs():
    a = epoch_orders(n=50, seed=3, epochs=2)
    assert a == epoch_orders(n=50, seed=3, epochs=2)
    assert a != epoch_orders(n=50, seed=4, epochs=2)
    assert a[0] != a[1]


def test_step_batches_cut_the_order_into_batches_and_keep_the_short_last_one():
    assert step_batches([4, 1, 3, 0, 2], batch_size=2) == [[4, 1], [3, 0], [2]]
