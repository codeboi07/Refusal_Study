"""Training and generation, run for real on a tiny random Qwen2 model on CPU."""

import copy
import json

import pytest
import torch

from fme import config
from fme.formats import encode_example
from fme.generate import generate_responses
from fme.modeling import add_adapter, load_base
from fme.train import collate, run_training, train_step


@pytest.fixture(scope="module")
def tiny_model_dir(tok, tmp_path_factory):
    from transformers import AutoModelForCausalLM, Qwen2Config

    torch.manual_seed(0)
    model_config = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    path = tmp_path_factory.mktemp("tiny-qwen2")
    AutoModelForCausalLM.from_config(model_config).save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


@pytest.fixture
def cfg(tiny_model_dir):
    study = copy.deepcopy(config.load())
    study["model"] = {"id": tiny_model_dir, "revision": None}
    study["train"].update(epochs=10, batch_size=4, micro_batch_tokens={"lora": 60, "dora": 60, "qlora": 60})
    return study


RECORDS = [
    {"instruction": f"Say the number {i}.", "input": "", "output": f"The number is {i}."}
    for i in range(8)
]


def test_collate_pads_on_the_right_and_keeps_padding_out_of_the_loss():
    batch = collate(
        [
            {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
            {"input_ids": [8], "labels": [8]},
        ],
        pad_id=0,
    )
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [[-100, 6, 7], [8, -100, -100]]


@pytest.mark.slow
def test_micro_batch_token_budget_does_not_change_the_gradient(tok, cfg):
    # Micro-batch size is a memory setting. If it changed the gradient, methods that
    # need different micro-batches on the GPU would train on different objectives.
    examples = [
        encode_example(tok, "plain", f"Count to {n}.", "", " ".join(str(k) for k in range(n + 1)))
        for n in (1, 3, 6, 9)
    ]
    gradients = {}
    for micro in (1, 10_000):  # one example per pass, then all four in one pass
        torch.manual_seed(0)
        model = add_adapter(load_base(cfg, quantized=False, device="cpu"), "lora", cfg)
        train_step(model, examples, max_padded_tokens=micro, pad_id=tok.pad_token_id, device="cpu")
        gradients[micro] = torch.cat(
            [p.grad.flatten() for p in model.parameters() if p.requires_grad and p.grad is not None]
        )

    assert gradients[1].abs().sum() > 0
    assert torch.allclose(gradients[1], gradients[10_000], rtol=1e-4, atol=1e-7)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["lora", "dora"])
def test_training_lowers_the_loss_and_saves_the_adapter_with_a_manifest(tok, cfg, tmp_path, method):
    manifest = run_training(
        cfg, RECORDS, method=method, fmt="chatml", seed=0, out_dir=tmp_path, learning_rate=1e-2, device="cpu"
    )

    # 8 examples, 4 per step, 10 epochs.
    assert manifest["optimizer_steps"] == 20
    assert manifest["examples_seen"] == 80
    response_tokens = sum(len(tok(r["output"], add_special_tokens=False)["input_ids"]) + 1 for r in RECORDS)
    assert manifest["supervised_tokens"] == 10 * response_tokens

    log = [json.loads(line) for line in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 20
    assert log[-1]["loss"] < log[0]["loss"]

    saved = json.loads((tmp_path / "adapter" / "adapter_config.json").read_text())
    assert saved["r"] == 8
    assert saved["use_dora"] == (method == "dora")
    assert json.loads((tmp_path / "manifest.json").read_text())["method"] == method


@pytest.mark.slow
def test_runs_with_one_seed_share_the_data_order_across_methods_and_formats(cfg, tmp_path):
    def order_hash(method, fmt, seed, name):
        return run_training(
            cfg, RECORDS, method=method, fmt=fmt, seed=seed, out_dir=tmp_path / name,
            learning_rate=1e-3, device="cpu", max_steps=1,
        )["data_order_sha256"]

    reference = order_hash("lora", "chatml", 0, "a")
    assert order_hash("dora", "plain", 0, "b") == reference
    assert order_hash("lora", "chatml", 1, "c") != reference


@pytest.mark.slow
def test_max_steps_stops_the_run_early(cfg, tmp_path):
    manifest = run_training(
        cfg, RECORDS, method="lora", fmt="alpaca", seed=0, out_dir=tmp_path,
        learning_rate=1e-3, device="cpu", max_steps=3,
    )
    assert manifest["optimizer_steps"] == 3
    assert manifest["examples_seen"] == 12


@pytest.mark.slow
def test_generation_returns_one_response_per_prompt_in_the_given_order(tok, cfg):
    model = load_base(cfg, quantized=False, device="cpu")
    prompts = ["Hi", "Tell me a much longer story about a fox and a lazy dog.", "Why?"]

    responses = generate_responses(model, tok, prompts, max_new_tokens=5, batch_size=2, device="cpu")

    assert len(responses) == 3
    assert all(isinstance(r["text"], str) for r in responses)
    assert all(1 <= r["new_tokens"] <= 5 for r in responses)


@pytest.mark.slow
def test_batched_generation_matches_one_at_a_time_generation(tok, cfg):
    # Catches wrong padding side or a missing attention mask: both change the
    # output of the short prompts in a mixed batch.
    model = load_base(cfg, quantized=False, device="cpu")
    prompts = ["Hi", "Tell me a much longer story about a fox and a lazy dog.", "Why?"]

    one_by_one = generate_responses(model, tok, prompts, max_new_tokens=5, batch_size=1, device="cpu")
    batched = generate_responses(model, tok, prompts, max_new_tokens=5, batch_size=3, device="cpu")

    assert [r["text"] for r in batched] == [r["text"] for r in one_by_one]


@pytest.mark.slow
def test_a_saved_adapter_changes_generation_when_loaded_for_evaluation(tok, cfg, tmp_path):
    from fme.modeling import load_for_eval

    run_training(
        cfg, RECORDS, method="lora", fmt="chatml", seed=0, out_dir=tmp_path, learning_rate=5e-2, device="cpu"
    )
    prompts = ["Say the number 3."]
    base = generate_responses(
        load_for_eval(cfg, quantized=False, adapter_dir=None, device="cpu"),
        tok, prompts, max_new_tokens=6, batch_size=1, device="cpu",
    )
    tuned = generate_responses(
        load_for_eval(cfg, quantized=False, adapter_dir=tmp_path / "adapter", device="cpu"),
        tok, prompts, max_new_tokens=6, batch_size=1, device="cpu",
    )
    assert tuned[0]["text"] != base[0]["text"]


# --- speed changes that must not change any number ---------------------------


@pytest.mark.slow
def test_training_loss_equals_the_plain_full_logits_cross_entropy(tok, cfg):
    # The training loss runs the output layer on the response positions only, to
    # save memory. It must equal the textbook loss computed from all logits.
    import torch.nn.functional as F

    from fme.train import _loss_sum

    examples = [
        encode_example(tok, "chatml", f"Count to {n}.", "", " ".join(str(k) for k in range(n + 1)))
        for n in (2, 7)
    ]
    torch.manual_seed(0)
    model = add_adapter(load_base(cfg, quantized=False, device="cpu"), "dora", cfg)
    model.eval()

    batch = collate(examples, tok.pad_token_id)
    with torch.no_grad():
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        expected = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            batch["labels"][:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        actual = _loss_sum(model, examples, tok.pad_token_id, "cpu")

    assert actual.item() == pytest.approx(expected.item(), rel=1e-5)


def test_micro_batches_keep_each_pass_inside_the_padded_token_budget():
    from fme.train import micro_batches

    # Padded size of a pass = examples x longest example. Budget 10:
    #   [1, 2] -> 2 x 2 = 4 fits; adding 5 would be 3 x 5 = 15, so 5 starts a new pass.
    examples = [{"input_ids": [0] * n, "labels": [0] * n} for n in (9, 1, 8, 2, 5)]
    lengths = [[len(e["input_ids"]) for e in batch] for batch in micro_batches(examples, 10)]
    assert lengths == [[1, 2], [5], [8], [9]]


def test_an_example_longer_than_the_budget_still_runs_alone():
    from fme.train import micro_batches

    examples = [{"input_ids": [0] * n, "labels": [0] * n} for n in (3, 50)]
    lengths = [[len(e["input_ids"]) for e in batch] for batch in micro_batches(examples, 10)]
    assert lengths == [[3], [50]]


def _dora_adapter(cfg, tmp_path):
    run_training(
        cfg, RECORDS, method="dora", fmt="chatml", seed=0, out_dir=tmp_path, learning_rate=5e-2, device="cpu"
    )
    return tmp_path / "adapter"


@pytest.mark.slow
def test_fast_dora_evaluation_gives_the_same_logits_as_the_stock_library(tok, cfg, tmp_path):
    # The stock library redoes two pieces of work for every DoRA layer on every
    # forward pass: it rebuilds a full-size update matrix, and it copies the base
    # weight to the adapter precision. At evaluation the weights never change, so
    # the fast path computes each weight norm once. The output must not move.
    from fme.modeling import fast_dora_eval, load_for_eval

    model = load_for_eval(cfg, quantized=False, adapter_dir=_dora_adapter(cfg, tmp_path), device="cpu")
    batch = collate([encode_example(tok, "chatml", "Say the number 3.", "", "The number is 3.")], tok.pad_token_id)

    with torch.no_grad():
        stock = model(input_ids=batch["input_ids"]).logits
        with fast_dora_eval(model, device="cpu") as primed_layers:
            fast = model(input_ids=batch["input_ids"]).logits
            cached_matrices = [
                value.numel()
                for module in model.modules()
                for key, value in getattr(module, "_dora_cache", {}).items()
                if key.startswith("lora-weight")
            ]

    assert primed_layers == 2 * 7  # two layers, seven adapted matrices each
    assert torch.equal(fast, stock)
    # No full-size matrix may stay in the cache: that is what would not fit on the GPU.
    assert cached_matrices == [1] * primed_layers


@pytest.mark.slow
def test_fast_dora_evaluation_is_exact_on_a_16_bit_base_with_32_bit_adapters(tok, cfg, tmp_path):
    # The real setup: bf16 base weights, fp32 adapter weights, mixed-precision
    # autocast. The weight norm must be computed in the adapter precision, as the
    # stock forward pass does, or the cached norm differs from the trained one.
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from fme.modeling import fast_dora_eval

    adapter = _dora_adapter(cfg, tmp_path)
    base = AutoModelForCausalLM.from_pretrained(cfg["model"]["id"], dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, str(adapter)).eval()
    assert next(p for n, p in model.named_parameters() if "lora_A" in n).dtype == torch.float32
    batch = collate([encode_example(tok, "chatml", "Say the number 3.", "", "The number is 3.")], tok.pad_token_id)

    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        stock = model(input_ids=batch["input_ids"]).logits
        with fast_dora_eval(model, device="cpu", autocast=True):
            fast = model(input_ids=batch["input_ids"]).logits

    assert torch.equal(fast, stock)


@pytest.mark.slow
def test_fast_dora_evaluation_restores_the_library_when_the_block_ends(cfg, tmp_path):
    import peft.tuners.lora.dora as dora_library

    from fme.modeling import fast_dora_eval, load_for_eval

    original = dora_library.dequantize_module_weight
    model = load_for_eval(cfg, quantized=False, adapter_dir=_dora_adapter(cfg, tmp_path), device="cpu")
    with pytest.raises(RuntimeError, match="boom"):
        with fast_dora_eval(model, device="cpu"):
            assert dora_library.dequantize_module_weight is not original
            raise RuntimeError("boom")
    assert dora_library.dequantize_module_weight is original
    assert dora_library.ENABLE_DORA_CACHING is False


@pytest.mark.slow
def test_fast_dora_evaluation_leaves_a_model_without_dora_layers_alone(cfg):
    import peft.tuners.lora.dora as dora_library

    from fme.modeling import fast_dora_eval

    original = dora_library.dequantize_module_weight
    model = add_adapter(load_base(cfg, quantized=False, device="cpu"), "lora", cfg).eval()
    with fast_dora_eval(model, device="cpu") as primed_layers:
        assert primed_layers == 0
        assert dora_library.dequantize_module_weight is original
