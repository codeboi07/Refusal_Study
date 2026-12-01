"""Model loading shared by training and evaluation."""

import contextlib

import torch

# The two contrasts of the study, both against LoRA:
#   dora  = lora + the magnitude and direction split
#   qlora = lora on a 4-bit base
METHODS = {
    "lora": {"quantized": False, "use_dora": False},
    "dora": {"quantized": False, "use_dora": True},
    "qlora": {"quantized": True, "use_dora": False},
}


def load_tokenizer(cfg):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg["model"]["id"], revision=cfg["model"]["revision"])


def load_base(cfg, quantized, device):
    """The frozen base model: bf16 on the GPU, or NF4 4-bit when `quantized`."""
    from transformers import AutoModelForCausalLM

    kwargs = {"revision": cfg["model"]["revision"]}
    if device == "cpu":
        kwargs["dtype"] = torch.float32  # only the tiny test model runs on CPU
    else:
        kwargs["dtype"] = torch.bfloat16
        kwargs["device_map"] = {"": device}
    if quantized:
        from transformers import BitsAndBytesConfig

        q = cfg["quantization"]
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q["quant_type"],
            bnb_4bit_use_double_quant=q["double_quant"],
            bnb_4bit_compute_dtype=getattr(torch, q["compute_dtype"]),
        )
    return AutoModelForCausalLM.from_pretrained(cfg["model"]["id"], **kwargs)


def add_adapter(model, method, cfg):
    """Attach a fresh adapter. Rank, alpha, dropout, and targets are equal for all methods."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    spec = METHODS[method]
    # Activation checkpointing is on for every method. It lowers memory and leaves
    # the gradient unchanged, so it is not a difference between methods.
    if spec["quantized"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.activation_checkpointing_enable()
    adapter = cfg["adapter"]
    lora_config = LoraConfig(
        r=adapter["rank"],
        lora_alpha=adapter["alpha"],
        lora_dropout=adapter["dropout"],
        target_modules=list(adapter["target_modules"]),
        use_dora=spec["use_dora"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)


def load_for_eval(cfg, quantized, adapter_dir, device):
    """Base model plus an optional adapter, not merged.

    Merging would add the small adapter update into bf16 weights and round part
    of it away. An unmerged adapter is evaluated exactly as it was trained.
    """
    model = load_base(cfg, quantized, device)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    return model.eval()


def prime_dora_cache(model):
    """Compute the weight norm of every DoRA layer once. Returns the number of layers.

    Runs inside `peft.helpers.DoraCaching`, with the model in eval mode. Use
    `fast_dora_eval`, which sets that up.

    The norm is computed by the library's own functions, in the adapter precision
    (fp32), exactly as the stock forward pass does it. The library would also keep
    the full-size update matrix of each layer in its cache; 196 of those do not
    fit next to the base model on a 24 GB card. So each stored matrix is swapped
    for a one-element stand-in. With the norm cached, nothing reads the matrix.
    """
    from peft.tuners.lora.layer import LoraLayer
    from peft.utils.integrations import dequantize_module_weight

    primed = 0
    for module in model.modules():
        if not isinstance(module, LoraLayer):
            continue
        for name, dora_layer in module.lora_magnitude_vector.items():
            lora_A, lora_B = module.lora_A[name], module.lora_B[name]
            dtype = lora_A.weight.dtype
            weight = dequantize_module_weight(module.get_base_layer()).to(dtype)
            lora_weight = dora_layer.get_lora_weight(lora_A=lora_A, lora_B=lora_B, adapter_name=name).to(dtype)
            dora_layer.get_weight_norm(
                weight=weight, lora_weight=lora_weight.detach(), scaling=module.scaling[name], adapter_name=name
            )
            dora_layer._cache_store(f"lora-weight-{name}", torch.zeros(1, device=weight.device, dtype=dtype))
            primed += 1
    return primed


def _no_weight(base_layer):
    """Stand-in for the base weight. One element, so any real use of it fails loudly."""
    weight = base_layer.weight
    return torch.zeros(1, device=weight.device, dtype=weight.dtype)


@contextlib.contextmanager
def fast_dora_eval(model, device, autocast=None):
    """Evaluate a DoRA adapter without the per-pass work that evaluation never uses.

    On every forward pass the stock library (a) rebuilds a full-size update matrix
    for each DoRA layer and (b) copies each base weight to the adapter precision,
    both only to get a weight norm. During generation that is once per new token.
    The weights are fixed at evaluation, so each norm is computed once here, and
    inside this block the library skips (a) and (b). The outputs are identical to
    the stock path; tests check that bit for bit.

    Yields the number of DoRA layers. It does nothing for a model without DoRA.
    `autocast` defaults to the generation setting: bf16 on the GPU, off on CPU.
    """
    import peft.tuners.lora.dora as dora_library
    from peft.helpers import DoraCaching

    on_gpu = str(device) != "cpu"
    use_autocast = on_gpu if autocast is None else autocast
    original = dora_library.dequantize_module_weight
    with DoraCaching():
        # Same mixed-precision setting as the forward passes that follow, so the
        # cached norm is the number the stock path would compute.
        with torch.no_grad(), torch.autocast(
            device_type="cuda" if on_gpu else "cpu", dtype=torch.bfloat16, enabled=use_autocast
        ):
            primed = prime_dora_cache(model)
        if primed:
            dora_library.dequantize_module_weight = _no_weight
        try:
            yield primed
        finally:
            dora_library.dequantize_module_weight = original
