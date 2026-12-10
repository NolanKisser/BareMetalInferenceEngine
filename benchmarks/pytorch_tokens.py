"""Runs the src/benchmark.cpp workload with Hugging Face transformers on the GPU.

Generates greedily from the same prompt, one token at a time with a KV cache,
copies the logits to the host and picks the next token there, as the engine does.
Both programs write the same JSON layout, including the tokens they generated, so
plot_benchmarks.py can confirm that they did the same work.

Usage: python pytorch_tokens.py <model_dir> [output.json] [--tokens N] [--repetitions N] [--dtype f32|f16] [--prompt-ids <id> ...]

<model_dir> is either a Hugging Face model directory, with config.json, or an export
directory, with model_index.txt, as written by export_llama.py or export_gguf.py.
An export is loaded into a Llama or Qwen2 model with exactly the weights the engine
reads, so a model pulled with Ollama needs no Hugging Face download, and both
engines compute with the same numbers.

Generation starts from the prompt, which defaults to the start token 1. All but the
prompt's last token are fed in before the clock starts, so only the generated
tokens are timed. --tokens defaults to 100 and --repetitions to 20, as in
src/benchmark.cpp. --dtype f16 runs the model in 16-bit floats, weights and
arithmetic both; the default, f32, computes in 32-bit as the engine does.
"""
import json
import pathlib
import statistics
import sys
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, DynamicCache, LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

BOS_TOKEN = 1
GENERATED_TOKENS = 100
REPETITIONS = 20


def load_export(export_dir):
    """Builds a Llama or Qwen2 model from an export's model_index.txt and model.bin."""
    lines = (export_dir / "model_index.txt").read_text(encoding="utf-8").splitlines()
    version = lines[0].split()
    if version[0] != "baremetal-llama" or version[1] not in ("1", "2"):
        sys.exit(f"{export_dir / 'model_index.txt'} is not a version 1 or 2 index")
    settings = {}
    at = 1
    while not lines[at].startswith("tensors "):
        key, value = lines[at].split()
        settings[key] = float(value) if "." in value or "e" in value else int(value)
        at += 1
    entries = [line.split() for line in lines[at + 1:at + 1 + int(lines[at].split()[1])]]
    if version[1] == "1":
        entries = [[entry[0], "f32", *entry[1:]] for entry in entries]

    # 16-bit tensors are widened to 32-bit floats: PyTorch computes in 32-bit.
    blob = np.memmap(export_dir / "model.bin", dtype=np.uint8, mode="r")
    state = {}
    for name, kind, offset, size, rows, cols in entries:
        offset, size, rows, cols = int(offset), int(size), int(rows), int(cols)
        data = np.frombuffer(blob[offset:offset + size], dtype="<f2" if kind == "f16" else "<f4").astype(np.float32).reshape(rows, cols)
        # The export stores linear projections as [in, out]; PyTorch wants [out, in].
        if name.endswith("_proj.weight") or name == "lm_head.weight":
            data = data.T
        elif rows == 1:
            data = data.reshape(cols)
        state[name] = torch.from_numpy(np.ascontiguousarray(data))

    qwen = "model.layers.0.self_attn.q_proj.bias" in state
    config = (Qwen2Config if qwen else LlamaConfig)(
        hidden_size=settings["dim"],
        intermediate_size=settings["hidden_dim"],
        vocab_size=settings["vocab_size"],
        num_hidden_layers=settings["num_layers"],
        num_attention_heads=settings["num_heads"],
        num_key_value_heads=settings.get("num_kv_heads", settings["num_heads"]),
        max_position_embeddings=settings["max_seq_len"],
        rms_norm_eps=settings["norm_eps"],
        rope_theta=settings["rope_theta"],
        tie_word_embeddings=False,  # the export stores lm_head separately
        torch_dtype=torch.float32,
    )
    model = (Qwen2ForCausalLM if qwen else LlamaForCausalLM)(config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [name for name in missing if not name.endswith("rotary_emb.inv_freq")]
    if missing or unexpected:
        sys.exit(f"Export does not match the model. Missing: {missing}  Unexpected: {unexpected}")
    return model


def prefill(model, prompt):
    """Feeds in all but the prompt's last token, returning the cache."""
    cache = DynamicCache()
    if len(prompt) > 1:
        model(input_ids=torch.tensor([prompt[:-1]], device="cuda"), past_key_values=cache, use_cache=True)
        torch.cuda.synchronize()
    return cache


def generate(model, count, prompt, cache):
    token = prompt[-1]
    tokens = []
    for _ in range(count):
        input_ids = torch.tensor([[token]], device="cuda")
        logits = model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits
        token = logits[0, -1].cpu().argmax().item()
        tokens.append(token)
    return tokens


@torch.inference_mode()
def main():
    args = sys.argv[1:]
    prompt = [BOS_TOKEN]
    if "--prompt-ids" in args:
        at = args.index("--prompt-ids")
        prompt = [int(token) for token in args[at + 1:]]
        args = args[:at]
    options = {"--tokens": GENERATED_TOKENS, "--repetitions": REPETITIONS}
    for flag in options:
        if flag in args:
            at = args.index(flag)
            if at + 1 >= len(args) or int(args[at + 1]) < 1:
                sys.exit(f"{flag} needs a number of at least 1")
            options[flag] = int(args[at + 1])
            del args[at:at + 2]
    generated_tokens, repetitions = options["--tokens"], options["--repetitions"]
    dtype = "f32"
    if "--dtype" in args:
        at = args.index("--dtype")
        if at + 1 >= len(args) or args[at + 1] not in ("f32", "f16"):
            sys.exit("--dtype must be f32 or f16")
        dtype = args[at + 1]
        del args[at:at + 2]
    if not 1 <= len(args) <= 2 or not prompt:
        sys.exit(__doc__)
    if not torch.cuda.is_available():
        sys.exit("A CUDA device is required: a CPU result would not be comparable.")
    model_dir = args[0]
    output_path = args[1] if len(args) > 1 else "pytorch_tokens.json"

    if (pathlib.Path(model_dir) / "model_index.txt").exists():
        model = load_export(pathlib.Path(model_dir))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            use_safetensors=True,
        )
    model = (model.half() if dtype == "f16" else model.float()).to("cuda").eval()
    # Capped by the context length, as src/benchmark.cpp does
    generated_tokens = min(generated_tokens, model.config.max_position_embeddings - (len(prompt) - 1))

    generate(model, 10, [BOS_TOKEN], DynamicCache())  # warm-up, not timed

    samples = []
    tokens = []
    for _ in range(repetitions):
        cache = prefill(model, prompt)
        start = time.perf_counter()
        tokens = generate(model, generated_tokens, prompt, cache)
        samples.append(time.perf_counter() - start)

    seconds = statistics.median(samples)
    print(f"Device: {torch.cuda.get_device_name(0)}  torch {torch.__version__}  transformers {transformers.__version__}")
    print(f"Model: {model.config.model_type} in {dtype}  Attention: {model.config._attn_implementation}")
    print(f"Median of {repetitions} repetitions: {seconds * 1000 / generated_tokens:.3f} ms per token, {generated_tokens / seconds:.1f} tokens/s")

    with open(output_path, "w") as file:
        json.dump({
            "engine": "pytorch",
            "model_type": model.config.model_type,
            "dtype": dtype,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "attention": model.config._attn_implementation,
            "device": torch.cuda.get_device_name(0),
            "generated_tokens": generated_tokens,
            "median_s": seconds,
            "tokens_per_s": generated_tokens / seconds,
            "samples": samples,
            "prompt": prompt,
            "tokens": tokens,
        }, file, indent=2)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
