"""Converts a Qwen2 GGUF model, such as one pulled with Ollama, to the format ModelLoader reads.

Usage:
    python export_gguf.py <ollama_model_or_gguf_path> <output_dir>

Example:
    ollama pull qwen2.5:0.5b-instruct-fp16
    python scripts/export_gguf.py qwen2.5:0.5b-instruct-fp16 models/qwen2.5-0.5b/export

The first argument is either a path to a .gguf file or an Ollama model name, whose
GGUF blob is found with `ollama show --modelfile`.

Writes the same model_index.txt and model.bin as export_llama.py: every tensor as
32-bit float, under its Hugging Face name, with linear projections transposed to
[in, out]. Qwen2 adds num_kv_heads to the settings and q/k/v_proj.bias tensors.
Weights may be F32, F16, BF16, Q8_0 or Q4_0; any other type is an error.

The C++ tokenizer handles SentencePiece-style BPE only, and Qwen uses byte-level BPE,
so no tokenizer.txt is written: give the engine token IDs with --ids. The byte-level
vocabulary and merges are written to vocab.txt and merges.txt for
scripts/reference_qwen.py, which can print the IDs for a prompt.
"""
import pathlib
import re
import subprocess
import sys

import numpy as np

try:
    from gguf import GGUFReader
except ImportError:
    sys.exit("Please install gguf: pip install gguf")

# GGUF suffix -> (Hugging Face suffix, transpose to [in, out])
LAYER_TENSORS = {
    "attn_norm.weight": ("input_layernorm.weight", False),
    "attn_q.weight": ("self_attn.q_proj.weight", True),
    "attn_k.weight": ("self_attn.k_proj.weight", True),
    "attn_v.weight": ("self_attn.v_proj.weight", True),
    "attn_q.bias": ("self_attn.q_proj.bias", False),
    "attn_k.bias": ("self_attn.k_proj.bias", False),
    "attn_v.bias": ("self_attn.v_proj.bias", False),
    "attn_output.weight": ("self_attn.o_proj.weight", True),
    "ffn_norm.weight": ("post_attention_layernorm.weight", False),
    "ffn_gate.weight": ("mlp.gate_proj.weight", True),
    "ffn_up.weight": ("mlp.up_proj.weight", True),
    "ffn_down.weight": ("mlp.down_proj.weight", True),
}
SUPPORTED_TYPES = ("F32", "F16", "BF16", "Q8_0", "Q4_0")


def resolve_gguf(model):
    """Returns the GGUF path for a file path or an Ollama model name."""
    if pathlib.Path(model).is_file():
        return model
    try:
        result = subprocess.run(["ollama", "show", model, "--modelfile"],
                                capture_output=True, text=True, encoding="utf-8", check=True)
    except FileNotFoundError:
        sys.exit(f"{model} is not a file, and ollama is not on PATH")
    except subprocess.CalledProcessError as error:
        sys.exit(f"ollama show {model} failed. Run `ollama pull {model}` first.\n{error.stderr}")
    for line in result.stdout.splitlines():
        match = re.match(r"^FROM\s+(.+)$", line.strip())
        if match and pathlib.Path(match.group(1).strip()).is_file():
            return match.group(1).strip()
    sys.exit(f"Could not find the GGUF file in the modelfile of {model}")


def field(reader, name, default=None):
    found = reader.fields.get(name)
    return default if found is None else found.contents()


def dequantize_q8_0(raw):
    # Each block: a float16 scale, then 32 int8 values.
    blocks = raw.reshape(-1, 34)
    scale = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    values = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
    return (values * scale).reshape(-1)


def dequantize_q4_0(raw):
    # Each block: a float16 scale, then 16 bytes. Low nibbles are elements 0-15, high are 16-31.
    blocks = raw.reshape(-1, 18)
    scale = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    nibbles = blocks[:, 2:]
    low = (nibbles & 0x0F).astype(np.int8) - 8
    high = (nibbles >> 4).astype(np.int8) - 8
    return (np.concatenate([low, high], axis=1).astype(np.float32) * scale).reshape(-1)


def to_float32(tensor):
    """Returns the tensor as float32, row-major, with the outermost dimension first."""
    kind = tensor.tensor_type.name
    shape = [int(n) for n in reversed(list(tensor.shape))]  # GGUF lists the innermost dimension first
    raw = np.ascontiguousarray(tensor.data)
    if kind == "F32":
        flat = raw.astype(np.float32).reshape(-1)
    elif kind == "F16":
        flat = raw.view(np.float16).astype(np.float32).reshape(-1)
    elif kind == "BF16":
        flat = (raw.view(np.uint16).astype(np.uint32).reshape(-1) << 16).view(np.float32)
    elif kind == "Q8_0":
        flat = dequantize_q8_0(raw.view(np.uint8).reshape(-1))
    elif kind == "Q4_0":
        flat = dequantize_q4_0(raw.view(np.uint8).reshape(-1))
    else:
        raise ValueError(f"{tensor.name} has unsupported type {kind}")
    return flat[:int(np.prod(shape))].reshape(shape)


def escape(text):
    """Escapes characters that would break a one-token-per-line file."""
    return (text.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
            .replace("\v", "\\v").replace("\f", "\\f").replace("\x85", "\\x85")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    gguf_path = resolve_gguf(sys.argv[1])
    output_dir = pathlib.Path(sys.argv[2])
    print(f"Reading {gguf_path}")
    reader = GGUFReader(gguf_path)

    arch = field(reader, "general.architecture")
    if arch != "qwen2":
        # Llama GGUFs store q/k rows permuted for interleaved RoPE, which would need undoing.
        sys.exit(f"Unsupported architecture {arch}: only qwen2 is supported. Use export_llama.py for Llama models.")
    gguf_tensors = {t.name: t for t in reader.tensors}
    bad_types = sorted({t.tensor_type.name for t in reader.tensors} - set(SUPPORTED_TYPES))
    if bad_types:
        sys.exit(f"Unsupported tensor types {bad_types}. Use an F16, Q8_0 or Q4_0 model, "
                 "such as an Ollama tag ending in -fp16 or -q8_0.")

    num_heads = int(field(reader, "qwen2.attention.head_count"))
    num_layers = int(field(reader, "qwen2.block_count"))
    tokens = field(reader, "tokenizer.ggml.tokens")
    settings = {
        "dim": int(field(reader, "qwen2.embedding_length")),
        "hidden_dim": int(field(reader, "qwen2.feed_forward_length")),
        "vocab_size": len(tokens),
        "num_layers": num_layers,
        "num_heads": num_heads,
        "num_kv_heads": int(field(reader, "qwen2.attention.head_count_kv", num_heads)),
        "max_seq_len": int(field(reader, "qwen2.context_length")),
        "norm_eps": float(field(reader, "qwen2.attention.layer_norm_rms_epsilon")),
        "rope_theta": float(field(reader, "qwen2.rope.freq_base", 10000.0)),
    }

    # (output name, GGUF name, transpose), in the order export_llama.py writes them
    plan = [("model.embed_tokens.weight", "token_embd.weight", False)]
    for layer in range(num_layers):
        for suffix, (hf_suffix, transpose) in LAYER_TENSORS.items():
            plan.append((f"model.layers.{layer}.{hf_suffix}", f"blk.{layer}.{suffix}", transpose))
    plan.append(("model.norm.weight", "output_norm.weight", False))
    lm_head_source = "output.weight" if "output.weight" in gguf_tensors else "token_embd.weight"
    plan.append(("lm_head.weight", lm_head_source, True))

    missing = sorted({source for _, source, _ in plan} - set(gguf_tensors))
    if missing:
        sys.exit("Missing tensors: " + ", ".join(missing))
    unknown = sorted(set(gguf_tensors) - {source for _, source, _ in plan})
    if unknown:
        sys.exit("Unsupported tensors: " + ", ".join(unknown))

    output_dir.mkdir(parents=True, exist_ok=True)
    lines = ["baremetal-llama 1"] + [f"{key} {value}" for key, value in settings.items()]
    lines.append(f"tensors {len(plan)}")
    offset = 0
    with open(output_dir / "model.bin", "wb") as binary:
        for name, source, transpose in plan:
            data = to_float32(gguf_tensors[source])
            if data.ndim == 1:
                data = data.reshape(1, -1)
            elif data.ndim != 2:
                sys.exit(f"{source} has {data.ndim} dimensions")
            if transpose:
                data = data.T
            data = np.ascontiguousarray(data, dtype="<f4")
            binary.write(data.tobytes())
            lines.append(f"{name} {offset} {data.size * 4} {data.shape[0]} {data.shape[1]}")
            offset += data.size * 4
    (output_dir / "model_index.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(plan)} tensors, {offset / 1e6:.1f} MB, to {output_dir}")
    for key, value in settings.items():
        print(f"  {key} {value}")

    # Byte-level BPE tokenizer data, for scripts/reference_qwen.py
    types = field(reader, "tokenizer.ggml.token_type", [1] * len(tokens))
    merges = field(reader, "tokenizer.ggml.merges", [])
    with open(output_dir / "vocab.txt", "w", encoding="utf-8", newline="\n") as file:
        for token, kind in zip(tokens, types):
            file.write(f"{int(kind)} {escape(token)}\n")
    with open(output_dir / "merges.txt", "w", encoding="utf-8", newline="\n") as file:
        for merge in merges:
            file.write(escape(merge) + "\n")
    with open(output_dir / "vocab.txt", "rb") as file:
        if sum(1 for _ in file) != len(tokens):
            sys.exit("vocab.txt does not have one line per token")
    with open(output_dir / "special_tokens.txt", "w", encoding="utf-8", newline="\n") as file:
        file.write(f"bos {field(reader, 'tokenizer.ggml.bos_token_id', -1)}\n")
        file.write(f"eos {field(reader, 'tokenizer.ggml.eos_token_id', -1)}\n")
    print(f"Wrote {len(tokens)} tokens and {len(merges)} merges to vocab.txt and merges.txt")
    print("No tokenizer.txt: the C++ tokenizer does not handle byte-level BPE yet, so pass token IDs with --ids.")


if __name__ == "__main__":
    main()
