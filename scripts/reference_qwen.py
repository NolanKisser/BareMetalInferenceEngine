"""NumPy reference for Qwen2 exports written by export_gguf.py.

Usage:
    python reference_qwen.py <export_dir> [--prompt TEXT] [--chat] [--tokens N]
                             [--compare-ollama MODEL] [--write-logits FILE]

Reads model_index.txt and model.bin, the same files the engine reads, so it checks
the export as well as giving the engine something to match. Tokenizes with the
byte-level BPE in vocab.txt and merges.txt, generates greedily in 32-bit floats,
and prints the token IDs to pass to `inference_engine <export_dir> N --ids ...`.

--compare-ollama  also generates with Ollama at temperature 0 and compares the text.
--write-logits    writes the reference file tests/logits_test.cu reads, in the same
                  format as reference_logits.py: int32 vocab_size, int32 token_count,
                  int32 tokens[token_count], float32 logits[token_count][vocab_size].
                  The logits come from one pass over the whole sequence without a KV
                  cache, so they do not depend on any caching.

Needs numpy and regex (pip install numpy regex).
"""
import argparse
import json
import pathlib
import struct
import sys
import urllib.request

import numpy as np

try:
    import regex
except ImportError:
    sys.exit("Please install regex: pip install regex")


# --------------------------------------------------------------------------- weights
class Export:
    def __init__(self, directory):
        self.directory = pathlib.Path(directory)
        lines = (self.directory / "model_index.txt").read_text(encoding="utf-8").split("\n")
        header = lines[0].split()
        if header[0] != "baremetal-llama" or header[1] not in ("1", "2"):
            sys.exit(f"{directory} is not a version 1 or 2 export")
        version = int(header[1])
        self.settings, self.index = {}, {}
        remaining = None
        for line in lines[1:]:
            parts = line.split()
            if not parts:
                continue
            if remaining is None:
                if parts[0] == "tensors":
                    remaining = int(parts[1])
                else:
                    self.settings[parts[0]] = float(parts[1]) if "." in parts[1] or "e" in parts[1] else int(parts[1])
            else:
                if version == 1:
                    parts.insert(1, "f32")
                name, kind, offset, size, rows, cols = parts
                self.index[name] = (kind, int(offset), int(size), int(rows), int(cols))
        self.settings.setdefault("num_kv_heads", self.settings["num_heads"])
        self.binary = np.memmap(self.directory / "model.bin", dtype=np.uint8, mode="r")

    def __contains__(self, name):
        return name in self.index

    def __getitem__(self, name):
        kind, offset, size, rows, cols = self.index[name]
        raw = self.binary[offset:offset + size]
        return np.frombuffer(raw, dtype="<f2" if kind == "f16" else "<f4").astype(np.float32).reshape(rows, cols)


# --------------------------------------------------------------------------- tokenizer
# Qwen2's pre-tokenizer pattern, as in llama.cpp and Hugging Face tokenizer.json
PRE_TOKENIZER = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
CONTROL, USER_DEFINED = 3, 4
ESCAPES = {"\\": "\\", "n": "\n", "r": "\r", "t": "\t", "v": "\v", "f": "\f"}


def unescape(text):
    out, i = [], 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            following = text[i + 1]
            if following in ESCAPES:
                out.append(ESCAPES[following]); i += 2; continue
            if following == "x":
                out.append(chr(int(text[i + 2:i + 4], 16))); i += 4; continue
            if following == "u":
                out.append(chr(int(text[i + 2:i + 6], 16))); i += 6; continue
        out.append(text[i]); i += 1
    return "".join(out)


def byte_to_unicode():
    """GPT-2's mapping from each byte to a printable character."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    chars, extra = printable[:], 0
    for b in range(256):
        if b not in printable:
            printable.append(b); chars.append(256 + extra); extra += 1
    return {b: chr(c) for b, c in zip(printable, chars)}


class ByteLevelBPE:
    def __init__(self, directory):
        directory = pathlib.Path(directory)
        self.pieces, self.types = [], []
        for line in (directory / "vocab.txt").read_text(encoding="utf-8").split("\n")[:-1]:
            kind, piece = line.split(" ", 1)
            self.types.append(int(kind))
            self.pieces.append(unescape(piece))
        self.ids = {piece: i for i, piece in enumerate(self.pieces)}
        merges = (directory / "merges.txt").read_text(encoding="utf-8").split("\n")[:-1]
        self.ranks = {tuple(unescape(m).split(" ", 1)): rank for rank, m in enumerate(merges)}
        self.encoder = byte_to_unicode()
        self.decoder = {c: b for b, c in self.encoder.items()}
        self.pattern = regex.compile(PRE_TOKENIZER)
        specials = sorted((p for p, t in zip(self.pieces, self.types) if t in (CONTROL, USER_DEFINED)), key=len, reverse=True)
        self.specials = regex.compile("(" + "|".join(regex.escape(s) for s in specials) + ")")
        self.special_tokens = set(specials)

    def is_special(self, token_id):
        return self.types[token_id] in (CONTROL, USER_DEFINED)

    def merge(self, word):
        parts = list(word)
        while len(parts) > 1:
            ranked = [(self.ranks.get(pair, None), i) for i, pair in enumerate(zip(parts, parts[1:]))]
            ranked = [(rank, i) for rank, i in ranked if rank is not None]
            if not ranked:
                break
            pair = (parts[min(ranked)[1]], parts[min(ranked)[1] + 1])
            merged, i = [], 0
            while i < len(parts):
                if i + 1 < len(parts) and (parts[i], parts[i + 1]) == pair:
                    merged.append(parts[i] + parts[i + 1]); i += 2
                else:
                    merged.append(parts[i]); i += 1
            parts = merged
        return parts

    def encode(self, text):
        ids = []
        for chunk in self.specials.split(text):
            if chunk in self.special_tokens:
                ids.append(self.ids[chunk])
                continue
            for piece in self.pattern.findall(chunk):
                ids += [self.ids[p] for p in self.merge("".join(self.encoder[b] for b in piece.encode("utf-8")))]
        return ids

    def decode(self, ids):
        out = bytearray()
        for i in ids:
            out += self.pieces[i].encode("utf-8") if self.is_special(i) else bytes(self.decoder[c] for c in self.pieces[i])
        return out.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------- model
def rms_norm(x, weight, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def rope(x, positions, theta):
    """Rotates x [tokens, heads, head_dim], pairing element i with i + head_dim / 2."""
    head_dim = x.shape[-1]
    half = head_dim // 2
    angles = positions[:, None] / theta ** (np.arange(half) * 2.0 / head_dim)
    cos = np.cos(angles).astype(np.float32)[:, None, :]
    sin = np.sin(angles).astype(np.float32)[:, None, :]
    first, second = x[..., :half], x[..., half:]
    return np.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


class Qwen2:
    def __init__(self, export):
        self.w = export
        s = export.settings
        self.dim, self.layers, self.heads, self.kv_heads = s["dim"], s["num_layers"], s["num_heads"], s["num_kv_heads"]
        self.head_dim = self.dim // self.heads
        self.eps, self.theta = float(s["norm_eps"]), float(s["rope_theta"])
        self.reset()

    def reset(self):
        self.keys = [np.zeros((self.kv_heads, 0, self.head_dim), np.float32) for _ in range(self.layers)]
        self.values = [np.zeros((self.kv_heads, 0, self.head_dim), np.float32) for _ in range(self.layers)]
        self.position = 0

    def project(self, x, name):
        y = x @ self.w[name + ".weight"]  # stored as [in, out]
        if name + ".bias" in self.w:
            y = y + self.w[name + ".bias"][0]
        return y

    def forward(self, tokens):
        """Extends the cached sequence with tokens and returns logits for each of them."""
        count = len(tokens)
        positions = np.arange(self.position, self.position + count)
        total = self.position + count
        mask = np.where(np.arange(total)[None, :] > positions[:, None], -np.inf, 0.0).astype(np.float32)
        group = self.heads // self.kv_heads
        x = self.w["model.embed_tokens.weight"][np.asarray(tokens)]

        for layer in range(self.layers):
            p = f"model.layers.{layer}."
            h = rms_norm(x, self.w[p + "input_layernorm.weight"][0], self.eps)
            q = rope(self.project(h, p + "self_attn.q_proj").reshape(count, self.heads, self.head_dim), positions, self.theta)
            k = rope(self.project(h, p + "self_attn.k_proj").reshape(count, self.kv_heads, self.head_dim), positions, self.theta)
            v = self.project(h, p + "self_attn.v_proj").reshape(count, self.kv_heads, self.head_dim)
            self.keys[layer] = np.concatenate([self.keys[layer], k.transpose(1, 0, 2)], axis=1)
            self.values[layer] = np.concatenate([self.values[layer], v.transpose(1, 0, 2)], axis=1)
            keys = np.repeat(self.keys[layer], group, axis=0)
            values = np.repeat(self.values[layer], group, axis=0)

            scores = np.einsum("thd,hsd->hts", q, keys) / np.sqrt(self.head_dim) + mask[None]
            scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
            scores /= scores.sum(axis=-1, keepdims=True)
            attention = np.einsum("hts,hsd->thd", scores, values).reshape(count, self.dim)
            x = x + self.project(attention, p + "self_attn.o_proj")

            h = rms_norm(x, self.w[p + "post_attention_layernorm.weight"][0], self.eps)
            gate = self.project(h, p + "mlp.gate_proj")
            up = self.project(h, p + "mlp.up_proj")
            x = x + self.project(gate / (1.0 + np.exp(-gate)) * up, p + "mlp.down_proj")

        x = rms_norm(x, self.w["model.norm.weight"][0], self.eps)
        self.position = total
        return x @ self.w["lm_head.weight"]


# --------------------------------------------------------------------------- command line
CHAT_TEMPLATE = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
                 "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")


def ollama_generate(model, prompt, new_tokens):
    body = json.dumps({"model": model, "prompt": prompt, "raw": True, "stream": False,
                       "options": {"temperature": 0, "top_k": 1, "seed": 0, "num_predict": new_tokens}}).encode()
    request = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())["response"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export_dir")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--chat", action="store_true", help="wrap the prompt in Qwen's chat template")
    parser.add_argument("--tokens", type=int, default=20, help="tokens to generate greedily")
    parser.add_argument("--compare-ollama", metavar="MODEL", help="Ollama model to compare the generated text with")
    parser.add_argument("--write-logits", metavar="FILE", help="write a reference file for tests/logits_test.cu")
    args = parser.parse_args()

    export = Export(args.export_dir)
    tokenizer = ByteLevelBPE(args.export_dir)
    model = Qwen2(export)
    stop = {i for i in range(len(tokenizer.pieces)) if tokenizer.pieces[i] in ("<|im_end|>", "<|endoftext|>")}

    prompt = CHAT_TEMPLATE.format(prompt=args.prompt) if args.chat else args.prompt
    prompt_ids = tokenizer.encode(prompt)
    if tokenizer.decode(prompt_ids) != prompt:
        sys.exit("The tokenizer does not round-trip the prompt")
    print(f"Prompt token IDs: {' '.join(map(str, prompt_ids))}")

    generated = []
    logits = model.forward(prompt_ids)
    for _ in range(args.tokens):
        next_id = int(np.argmax(logits[-1]))
        if next_id in stop:
            break
        generated.append(next_id)
        logits = model.forward([next_id])
    text = tokenizer.decode(generated)
    print(f"Generated token IDs: {' '.join(map(str, generated))}")
    print(f"Reference: {text!r}")

    if args.compare_ollama:
        ollama_text = ollama_generate(args.compare_ollama, prompt, args.tokens)
        print(f"Ollama:    {ollama_text!r}")
        print("MATCH" if ollama_text == text else "DIFFERENT")

    if args.write_logits:
        ids = prompt_ids + generated
        model.reset()
        all_logits = model.forward(ids)
        with open(args.write_logits, "wb") as file:
            file.write(struct.pack("<ii", all_logits.shape[1], len(ids)))
            file.write(struct.pack(f"<{len(ids)}i", *ids))
            file.write(all_logits.astype("<f4").tobytes())
        print(f"Wrote {args.write_logits}")

    if args.compare_ollama and ollama_text != text:
        sys.exit(1)


if __name__ == "__main__":
    main()
