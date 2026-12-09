# BareMetal Inference Engine

A dependency-free, high-throughput LLM inference pipeline built entirely from scratch in C++ and CUDA. 

This project was designed as an educational, bare-metal approach to serving Large Language Models (like Llama-3) on NVIDIA GPUs without relying on massive Python ecosystems or heavy third-party C++ libraries (no PyTorch, no cuBLAS, no libTorch, no gRPC).

## Features

- **Custom BPE Tokenizer**: Byte-pair encoding for SentencePiece-style Llama tokenizers, written in C++. Its token IDs and text match Hugging Face `tokenizers`.
- **Direct Weight Loading**: Maps raw binary tensor files straight into host memory.
- **VRAM Memory Management**: Custom RAII wrappers for `cudaMalloc` and device pointer lifecycle handling.
- **Static KV Caching**: Pre-allocates Keys and Values in VRAM based on the maximum sequence length to dramatically speed up token generation.
- **Custom CUDA Kernels**: Hand-written block-tiled `__global__` kernels for RMSNorm, RoPE, Matrix Multiplication (GEMM), and SwiGLU activations, plus a matrix-vector kernel for decoding one token at a time.
- **CUDA Graphs**: Each token's pass through the layers is captured once and replayed, so the CPU makes one launch per token instead of hundreds.
- **Dependency-Free API**: A bare-bones POSIX/Winsock server endpoint to accept inference requests.

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmarks-dark.svg">
  <img alt="On tinyllama-15M, BareMetal generates 3,677 tokens per second and PyTorch 310. On Qwen2.5 0.5B, BareMetal generates 296 tokens per second and PyTorch 69. Both engines generate identical tokens. On the matrix multiply kernel, PyTorch reaches 38,862 GFLOP/s and BareMetal 4,817 at size 4,096." src="docs/benchmarks-light.svg">
</picture>

On `tinyllama-15M`, BareMetal generates tokens 12 times as fast as PyTorch with Hugging Face `transformers`, and both continue "One day, a small dragon" with the same 100 tokens. On the 33 times larger Qwen2.5 0.5B the lead is 4.3 times: BareMetal generates 296 tokens per second and PyTorch 69, again with the same 100 tokens. The lead holds for long generations: at 8,000 tokens it is still 3.6 times (see [Longer Generations](#longer-generations)).

### How It Got Faster

Three changes, each found by profiling with Nsight Systems, account for most of this:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/progress-dark.svg">
  <img alt="Tokens per second after each change. tinyllama-15M: 899, 992, 3,117, 3,677; PyTorch 310. Qwen2.5 0.5B: 82, 173, 283, 296; PyTorch 69. The changes, in order: a matrix-vector kernel, CUDA graphs and split attention." src="docs/progress-light.svg">
</picture>

- **A matrix-vector kernel.** Generating one token multiplies a single vector by each weight matrix. The general tiled multiply left 15 of every 16 rows of threads idle, and took 95% of the GPU time on Qwen. A dedicated matrix-vector kernel reads the weights at close to the GPU's memory bandwidth.
- **CUDA graphs.** A token's pass through the layers is about 550 small kernels, and launching each one from the CPU took longer than running it. The engine now captures the pass once as a CUDA graph and replays it for every token. The token, its position and the attention length are read from GPU memory, so one capture serves every position.
- **Split attention.** Attention used one block per head, 14 blocks on an 84-processor GPU, and each thread looped over every cached position. It cost more with every token, until by 8,000 tokens BareMetal was no faster than PyTorch. Attention now splits each head's positions into 32 chunks, as in flash-decoding: each block makes one pass over its chunk with an online softmax, and a second kernel merges the chunks.

Profiling shows where each change took time out of a token. The matrix-vector kernel cut matrix multiplies from 10.0 to 2.6 ms, which left the CPU's launch overhead as the largest cost; CUDA graphs removed most of it. At 8,000 tokens, the old attention took 10.9 ms of each 14.1 ms token, and split attention brought it to 0.65 ms.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/time-per-token-dark.svg">
  <img alt="Time per Qwen2.5 0.5B token, by kind of work. Tiled matrix multiply, 100 tokens: 12.13 ms, of which matrix multiplies 10.01, attention 0.26, other kernels 0.25, and CPU, copies and gaps 1.61. + Matrix-vector kernel, 100 tokens: 5.80 ms, of which matrix multiplies 2.63, attention 0.26, other kernels 0.25, and CPU, copies and gaps 2.66. + CUDA graphs, 100 tokens: 3.54 ms, of which matrix multiplies 2.60, attention 0.26, other kernels 0.23, and CPU, copies and gaps 0.44. + Split attention, 100 tokens: 3.37 ms, of which matrix multiplies 2.66, attention 0.10, other kernels 0.23, and CPU, copies and gaps 0.38. + CUDA graphs, 8,000 tokens: 14.10 ms, of which matrix multiplies 2.71, attention 10.86, other kernels 0.24, and CPU, copies and gaps 0.29. + Split attention, 8,000 tokens: 3.95 ms, of which matrix multiplies 2.66, attention 0.65, other kernels 0.24, and CPU, copies and gaps 0.40." src="docs/time-per-token-light.svg">
</picture>

The same numbers as a table:

| Engine version | tinyllama-15M | Qwen2.5 0.5B |
| --- | --- | --- |
| Tiled multiply, separate launches | 899 tokens/s | 82 tokens/s |
| Matrix-vector kernel | 992 tokens/s | 173 tokens/s |
| Matrix-vector kernel and CUDA graphs | 3,117 tokens/s | 283 tokens/s |
| All three, with split attention | 3,677 tokens/s | 296 tokens/s |

PyTorch's general matrix multiply is still 8 times as fast at size 4096, but that size matters only for many tokens at once, which the engine does not batch yet.

### Longer Generations

Each new token attends to every earlier one, so attention costs more as a generation grows. Before split attention, BareMetal's lead over PyTorch shrank from 4.2 times at 100 tokens to nothing at 8,000. It now holds at 3.6 times. PyTorch's rate barely changes with length, because its time goes to overhead per token rather than to attention.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/long-generation-dark.svg">
  <img alt="Qwen2.5 0.5B tokens per second by number of tokens generated. BareMetal: 296 at 100, 293 at 500, 289 at 1,000, 284 at 2,000, 273 at 4,000, 253 at 8,000. BareMetal before split attention: 284 at 100, 244 at 500, 211 at 1,000, 172 at 2,000, 114 at 4,000, 71 at 8,000. PyTorch: 67 at 100, 67 at 500, 69 at 1,000, 69 at 2,000, 71 at 4,000, 70 at 8,000." src="docs/long-generation-light.svg">
</picture>

[Benchmark Longer Generations](#benchmark-longer-generations) has the commands and every measurement.

See [Testing and Benchmarking](#testing-and-benchmarking) to reproduce these numbers.

### How It Started Working

The engine used to return all zeros, because only one stage did real work. It now runs a real forward pass.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/anim-trace-dark.svg">
  <img alt="Animation of one token passing through 12 engine stages. Before, 1 stage did real work and logits were all zeros. After, 11 do, logits match Hugging Face, and 43 of 43 kernel checks pass. The tokenizer is still a placeholder." src="docs/anim-trace-light.svg">
</picture>

Those zeros meant that every word tied, so the old engine had no prediction to make. It now gives the same probabilities as Hugging Face.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/anim-predict-dark.svg">
  <img alt="Animation of next-word predictions. Before, all logits were zero, so every word tied. After, the model continues One day, a small dragon with named at 48.2 percent." src="docs/anim-predict-light.svg">
</picture>

Here is the output of both engines, slowed 40 times so you can follow it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/anim-race-dark.svg">
  <img alt="Animation of both engines generating the same story, slowed 40 times. BareMetal finishes 100 tokens in 27 milliseconds and PyTorch in 323." src="docs/anim-race-light.svg">
</picture>

## Project Structure

The project builds 3 distinct executable targets:

1. `inference_engine`: Generates text greedily from a text prompt, printing it as it goes.
2. `benchmark`: A standalone tool that generates 100 tokens with a loaded model, reporting raw `Tokens/Sec`.
3. `server`: A placeholder for the API endpoint. It runs one simulated request through the engine and exits.

## Prerequisites

To compile and run this project, you must have the following installed and available in your system's `PATH`:

1.  **CMake** (version 3.24 or higher)
2.  **C++17 Compiler** (e.g., MSVC `cl.exe` for Windows, or `g++` for Linux)
3.  **NVIDIA CUDA Toolkit** (`nvcc` compiler). RTX 50-series (Blackwell, sm_120) GPUs need CUDA 12.8 or newer.

> **Windows Users**: It is highly recommended to run the build commands from inside the **Developer Command Prompt for Visual Studio**, as this automatically configures the environment variables for `cl` and `cmake`.

### Common Visual Studio Troubleshooting
If CMake throws an error inside Visual Studio (`CMake Error at ... CMakeDetermineCompilerId.cmake` or failing to find `cuda_runtime.h`):
- **Missing C++ Workload**: Ensure you checked **"Desktop development with C++"** in the Visual Studio Installer.
- **Missing CUDA Toolkit**: Ensure you downloaded the **NVIDIA CUDA Toolkit**. Visual Studio does *not* come with it.
- **Stale CMake Cache**: If you installed CUDA *after* opening Visual Studio, CMake will remember its previous failure. Go to **Project > CMake Cache > Delete Cache** and regenerate the project.
- **Blocked Programs**: If a built program fails with `An Application Control policy has blocked this file`, or `Permission denied` in Git Bash, Windows Smart App Control rejected that unsigned file. You can check this setting under **Windows Security > App & browser control**.

## Building the Engine

Clone the repository and build using standard CMake commands:

```bash
mkdir build
cd build
cmake ..
cmake --build . --config Release
```

*(Note: If building via Visual Studio's CMake integration, simply open the folder and use the "Build All" or "F5" functionality).*

## Running a Model

The engine runs Llama-architecture models whose weights are in `model.safetensors`. These steps use `nickypro/tinyllama-15M`, an MIT-licensed model with 6 layers, 288 dimensions and a 32,000-token vocabulary. It is trained on children's stories.

```bash
pip install torch transformers safetensors numpy huggingface_hub

# Download the weights, pinned to one revision. Avoid the repository's pickle file.
hf download nickypro/tinyllama-15M model.safetensors config.json tokenizer.json tokenizer_config.json --revision a97e01fa7d54c088df9dc1b53d581a863ce08cd6 --local-dir models/tinyllama-15M

# Convert the weights and tokenizer to the engine's format
python scripts/export_llama.py models/tinyllama-15M models/tinyllama-15M/export

# Generate 40 tokens from "One day, a small dragon"
./build/Release/inference_engine.exe models/tinyllama-15M/export 40 "One day, a small dragon"
# One day, a small dragon named Dara was walking in the forest. She saw a big tree with a hole in it. Dara was curious and wanted to see what was inside the hole. She went closer and saw a
```

Generation stops early at the end-of-sequence token. To pass token IDs and print token IDs instead, use `--ids`:

```bash
./build/Release/inference_engine.exe models/tinyllama-15M/export 40 --ids 1 3118 2462 29892 263 2319 8338 265
```

The export writes `tokenizer.txt` only for SentencePiece-style tokenizers, like those of Llama 2 and TinyLlama. Llama 3's byte-level tokenizer is not supported yet, so the export skips it with a message and `--ids` still works.

### Qwen2 Models from Ollama

The engine also runs Qwen2 models, which add grouped-query attention and biases on the query, key and value projections. `scripts/export_gguf.py` converts a Qwen2 GGUF file, or a model pulled with [Ollama](https://ollama.com), to the same format. These steps use Qwen2.5 0.5B Instruct (Apache 2.0, 24 layers, 896 dimensions, 14 query heads sharing 2 key/value heads):

```bash
pip install gguf numpy regex

# Download the unquantized model. The default tag is Q4_K_M, which the export does not support.
ollama pull qwen2.5:0.5b-instruct-fp16

# Convert it. The weights may be F16, F32, BF16, Q8_0 or Q4_0.
python scripts/export_gguf.py qwen2.5:0.5b-instruct-fp16 models/qwen2.5-0.5b/export
```

The C++ tokenizer does not handle Qwen's byte-level BPE yet, so prompts are token IDs. `scripts/reference_qwen.py` is a NumPy implementation of the model that reads the same export. It tokenizes the prompt, prints the IDs, and generates greedily. With `--compare-ollama` it also checks its text against Ollama's at temperature 0:

```bash
python scripts/reference_qwen.py models/qwen2.5-0.5b/export --prompt "The capital of France is"     --compare-ollama qwen2.5:0.5b-instruct-fp16 --write-logits models/qwen2.5-0.5b/export/reference_logits.bin
# Prompt token IDs: 785 6722 315 9625 374
# Reference: ' Paris. It is the largest city in Europe and the third largest city in the world. It is'
# Ollama:    ' Paris. It is the largest city in Europe and the third largest city in the world. It is'

./build/Release/inference_engine.exe models/qwen2.5-0.5b/export 20 --ids 785 6722 315 9625 374
# Generated token IDs: 12095 13 1084 374 279 7772 3283 304 4505 323 279 4843 7772 3283 304 279 1879 13 1084 374
```

The engine generates the same 20 tokens. To run the `logits` test against Qwen instead of TinyLlama, configure with `-DBAREMETAL_MODEL_DIR=models/qwen2.5-0.5b/export`. Its worst logit difference from the NumPy reference is 0.00004 over 25 positions.

## Testing and Benchmarking

### 1. Run the Checks
The CPU checks run anywhere. The GPU checks compare each kernel with a CPU reference and need a CUDA device.

To also compare the engine with Hugging Face, write the reference files and then re-run CMake's configure step, which adds the `logits` and `tokenizer_reference` tests:

```bash
python scripts/reference_logits.py models/tinyllama-15M models/tinyllama-15M/export/reference_logits.bin
python scripts/reference_tokens.py models/tinyllama-15M models/tinyllama-15M/export/tokenizer_reference.txt 1000
cmake -S . -B build
```

Then run the checks:

```bash
ctest --test-dir build -C Release -L cpu --output-on-failure
ctest --test-dir build -C Release -L gpu --output-on-failure
```

GitHub CI compiles every target and runs the CPU checks. Its standard runners have no GPU, so run the GPU checks locally.

The `tokenizer_reference` test encodes 1,023 texts and decodes 2,023 token sequences, and compares each result with Hugging Face `tokenizers`. The texts include spaces, tabs, newlines, accented letters, CJK, emoji and special tokens such as `</s>`. Most are random strings with a fixed seed. Every result matches, with `tokenizers` 0.19.1 through 0.22.2. Hugging Face decodes an added token as its original text, so `[a, </s>, a]` becomes `a</s> a`, with no space before `</s>`.

The `logits` test feeds a whole sequence through the engine, using the KV cache, and compares every logit at every position with the reference. With the default 48-token sequence, which starts from "One day, a small dragon", the largest difference is 0.00003 and the most likely next token always matches.

### 2. Benchmark the GEMM Kernel Against PyTorch
`gemm_bench` and `benchmarks/pytorch_gemm.py` run the same matrix multiplies on the same GPU and write their results as JSON.

RTX 50 series GPUs need a PyTorch build that supports `sm_120`, such as the `cu128` build below. An older build can still report `torch.cuda.is_available()` as `True` and then fail with `no kernel image is available`, so use a separate environment:

```bash
py -3.12 -m venv ~/venvs/torch-cu128
~/venvs/torch-cu128/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
~/venvs/torch-cu128/Scripts/python.exe -m pip install transformers safetensors
```

Then run both sides:

```bash
./build/Release/gemm_bench.exe benchmarks/results/baremetal_run1.json
~/venvs/torch-cu128/Scripts/python.exe benchmarks/pytorch_gemm.py benchmarks/results/pytorch_run1.json
```

Results on an RTX 5080 with PyTorch 2.11.0, pooled from two runs in `benchmarks/results/`:

| Workload | BareMetal | PyTorch |
| --- | --- | --- |
| Multiply two 256 x 256 matrices | 20 us | 21 us |
| Multiply two 4096 x 4096 matrices | 28.5 ms | 3.5 ms |
| 32 layers of vector x 4096 x 4096 matrix | 377 passes/s | 336 passes/s |

These numbers cover matrix multiplies only, so neither one is a token rate. The 32-layer row runs the matrix-vector kernel, as decoding does; before it, BareMetal reached 159 passes per second.

### 3. Benchmark Token Generation Against PyTorch
`benchmark` and `benchmarks/pytorch_tokens.py` generate 100 tokens greedily (see [Benchmark Longer Generations](#benchmark-longer-generations) for more) from the same prompt, one at a time with a KV cache, and copy the logits to the host for every token. The prompt, "One day, a small dragon" as token IDs, is fed in before the clock starts; without `--prompt-ids` both start from the start token alone. Each one times 20 repetitions and writes the results as JSON, including the prompt and the tokens it generated.

```bash
./build/Release/benchmark.exe models/tinyllama-15M/export benchmarks/results/tokens_baremetal_run1.json --prompt-ids 1 3118 2462 29892 263 2319 8338 265
~/venvs/torch-cu128/Scripts/python.exe benchmarks/pytorch_tokens.py models/tinyllama-15M benchmarks/results/tokens_pytorch_run1.json --prompt-ids 1 3118 2462 29892 263 2319 8338 265
```

Results on an RTX 5080 with `tinyllama-15M`, pooled from two runs:

| Engine | Tokens per second | Time per token |
| --- | --- | --- |
| BareMetal | 3,677 | 0.27 ms |
| PyTorch 2.11.0 with `transformers` 5.22.1 and SDPA attention | 310 | 3.23 ms |

Both engines generated the same 100 tokens.

`pytorch_tokens.py` also accepts an export directory, with `model_index.txt`, in place of a Hugging Face one. It then builds a Llama or Qwen2 model from the export's settings and loads exactly the weights the engine reads. This is how to compare Qwen2.5 0.5B, which comes from Ollama in fp16 and has no Hugging Face directory here. The prompt is "The capital of France is":

```bash
./build/Release/benchmark.exe models/qwen2.5-0.5b/export benchmarks/results/qwen_tokens_baremetal_run1.json --prompt-ids 785 6722 315 9625 374
~/venvs/torch-cu128/Scripts/python.exe benchmarks/pytorch_tokens.py models/qwen2.5-0.5b/export benchmarks/results/qwen_tokens_pytorch_run1.json --prompt-ids 785 6722 315 9625 374
```

Results on an RTX 5080 with Qwen2.5 0.5B, in 32-bit floats, pooled from two runs:

| Engine | Tokens per second | Time per token |
| --- | --- | --- |
| BareMetal | 296 | 3.37 ms |
| PyTorch 2.11.0 with `transformers` 5.22.1 and SDPA attention | 69 | 14.4 ms |

Both engines generated the same 100 tokens. Each token reads about 2 GB of weights (all but the embedding table, of which it needs one row), which the RTX 5080's 960 GB/s could do in about 2.1 ms. An Nsight Systems profile of BareMetal shows the GPU busy for 3.1 ms of each 3.4 ms token, and 89% of that is the matrix-vector kernel.

#### Benchmark Longer Generations

Both scripts take `--tokens N`, 100 by default, and `--repetitions N`, 20 by default. Each new token attends to every earlier one, so attention costs more as the sequence grows. With Qwen2.5 0.5B, which allows 32,768 positions:

```bash
./build/Release/benchmark.exe models/qwen2.5-0.5b/export benchmarks/results/length/qwen_baremetal_8000.json --tokens 8000 --repetitions 2 --prompt-ids 785 6722 315 9625 374
~/venvs/torch-cu128/Scripts/python.exe benchmarks/pytorch_tokens.py models/qwen2.5-0.5b/export benchmarks/results/length/qwen_pytorch_8000.json --tokens 8000 --repetitions 2 --prompt-ids 785 6722 315 9625 374
```

| Tokens generated | Repetitions | BareMetal before split attention | BareMetal | PyTorch | Lead |
| --- | --- | --- | --- | --- | --- |
| 100 | 20 | 284 tokens/s | 296 tokens/s | 67 tokens/s | 4.4× |
| 500 | 10 | 244 tokens/s | 293 tokens/s | 67 tokens/s | 4.4× |
| 1,000 | 5 | 211 tokens/s | 289 tokens/s | 69 tokens/s | 4.2× |
| 2,000 | 3 | 172 tokens/s | 284 tokens/s | 69 tokens/s | 4.1× |
| 4,000 | 3 | 114 tokens/s | 273 tokens/s | 71 tokens/s | 3.8× |
| 8,000 | 2 | 71 tokens/s | 253 tokens/s | 70 tokens/s | 3.6× |

The rates are averages over the whole generation. Both engines generated the same tokens at every length, all 8,000 included. Before split attention, each token cost about 2 ms more per 1,000 earlier positions, and tokens 4,000 to 8,000 took 19.4 ms each, slower than PyTorch's 14.6 ms. Now they take 4.3 ms each, against 3.4 ms for the first 500. At 8,000 tokens attention is 17% of BareMetal's GPU time. PyTorch's time per token barely changes with length: it is limited by its overhead per token, not by attention. Results are in `benchmarks/results/length/`; TinyLlama allows only 256 positions, so it is not included.

To redraw the chart in [Performance](#performance), save the output of `logits_test` for each model, as `benchmarks/results/logits_test.txt` for TinyLlama and `benchmarks/results/qwen_logits_test.txt` for Qwen. Make sure every result file has both `_run1` and `_run2` versions, and run:

```bash
python scripts/plot_benchmarks.py
```

The script stops if the engines generated different tokens for either model or the results came from different GPUs.

To redraw the animations, also save the output of `kernel_tests` as `benchmarks/results/kernel_tests.txt`, and run:

```bash
python scripts/animate_benchmarks.py
```

To redraw the charts of how the engine got faster, run:

```bash
python scripts/plot_progress.py
```

It reads three folders in `benchmarks/results/`:

- `versions/` holds each version's token benchmark, taken from the commit that added the change.
- `length/` holds the length sweep, including BareMetal before split attention.
- `profiles/` holds GPU time per token by kind of work. To add a profile, record one with Nsight Systems and summarize it:

```bash
nsys profile -t cuda --cuda-graph-trace=node -o qwen ./build/Release/benchmark.exe models/qwen2.5-0.5b/export --tokens 100 --repetitions 20 --prompt-ids 785 6722 315 9625 374
nsys export --type sqlite -o qwen.sqlite qwen.nsys-rep
python scripts/summarize_profile.py qwen.sqlite benchmarks/results/profiles/qwen_4-split-attention_100.json --tokens 100 --repetitions 20
```

The chart's time per token comes from the benchmark results, not the profiles: profiling adds overhead of its own. Whatever the GPU's kernels don't account for is shown as CPU work, copies and launch gaps.

### 4. Run the API Server

```bash
./build/Release/server.exe models/tinyllama-15M/export
```

The server does not open a socket yet. It processes one simulated request through `forward()` and exits.

## Current Status

The engine runs small Llama-architecture models, and its logits match Hugging Face `transformers`. It also runs Qwen2 models exported from GGUF, matching a NumPy reference and Ollama's output. It is still a work in progress.

| Component | Status |
| --- | --- |
| Forward pass and greedy generation | Works, one token at a time, for a batch of one. Each token replays a CUDA graph; `set_use_graphs(false)` launches kernels separately, with identical logits. |
| GEMM kernel | Works. Input and output must be separate buffers. A single-row multiply, which is every one in decoding, runs a separate matrix-vector kernel. |
| RMSNorm, RoPE, softmax, SwiGLU and attention kernels | Work. Attention splits each head's positions into 32 chunks (flash-decoding) and supports head sizes up to 128. |
| KV cache | Works |
| Weight loading | Works for 32-bit float exports. The GGUF export dequantizes Q8_0 and Q4_0 to 32-bit floats; other quantized types are not supported. |
| Tokenizer | BPE for SentencePiece-style tokenizers, matching Hugging Face. Byte-level BPE (Llama 3, Qwen) is not supported in C++ yet; `scripts/reference_qwen.py` has a Python version. |
| Server | Simulates one request. No socket is opened. |
