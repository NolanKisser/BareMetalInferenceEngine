"""Summarizes an Nsight Systems profile of `benchmark` as GPU time per token, by kind of work.

Usage: python summarize_profile.py <profile.sqlite> <output.json> --tokens N --repetitions N [--prompt-length N]

Record and export the profile with, for example:

    nsys profile -t cuda --cuda-graph-trace=node -o qwen benchmark.exe <model_dir> --tokens 100 --repetitions 20 --prompt-ids 785 6722 315 9625 374
    nsys export --type sqlite -o qwen.sqlite qwen.nsys-rep

`benchmark` runs 10 warm-up passes, then for each repetition feeds all but the
last prompt token and generates the tokens. Each of those is one pass through the
layers, so kernel time is divided by that count. The output layer runs once per
call rather than once per pass, which makes it look about 3% smaller at 100
tokens and makes no visible difference at longer lengths. Standard library only.
"""
import json
import sqlite3
import sys

WARM_UP_PASSES = 10
CATEGORIES = {
    "matrix_multiply": ("gemm_kernel", "gemv_kernel", "gemv_f16_kernel"),
    "attention": ("attention_scores_kernel", "attention_mix_kernel", "softmax_kernel",
                  "attention_split_kernel", "attention_combine_kernel"),
}


def option(args, flag, default=None):
    if flag in args:
        return int(args[args.index(flag) + 1])
    if default is None:
        sys.exit(__doc__)
    return default


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(__doc__)
    tokens = option(args, "--tokens")
    repetitions = option(args, "--repetitions")
    prompt_length = option(args, "--prompt-length", 5)
    passes = WARM_UP_PASSES + repetitions * (prompt_length - 1 + tokens)

    db = sqlite3.connect(args[0])
    rows = db.execute("""SELECT s.value, COUNT(*), SUM(k.end - k.start)
                         FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
                         GROUP BY s.value""").fetchall()
    kernels = {name: {"launches": count, "total_ns": total} for name, count, total in rows}
    ms_per_token = {category: 0.0 for category in (*CATEGORIES, "other_kernels")}
    for name, info in kernels.items():
        category = next((c for c, names in CATEGORIES.items() if name in names), "other_kernels")
        ms_per_token[category] += info["total_ns"] / passes / 1e6

    summary = {
        "tokens": tokens,
        "repetitions": repetitions,
        "passes": passes,
        "gpu_ms_per_token": ms_per_token,
        "kernels": kernels,
    }
    with open(args[1], "w") as file:
        json.dump(summary, file, indent=2)
    print(f"{args[1]}: " + ", ".join(f"{k} {v:.3f} ms" for k, v in ms_per_token.items()))


if __name__ == "__main__":
    main()
