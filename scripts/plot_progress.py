"""Draws the README's charts of how the engine got faster. Standard library only.

Usage: python plot_progress.py

Writes three charts to docs/, each as -light.svg and -dark.svg:
  progress         tokens per second after each change, for both models
  time-per-token   where each Qwen2.5 0.5B token's time goes, from Nsight Systems
  long-generation  tokens per second against the number of tokens generated

Reads benchmarks/results/versions/ (each version's token benchmark, taken from
the commit that introduced it), benchmarks/results/profiles/ (written by
summarize_profile.py) and benchmarks/results/length/. The charts animate once
and then hold; with reduced motion they appear in their final state.
"""
import json
import math
import statistics
import sys
from xml.sax.saxutils import escape

from plot_benchmarks import OUTPUT, RESULTS, ROOT, THEMES, text

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

# (file prefix, label). Each version adds one change to the one before.
VERSIONS = [
    ("1-tiled", "Tiled matrix multiply"),
    ("2-gemv", "+ Matrix-vector kernel"),
    ("3-graphs", "+ CUDA graphs"),
    ("4-split-attention", "+ Split attention"),
    ("5-fp16", "+ 16-bit weights"),
]
LENGTHS = (100, 500, 1000, 2000, 4000, 8000)

# Colors for kinds of work, validated with the dataviz skill's validate_palette.js
# against each theme's surface. They avoid the BareMetal blue and PyTorch orange.
WORK = {
    "light": {"matrix_multiply": "#00b894", "attention": "#6a4ce2", "other_kernels": "#f2a600", "rest": "#d6d5cd"},
    "dark": {"matrix_multiply": "#00a888", "attention": "#9887ef", "other_kernels": "#d28e05", "rest": "#4a4a46"},
}
WORK_LABELS = {
    "matrix_multiply": "Matrix multiplies",
    "attention": "Attention",
    "other_kernels": "Other kernels",
    "rest": "CPU, copies and launch gaps",
}


def read(path):
    return json.loads(path.read_text())


def pooled_ms(paths):
    """Median time per token over every sample in the files."""
    results = [read(p) for p in paths]
    count = results[0]["generated_tokens"]
    return 1000 * statistics.median(s for r in results for s in r["samples"]) / count


def read_data():
    versions = RESULTS / "versions"
    data = {"models": [], "device": None}
    for prefix, name, axis_max, axis_step in (("tokens", "tinyllama-15M", 5000, 1000), ("qwen_tokens", "Qwen2.5 0.5B", 500, 100)):
        rates = []
        for version, _ in VERSIONS:
            paths = sorted(versions.glob(f"{version}_{prefix}_baremetal_run*.json"))
            if len(paths) != 2:
                sys.exit(f"Expected two runs of {version}_{prefix}_baremetal in {versions}")
            rates.append(1000 / pooled_ms(paths))
        pytorch = 1000 / pooled_ms(sorted(RESULTS.glob(f"{prefix}_pytorch_run*.json")))
        data["models"].append({"name": name, "rates": rates, "pytorch": pytorch, "axis_max": axis_max, "axis_step": axis_step})

    # Time per token: GPU work from the profiles, the rest of the measured time
    rows = []
    for tokens, versions_here in ((100, VERSIONS), (8000, VERSIONS[2:])):
        for version, label in versions_here:
            profile = read(RESULTS / "profiles" / f"qwen_{version}_{tokens}.json")
            if tokens == 100:
                total = pooled_ms(sorted(versions.glob(f"{version}_qwen_tokens_baremetal_run*.json")))
            else:
                name = {"3-graphs": "qwen_baremetal_before_split", "4-split-attention": "qwen_baremetal_f32"}.get(version, "qwen_baremetal")
                total = pooled_ms([RESULTS / "length" / f"{name}_{tokens}.json"])
            parts = dict(profile["gpu_ms_per_token"])
            parts["rest"] = total - sum(parts.values())
            if parts["rest"] < 0:
                sys.exit(f"The profile of {version} at {tokens} tokens has more GPU time than the measured time per token")
            rows.append({"tokens": tokens, "label": label, "parts": parts, "total": total})
    data["breakdown"] = rows

    # Rates against length
    series = {}
    for key, name in (("after", "qwen_baremetal"), ("f32", "qwen_baremetal_f32"), ("before", "qwen_baremetal_before_split"), ("pytorch", "qwen_pytorch")):
        series[key] = []
        for n in LENGTHS:
            result = read(RESULTS / "length" / f"{name}_{n}.json")
            series[key].append(result["tokens_per_s"])
            data["device"] = data["device"] or result["device"]
            if key == "after":
                pytorch_tokens = read(RESULTS / "length" / f"qwen_pytorch_{n}.json")["tokens"]
                if result["tokens"] != pytorch_tokens:
                    sys.exit(f"BareMetal and PyTorch generated different tokens at {n}, so their speeds are not comparable.")
    data["length"] = series
    data["device"] = data["device"].replace("NVIDIA GeForce ", "")
    return data


class Motion:
    """CSS animations that play once and hold their final state.

    Every element is drawn in its final state, and an animation only runs from
    the start state to it, so with reduced motion everything simply shows.
    """

    def __init__(self):
        self.rules = []

    def add(self, frames, start, duration, easing="cubic-bezier(.2,.7,.2,1)"):
        name = f"m{len(self.rules)}"
        self.rules.append(f"@keyframes {name}{{from{{{frames}}}}}.{name}{{animation:{name} {duration:.2f}s {easing} {start:.2f}s both}}")
        return name

    def grow(self, start, duration=0.7):
        return self.add("transform:scaleX(0)", start, duration)

    def fade(self, start, duration=0.4):
        return self.add("opacity:0", start, duration, "ease-out")

    def css(self):
        return ("\n".join(self.rules) + "\n.grow{transform-box:fill-box;transform-origin:0 50%}\n"
                "@media (prefers-reduced-motion:reduce){*{animation:none!important}}")


def svg(width, height, label, theme, motion, body, defs=""):
    c = THEMES[theme]
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{escape(label, {chr(34): "&quot;"})}" font-family="{FONT}">',
        f"<style>{motion.css()}</style>",
        f"<defs>{defs}</defs>" if defs else "",
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="8" fill="{c["surface"]}" stroke="{c["border"]}"/>',
        *body,
        "</svg>\n",
    ])


def bar(x0, x1, y, height, fill, css_class="", radius=4, opacity=1.0):
    """A horizontal bar: square at the baseline, rounded at the data end."""
    radius = min(radius, (x1 - x0) / 2, height / 2)
    cls = f' class="{css_class}"' if css_class else ""
    alpha = f' fill-opacity="{opacity}"' if opacity < 1 else ""
    return (f'<path{cls} fill="{fill}"{alpha} d="M{x0:.1f} {y:.1f}H{x1 - radius:.1f}Q{x1:.1f} {y:.1f} {x1:.1f} {y + radius:.1f}'
            f'V{y + height - radius:.1f}Q{x1:.1f} {y + height:.1f} {x1 - radius:.1f} {y + height:.1f}H{x0:.1f}Z"/>')


def legend_item(x, y, fill, label, c, dashed=False, line=False):
    if line:
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        mark = f'<line x1="{x}" x2="{x + 18}" y1="{y - 4}" y2="{y - 4}" stroke="{fill}" stroke-width="2"{dash}/>'
    else:
        mark = f'<rect x="{x}" y="{y - 9}" width="10" height="10" rx="2" fill="{fill}"/>'
    return mark + text(x + (24 if line else 15), y, label, 13, c["ink2"])


def text_width(content, size):
    """A rough width for system-ui text, enough to place labels side by side."""
    narrow = sum(ch in ",.ilI1 " for ch in content)
    return size * (0.56 * (len(content) - narrow) + 0.3 * narrow)


# --- Chart 1: tokens per second after each change ---

def draw_progress(d, theme):
    c = THEMES[theme]
    motion = Motion()
    width, height = 900, 406
    first, last = d["models"][0]["rates"][0], d["models"][0]["rates"][-1]
    q_first, q_last = d["models"][1]["rates"][0], d["models"][1]["rates"][-1]
    body = [
        text(28, 46, f"Tokens per second after each change: {last / first:.1f}× on tinyllama-15M, {q_last / q_first:.1f}× on Qwen2.5 0.5B", 21, c["ink"], weight=600),
        text(28, 70, f"Greedy generation of 100 tokens, 32-bit arithmetic, on one {d['device']}, median of 40 runs. Each row adds one change.", 14, c["ink2"]),
        legend_item(28, 100, c["baremetal"], "BareMetal", c),
        legend_item(124, 100, c["pytorch"], "PyTorch with Hugging Face transformers", c, dashed=True, line=True),
    ]
    label_width, plot_width = 150, 196
    for panel, m in enumerate(d["models"]):
        x0 = 28 + panel * 444
        left = x0 + label_width
        sx = lambda v: left + plot_width * v / m["axis_max"]
        top = 140
        body.append(text(x0, top, m["name"], 15, c["ink"], weight=600))
        grid_top, grid_bottom = top + 14, top + 14 + len(VERSIONS) * 34
        for tick in range(0, m["axis_max"] + 1, m["axis_step"]):
            color = c["axis"] if tick == 0 else c["grid"]
            body.append(f'<line x1="{sx(tick):.1f}" x2="{sx(tick):.1f}" y1="{grid_top}" y2="{grid_bottom}" stroke="{color}"/>')
            body.append(text(sx(tick), grid_bottom + 16, f"{tick:,}", 11, c["muted"], "middle"))
        for i, (rate, (_, label)) in enumerate(zip(m["rates"], VERSIONS)):
            y = grid_top + 6 + 34 * i
            start = 0.3 + 0.55 * i
            final = i == len(VERSIONS) - 1
            body.append(text(x0, y + 15, label, 13, c["ink"] if final else c["ink2"], weight=600 if final else 400))
            body.append(bar(left, sx(rate), y, 22, c["baremetal"], "grow " + motion.grow(start), opacity=1.0 if final else 0.45))
            value = f"{rate:,.0f}"
            body.append(f'<g class="{motion.fade(start + 0.5)}">' + text(sx(rate) + 6, y + 16, value, 14, c["ink"], weight=600)
                        + (text(sx(rate) + 10 + text_width(value, 14), y + 16, f"{rate / m['rates'][0]:.1f}×", 12, c["ink2"]) if i else "") + "</g>")
        x = sx(m["pytorch"])
        fade = motion.fade(0.3 + 0.55 * len(VERSIONS))
        body.append(f'<g class="{fade}"><line x1="{x:.1f}" x2="{x:.1f}" y1="{grid_top - 2}" y2="{grid_bottom}" stroke="{c["pytorch"]}" stroke-width="2" stroke-dasharray="5 4"/>'
                    + text(x + 5, grid_top + 2, f"PyTorch {m['pytorch']:,.0f}", 11, c["ink2"]) + "</g>")
    body.append(f'<line x1="28" x2="{width - 28}" y1="{height - 40}" y2="{height - 40}" stroke="{c["grid"]}"/>')
    body.append(text(28, height - 18, "Multiples are against the first row. Each model has its own scale. Data: benchmarks/results/versions/", 12, c["muted"]))
    label = (f"Tokens per second after each change. tinyllama-15M: " + ", ".join(f"{r:,.0f}" for r in d["models"][0]["rates"])
             + f"; PyTorch {d['models'][0]['pytorch']:,.0f}. Qwen2.5 0.5B: " + ", ".join(f"{r:,.0f}" for r in d["models"][1]["rates"])
             + f"; PyTorch {d['models'][1]['pytorch']:,.0f}. The changes, in order: a matrix-vector kernel, CUDA graphs, split attention and 16-bit weights.")
    return svg(width, height, label, theme, motion, body)


# --- Chart 2: where each token's time goes ---

def luminance(hex_color):
    channels = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a, b):
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def draw_time_per_token(d, theme):
    c, work = THEMES[theme], WORK[theme]
    motion = Motion()
    width = 900
    left, plot_width, axis_max = 196, 560, 15
    sx = lambda v: left + plot_width * v / axis_max
    rows = d["breakdown"]
    short = [r for r in rows if r["tokens"] == 100]
    long = [r for r in rows if r["tokens"] == 8000]
    body = [
        text(28, 46, f"Time per Qwen2.5 0.5B token: {short[0]['total']:.1f} ms at the start, {short[-1]['total']:.1f} ms now", 21, c["ink"], weight=600),
        text(28, 70, "Milliseconds per token. GPU work is from Nsight Systems; the rest of each measured token is CPU work, copies and gaps.", 14, c["ink2"]),
    ]
    x = 28
    for key in ("matrix_multiply", "attention", "other_kernels", "rest"):
        body.append(legend_item(x, 100, work[key], WORK_LABELS[key], c))
        x += 15 + text_width(WORK_LABELS[key], 13) + 22

    y = 136
    groups = (("Generating 100 tokens", short), ("Generating 8,000 tokens, average per token", long))
    row_index = 0
    grid_top = y
    layout = []
    for title, group_rows in groups:
        layout.append(("title", title, y))
        y += 12
        for r in group_rows:
            layout.append(("row", r, y))
            y += 32
        y += 22
    grid_bottom = y - 22
    for tick in range(0, axis_max + 1, 3):
        color = c["axis"] if tick == 0 else c["grid"]
        body.append(f'<line x1="{sx(tick):.1f}" x2="{sx(tick):.1f}" y1="{grid_top + 6}" y2="{grid_bottom}" stroke="{color}"/>')
        body.append(text(sx(tick), grid_bottom + 16, f"{tick} ms", 11, c["muted"], "middle"))

    for kind, item, row_y in layout:
        if kind == "title":
            body.append(text(28, row_y, item, 13, c["ink"], weight=600))
            continue
        r = item
        start = 0.3 + 0.45 * row_index
        row_index += 1
        body.append(text(28, row_y + 15, r["label"], 13, c["ink2"]))
        segments, x = [], left
        keys = [k for k in ("matrix_multiply", "attention", "other_kernels", "rest") if r["parts"][k] > 0]
        for i, key in enumerate(keys):
            x1 = sx(sum(r["parts"][k] for k in keys[:i + 1]))
            gap = 2 if i < len(keys) - 1 else 0  # a 2px surface gap between segments
            if i == len(keys) - 1:
                segments.append(bar(x, x1, row_y, 22, work[key]))
            else:
                segments.append(f'<rect x="{x:.1f}" y="{row_y}" width="{max(x1 - x - gap, 0.5):.1f}" height="22" fill="{work[key]}"/>')
            value = r["parts"][key]
            if value >= 1.0 and x1 - x - gap >= 26:
                ink = c["ink"] if contrast(c["ink"], work[key]) >= contrast(c["surface"], work[key]) else c["surface"]
                segments.append(text((x + x1 - gap) / 2, row_y + 15.5, f"{value:.1f}", 12, ink, "middle", weight=500))
            x = x1
        body.append(f'<g class="grow {motion.grow(start, 0.8)}">' + "".join(segments) + "</g>")
        body.append(f'<g class="{motion.fade(start + 0.6)}">' + text(sx(r["total"]) + 8, row_y + 16, f"{r['total']:.2f} ms", 14, c["ink"], weight=600) + "</g>")

    height = grid_bottom + 70
    body.append(f'<line x1="28" x2="{width - 28}" y1="{height - 40}" y2="{height - 40}" stroke="{c["grid"]}"/>')
    body.append(text(28, height - 18, "Segments under 1 ms are not labeled. Data: benchmarks/results/profiles/, versions/ and length/", 12, c["muted"]))
    describe = lambda r: (f"{r['label']}, {r['tokens']:,} tokens: {r['total']:.2f} ms, of which matrix multiplies {r['parts']['matrix_multiply']:.2f}, "
                          f"attention {r['parts']['attention']:.2f}, other kernels {r['parts']['other_kernels']:.2f}, and CPU, copies and gaps {r['parts']['rest']:.2f}")
    label = "Time per Qwen2.5 0.5B token, by kind of work. " + ". ".join(describe(r) for r in rows) + "."
    return svg(width, height, label, theme, motion, body)


# --- Chart 3: tokens per second against length ---

def draw_long_generation(d, theme):
    c = THEMES[theme]
    motion = Motion()
    width, height = 900, 476
    left, right, top, bottom = 78, 640, 128, 376
    y_max = 500
    log_lo, log_hi = math.log10(LENGTHS[0]), math.log10(LENGTHS[-1])
    sx = lambda n: left + (right - left) * (math.log10(n) - log_lo) / (log_hi - log_lo)
    sy = lambda v: bottom - (bottom - top) * v / y_max
    s = d["length"]
    lead_short, lead_long = s["after"][0] / s["pytorch"][0], s["after"][-1] / s["pytorch"][-1]
    body = [
        text(28, 46, f"Qwen2.5 0.5B tokens per second by generation length: {lead_long:.1f}× PyTorch at 8,000 tokens", 21, c["ink"], weight=600),
        text(28, 70, f"Average over the whole generation, greedy, on one {d['device']}. PyTorch runs in 32-bit floats; every line generated the same tokens.", 14, c["ink2"]),
        legend_item(28, 100, c["baremetal"], "BareMetal", c, line=True),
        legend_item(126, 100, c["baremetal"] + '" stroke-opacity="0.45', "with 32-bit weights", c, line=True),
        legend_item(272, 100, c["muted"], "before split attention", c, dashed=True, line=True),
        legend_item(434, 100, c["pytorch"], "PyTorch with Hugging Face transformers", c, line=True),
    ]
    for tick in range(0, y_max + 1, 100):
        color = c["axis"] if tick == 0 else c["grid"]
        body.append(f'<line x1="{left}" x2="{right}" y1="{sy(tick):.1f}" y2="{sy(tick):.1f}" stroke="{color}"/>')
        body.append(text(left - 8, sy(tick) + 4, f"{tick}", 12, c["muted"], "end"))
    for n in LENGTHS:
        body.append(text(sx(n), bottom + 18, f"{n:,}", 12, c["muted"], "middle"))
    body.append(text((left + right) / 2, bottom + 38, "Tokens generated (log scale)", 12, c["muted"], "middle"))
    body.append(text(left - 8, top - 14, "Tokens/s", 12, c["muted"], "end"))

    defs = (f'<clipPath id="reveal-{theme}"><rect class="grow {motion.grow(0.3, 1.8)}" x="{left - 10}" y="{top - 20}" '
            f'width="{right - left + 20}" height="{bottom - top + 40}"/></clipPath>')
    lines = []
    for key, color, dashed, opacity in (("pytorch", c["pytorch"], False, 1), ("before", c["muted"], True, 1),
                                        ("f32", c["baremetal"], False, 0.45), ("after", c["baremetal"], False, 1)):
        points = " ".join(f"{sx(n):.1f},{sy(v):.1f}" for n, v in zip(LENGTHS, s[key]))
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        alpha = f' opacity="{opacity}"' if opacity < 1 else ""
        series = [f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"{dash}/>']
        for n, v in zip(LENGTHS, s[key]):
            series.append(f'<circle cx="{sx(n):.1f}" cy="{sy(v):.1f}" r="4" fill="{color}" stroke="{c["surface"]}" stroke-width="2"/>')
        lines.append(f'<g{alpha}>' + "".join(series) + "</g>")
    body.append(f'<g clip-path="url(#reveal-{theme})">' + "".join(lines) + "</g>")

    # End labels. The two lower lines end within 2 tokens/s of each other, so
    # one label goes above its point and one below.
    end = sx(LENGTHS[-1]) + 12
    labels = [
        (sy(s["after"][-1]) + 5, f"{s['after'][-1]:.0f}", "BareMetal"),
        (sy(s["f32"][-1]) + 5, f"{s['f32'][-1]:.0f}", "BareMetal with 32-bit weights"),
        (sy(s["before"][-1]) - 10, f"{s['before'][-1]:.0f}", "BareMetal before split attention"),
        (sy(s["pytorch"][-1]) + 18, f"{s['pytorch'][-1]:.0f}", "PyTorch"),
    ]
    if s["before"][-1] < s["pytorch"][-1]:
        labels[2], labels[3] = (labels[2][0] + 28, *labels[2][1:]), (labels[3][0] - 28, *labels[3][1:])
    group = []
    for y, value, name in labels:
        group.append(text(end, y, value, 14, c["ink"], weight=600) + text(end + 6 + text_width(value, 14), y, name, 12, c["ink2"]))
    group.append(text(sx(LENGTHS[0]) + 8, sy(s["after"][0]) - 12, f"{lead_short:.1f}× PyTorch", 12, c["ink2"]))
    group.append(text(sx(LENGTHS[-1]), sy(s["after"][-1]) - 14, f"{lead_long:.1f}× PyTorch", 12, c["ink2"], "middle"))
    body.append(f'<g class="{motion.fade(2.0)}">' + "".join(group) + "</g>")

    body.append(f'<line x1="28" x2="{width - 28}" y1="{height - 40}" y2="{height - 40}" stroke="{c["grid"]}"/>')
    body.append(text(28, height - 18, "Each new token attends to every earlier one, so attention costs more as the sequence grows. Data: benchmarks/results/length/", 12, c["muted"]))
    describe = lambda key: ", ".join(f"{v:.0f} at {n:,}" for n, v in zip(LENGTHS, s[key]))
    label = (f"Qwen2.5 0.5B tokens per second by number of tokens generated. BareMetal: {describe('after')}. "
             f"BareMetal with 32-bit weights: {describe('f32')}. BareMetal before split attention: {describe('before')}. PyTorch: {describe('pytorch')}.")
    return svg(width, height, label, theme, motion, body, defs)


def main():
    data = read_data()
    OUTPUT.mkdir(exist_ok=True)
    for theme in THEMES:
        for name, draw in (("progress", draw_progress), ("time-per-token", draw_time_per_token), ("long-generation", draw_long_generation)):
            path = OUTPUT / f"{name}-{theme}.svg"
            path.write_text(draw(data, theme), encoding="utf-8")
            print(f"Wrote {path.relative_to(ROOT)}")
    for m in data["models"]:
        print(f"{m['name']}: " + ", ".join(f"{r:.1f}" for r in m["rates"]) + f" tokens/s; PyTorch {m['pytorch']:.1f}")
    for r in data["breakdown"]:
        print(f"{r['tokens']:5d} {r['label']:24s} {r['total']:6.2f} ms: " + ", ".join(f"{k} {v:.2f}" for k, v in r["parts"].items()))


if __name__ == "__main__":
    main()
