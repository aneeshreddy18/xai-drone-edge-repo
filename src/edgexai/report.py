"""Assemble results/benchmark.json + results/compare/summary.json into markdown.

    python -m edgexai.report                       # writes results/RESULTS.md
    python -m edgexai.report --readme README.md    # also fills the block between the RESULTS markers

Nothing here is typed by hand: every number in the README results block comes from a run.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .benchmark import to_markdown as bench_md
from .compare import to_markdown as compare_md

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def build(results: Path, fig_dir: Path | None, n_figs: int = 3) -> str:
    parts: list[str] = []
    b = results / "benchmark.json"
    if b.exists():
        r = json.loads(b.read_text())
        env = r["env"]
        parts += ["### Accuracy, size and speed\n", bench_md(r),
                  f"\n_Measured with ONNX Runtime {env['ort']} on {env['cores']} CPU cores, {env['n_latency_images']} images, "
                  f"{env['runs']} timed runs, input {env['imgsz']}px. e2e = letterbox + inference + NMS._\n"]  # fmt: skip
    c = results / "compare" / "summary.json"
    if c.exists():
        s = json.loads(c.read_text())
        cfg = s["config"]
        parts += ["### Does INT8 change what the model looks at?\n", compare_md(s),
                  f"\n_D-RISE: {cfg['n_masks']} masks/pass, grid {cfg['grid']}, p1 {cfg['p1']}; EigenCAM levels {cfg['eigen_levels']}; "
                  f"input-noise control sigma {cfg['noise']}; seed {cfg['seed']}._\n"]  # fmt: skip
        figs = sorted((results / "compare" / "figures").glob("*_t0_*.png"))[:n_figs] + sorted((results / "compare" / "figures").glob("*_eigencam.png"))[:1]
        if figs and fig_dir:
            fig_dir.mkdir(parents=True, exist_ok=True)
            parts.append("### Examples\n")
            for f in figs:
                shutil.copy(f, fig_dir / f.name)
                parts.append(f"![{f.stem}]({fig_dir.as_posix()}/{f.name})\n")
    return "\n".join(parts) if parts else "_No results yet: run `make bench compare`._\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--readme", default=None)
    ap.add_argument("--fig-dir", default="docs/figures")
    a = ap.parse_args()
    md = build(Path(a.results), Path(a.fig_dir))
    out = Path(a.results) / "RESULTS.md"
    out.write_text(md)
    print(f"wrote {out}")
    if a.readme:
        p = Path(a.readme)
        t = p.read_text()
        if START in t and END in t:
            t = t[: t.index(START) + len(START)] + "\n" + md + "\n" + t[t.index(END) :]
            p.write_text(t)
            print(f"updated {p}")
        else:
            print(f"markers {START} / {END} not found in {p}")


if __name__ == "__main__":
    main()
