"""Does quantising a model change what it looks at?  FP32 vs INT8 explanation comparison.

    python -m edgexai.compare --fp32 models/fp32.onnx --int8 models/int8.onnx \
        --images data/visdrone/images/val --n-images 20 --n-masks 300 --out results/compare

Design
------
* Targets: the FP32 model's confident detections that the INT8 model *also* makes (same class,
  IoU >= 0.5). Explaining something only one model sees would confound "different reasoning"
  with "different output".
* Two explainers, identical for both models (gradient-free, so they work on INT8):
  - D-RISE   per-detection, black-box. The same random masks are used for both models.
  - EigenCAM image-level, from the three feature maps feeding the Detect head.
* Agreement metrics: Spearman rank correlation (global / local), IoU of the top-5% and top-20% pixels.
* Faithfulness: deletion test. Remove the most salient pixels (in multiples of the target's own
  area) and watch the model's score for the target; lower AUC = a better map. Every map is
  evaluated on BOTH models, so "does the FP32 map explain the INT8 model?" is measured directly.
* Controls (these are what make the numbers interpretable). D-RISE is Monte-Carlo, so two
  regimes are reported, each with a control built on the same footing:
  - paired    FP32 and INT8 explained with the SAME random masks (sensitive to model change).
              Control: FP32 vs FP32 on an input with tiny Gaussian noise, same masks.
  - unpaired  INT8 vs FP32 explained with DIFFERENT masks.
              Control: FP32 vs FP32 with a different mask seed (noise floor of the explainer).
  - EigenCAM (deterministic): FP32 vs INT8; control FP32 vs FP32 on the noisy input.
  - A random saliency map is the reference for the deletion test.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .detector import OnnxDetector, match_detections, nms_detections, split_output
from .explain.drise import drise, normalise
from .explain.eigencam import eigencam
from .explain.graph import ensure_explain_model
from .explain.metrics import agreement, deletion_auc, local_window, localisation
from .viz import overlay_heatmap, tile

MAPS = ("drise_fp32", "drise_int8", "eigen_fp32", "eigen_int8", "random")


def _targets(fp_out, i8_out, conf, max_dets, min_side=4.0):
    """FP32 detections that INT8 also detects. Returns boxes, classes, confs, n_fp32_dets, n_matched (before the cap)."""
    b1, s1, c1 = nms_detections(*split_output(fp_out), conf, 0.7)
    b2, s2, c2 = nms_detections(*split_output(i8_out), conf, 0.7)
    big = ((b1[:, 2] - b1[:, 0]) >= min_side) & ((b1[:, 3] - b1[:, 1]) >= min_side) if len(b1) else np.zeros(0, bool)
    b1, s1, c1 = b1[big], s1[big], c1[big]
    mt = match_detections(b1, c1, b2, c2)
    matched = np.where(mt >= 0)[0]
    keep = matched[:max_dets]
    return b1[keep], c1[keep], s1[keep], len(b1), len(matched)


def _panel(lb, vb, box, maps: dict, valid, cell=256):
    x0, y0, x1, y1 = local_window(box, vb, min_half=40)
    crop = lb[y0:y1, x0:x1].copy()
    base = crop.copy()
    cv2.rectangle(base, (int(round(box[0] - x0)), int(round(box[1] - y0))), (int(round(box[2] - x0)), int(round(box[3] - y0))), (0, 255, 255), 1)
    sl = np.s_[y0:y1, x0:x1]
    lo = {k: float(np.percentile(v[valid > 0], 50)) for k, v in maps.items() if k.startswith("drise")}  # hide the flat background
    hm = lambda k: overlay_heatmap(crop, maps[k][sl], 0.6, lo=lo[k])  # noqa: E731
    df = lambda a, b: overlay_heatmap(crop, np.abs(maps[a][sl] - maps[b][sl]), 0.7, 0.0, 0.5)  # noqa: E731
    ims = [base, hm("drise_fp32"), hm("drise_int8"), df("drise_fp32", "drise_int8"), hm("drise_noisy"), df("drise_fp32", "drise_noisy"), hm("drise_ctrl")]
    t = ["target", "FP32", "INT8 (same masks)", "|FP32-INT8|", "FP32+noise (same masks)", "|FP32-FP32+noise|", "FP32 (new masks)"]
    return tile(ims, t, cell)


def _eigen_panel(lb, vb, eig_f, eig_i, eig_n, cell=420):
    x0, y0, x1, y1 = vb
    sl = np.s_[y0:y1, x0:x1]
    img = lb[sl]
    lo = float(np.percentile(eig_f[sl], 60))  # hide the weak background response
    hm = lambda m: overlay_heatmap(img, m[sl], 0.65, lo=lo)  # noqa: E731
    ims = [img, hm(eig_f), hm(eig_i), overlay_heatmap(img, np.abs(eig_f - eig_i)[sl], 0.7, 0.0, 0.5), hm(eig_n)]
    t = ["input", "EigenCAM FP32", "EigenCAM INT8", "|FP32-INT8|", "FP32 + noise"]
    return tile(ims, t, cell, int(round(cell * (y1 - y0) / (x1 - x0))))


def cluster_bootstrap_ci(values: np.ndarray, groups: np.ndarray, n=2000, seed=0) -> tuple[float, float, float]:
    """Mean and 95% CI resampling *images* (detections inside one image are not independent)."""
    ok = ~np.isnan(values)
    values, groups = values[ok], groups[ok]
    if len(values) == 0:
        return (float("nan"),) * 3
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    cnts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), (n, len(uniq)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


AGREE_METRICS = ("spearman", "spearman_local", "iou5", "iou20_local")
FAMILIES = (  # (key, test column prefix, control column prefix, title)
    ("drise_paired", "drise_paired", "drise_paired_ctrl", "D-RISE, same masks"),
    ("drise_unpaired", "drise_unpaired", "drise_unpaired_ctrl", "D-RISE, different masks"),
    ("eigen", "eigen", "eigen_ctrl", "EigenCAM"),
)


def summarise(df, out: Path, cfg: dict, sanity: dict, counts: dict) -> dict:
    from scipy.stats import wilcoxon

    S: dict = {"config": cfg, "sanity": sanity, "coverage": counts, "agreement": {}, "deletion": {}, "localisation": {}}
    g = df["image"].to_numpy()

    def ci(col):
        m, lo, hi = cluster_bootstrap_ci(df[col].to_numpy(float), g)
        return {"mean": m, "ci_lo": lo, "ci_hi": hi}

    def paired_p(a, b):  # per-image means: detections within an image are not independent
        t = df.groupby("image")[[a, b]].mean().dropna()
        if len(t) < 6 or np.allclose(t[a], t[b]):
            return float("nan")
        return float(wilcoxon(t[a], t[b]).pvalue)

    for key, tp, cp, title in FAMILIES:
        for met in AGREE_METRICS:
            a, c = f"{tp}__{met}", f"{cp}__{met}"
            if a in df and c in df:
                S["agreement"][f"{title} / {met}"] = {"int8_vs_fp32": ci(a), "control": ci(c), "p_wilcoxon_per_image": paired_p(a, c)}
    for m in MAPS:
        for on in ("fp32", "int8"):
            col = f"del_auc__{m}__on_{on}"
            if col in df:
                S["deletion"][f"{m}/on_{on}"] = ci(col)
    for m in ("drise_fp32", "drise_int8", "eigen_fp32", "eigen_int8"):
        for met in ("pointing", "energy_ratio"):
            S["localisation"][f"{m}/{met}"] = ci(f"{m}__{met}")

    (out / "summary.json").write_text(json.dumps(S, indent=2))
    (out / "summary.md").write_text(to_markdown(S))
    return S


def to_markdown(S: dict) -> str:
    f = lambda d: f"{d['mean']:.3f} [{d['ci_lo']:.3f}, {d['ci_hi']:.3f}]"  # noqa: E731
    cov = S["coverage"]
    L = [f"**Coverage:** {cov['images_used']} images, {cov['targets']} explained detections. "
         f"INT8 also found {cov['matched_fraction'] * 100:.0f}% of the {cov['fp32_detections']} FP32 detections above the confidence threshold.\n"]  # fmt: skip
    L += ["### Do the explanation maps agree? (higher = more similar; mean [95% CI, bootstrap over images])\n",
          "| Explainer / metric | INT8 vs FP32 | Control | INT8 / control | p (paired Wilcoxon) |",
          "|---|---|---|---|---|"]  # fmt: skip
    for k, v in S["agreement"].items():
        r = v["int8_vs_fp32"]["mean"] / v["control"]["mean"] if v["control"]["mean"] else float("nan")
        L.append(f"| {k} | {f(v['int8_vs_fp32'])} | {f(v['control'])} | {r:.2f} | {v['p_wilcoxon_per_image']:.3f} |")
    L += ["\nControls: D-RISE same masks = FP32 vs FP32 on a slightly noisy input (same masks); D-RISE different masks = FP32 vs FP32 "
          "re-explained with a new seed; EigenCAM = FP32 vs FP32 on a noisy input. A ratio near 1 means INT8 moves the map no more than the control does.\n",
          "### Deletion AUC (lower = the map better identifies what the model needs)\n",
          "| Map | evaluated on FP32 | evaluated on INT8 |", "|---|---|---|"]  # fmt: skip
    for m in MAPS:
        a, b = S["deletion"].get(f"{m}/on_fp32"), S["deletion"].get(f"{m}/on_int8")
        if a and b:
            L.append(f"| {m} | {f(a)} | {f(b)} |")
    L += ["\n### Localisation\n", "| Map | pointing game (peak inside box) | energy enrichment in box (1 = chance) |", "|---|---|---|"]
    for m in ("drise_fp32", "drise_int8", "eigen_fp32", "eigen_int8"):
        L.append(f"| {m} | {f(S['localisation'][f'{m}/pointing'])} | {f(S['localisation'][f'{m}/energy_ratio'])} |")
    sn = S["sanity"]
    L.append(f"\nSanity: explain-graph vs plain-graph max |output diff| FP32 = {sn['explain_graph_diff_fp32']:.2e}, "
             f"INT8 = {sn['explain_graph_diff_int8']:.2e}.")  # fmt: skip
    return "\n".join(L) + "\n"


def run(a) -> None:
    import pandas as pd

    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fp, i8 = OnnxDetector(a.fp32, threads=a.threads), OnnxDetector(a.int8, threads=a.threads)
    fx, ix = OnnxDetector(ensure_explain_model(a.fp32), threads=a.threads), OnnxDetector(ensure_explain_model(a.int8), threads=a.threads)
    files = sorted(p for ext in ("*.jpg", "*.png") for p in Path(a.images).glob(ext))
    rng = np.random.default_rng(a.seed)
    if len(files) > a.n_images:
        files = [files[i] for i in sorted(rng.choice(len(files), a.n_images, replace=False))]

    rows, n_fp_total, n_match_total, used = [], 0, 0, 0
    sanity = {"explain_graph_diff_fp32": 0.0, "explain_graph_diff_int8": 0.0}
    t_start = time.time()
    for idx, f in enumerate(files):
        img = cv2.imread(str(f))
        if img is None:
            continue
        blob, lb, info = fp.prepare(img)
        valid, vb, (h, w) = info.valid_mask(), info.valid, fp.size
        out_fp, out_i8 = fp.forward(blob), i8.forward(blob)
        tb, tc, ts, n_fp, n_match = _targets(out_fp, out_i8, a.conf, a.max_dets)
        n_fp_total += n_fp
        n_match_total += n_match
        if len(tc) == 0:
            continue
        used += 1
        name = f.stem

        # --- EigenCAM (image level) + sanity that the explain graphs are equivalent
        acts_f, acts_i = fx.run(blob), ix.run(blob)
        sanity["explain_graph_diff_fp32"] = max(sanity["explain_graph_diff_fp32"], float(np.abs(acts_f[0] - out_fp).max()))
        sanity["explain_graph_diff_int8"] = max(sanity["explain_graph_diff_int8"], float(np.abs(acts_i[0] - out_i8).max()))
        eig_f = eigencam(acts_f[1:], (h, w), a.eigen_levels, valid)
        eig_i = eigencam(acts_i[1:], (h, w), a.eigen_levels, valid)
        noisy = np.clip(blob + np.random.default_rng(a.seed + idx).normal(0, a.noise, blob.shape), 0, 1).astype(np.float32)
        eig_n = eigencam(fx.run(noisy)[1:], (h, w), a.eigen_levels, valid)

        # --- D-RISE (per detection). Seed A: FP32, INT8 and FP32-on-noisy-input share masks. Seed B: FP32 only.
        kw = dict(n_masks=a.n_masks, grid=a.grid, p1=a.p1, valid=valid)
        D_f = drise(fp.forward, blob, tb, tc, seed=a.seed + idx, **kw)
        D_i = drise(i8.forward, blob, tb, tc, seed=a.seed + idx, **kw)
        D_n = drise(fp.forward, noisy, tb, tc, seed=a.seed + idx, **kw)
        D_c = drise(fp.forward, blob, tb, tc, seed=a.seed + idx + 10_000, **kw)

        for k in range(len(tc)):
            box, cls = tb[k], int(tc[k])
            m = {"drise_fp32": normalise(D_f[k]), "drise_int8": normalise(D_i[k]), "drise_noisy": normalise(D_n[k]), "drise_ctrl": normalise(D_c[k]),
                 "eigen_fp32": eig_f, "eigen_int8": eig_i, "eigen_noisy": eig_n,
                 "random": (np.random.default_rng(a.seed + 7 * idx + k).random((h, w)) * valid).astype(np.float32)}  # fmt: skip
            row = {"image": name, "target": k, "cls": cls, "conf": float(ts[k]), "area": float((box[2] - box[0]) * (box[3] - box[1]))}
            for fam, x, y in (  # (column prefix, map X, map Y)
                ("drise_paired", "drise_fp32", "drise_int8"), ("drise_paired_ctrl", "drise_fp32", "drise_noisy"),
                ("drise_unpaired", "drise_ctrl", "drise_int8"), ("drise_unpaired_ctrl", "drise_ctrl", "drise_fp32"),
                ("eigen", "eigen_fp32", "eigen_int8"), ("eigen_ctrl", "eigen_fp32", "eigen_noisy"),
            ):  # fmt: skip
                for met, v in agreement(m[x], m[y], box, vb).items():
                    row[f"{fam}__{met}"] = v
            valid_area = float((vb[2] - vb[0]) * (vb[3] - vb[1]))
            for mn in ("drise_fp32", "drise_int8", "eigen_fp32", "eigen_int8"):
                for met, v in localisation(m[mn], box, valid_area).items():
                    row[f"{mn}__{met}"] = v
            if not a.no_deletion:
                for mn in MAPS:
                    for on, fwd in (("fp32", fp.forward), ("int8", i8.forward)):
                        row[f"del_auc__{mn}__on_{on}"], _ = deletion_auc(fwd, blob, m[mn], box, cls)
            rows.append(row)

            if idx < a.n_vis and k < 3:
                cv2.imwrite(str(out / "figures" / f"{name}_t{k}_{fp.class_name(cls)}.png"), _panel(lb, vb, box, m, valid))
        if idx < a.n_vis:
            cv2.imwrite(str(out / "figures" / f"{name}_eigencam.png"), _eigen_panel(lb, vb, eig_f, eig_i, eig_n))

        pd.DataFrame(rows).to_csv(out / "per_detection.csv", index=False)  # incremental: safe to interrupt
        print(f"[{idx + 1}/{len(files)}] {name}: {len(tc)} targets  ({time.time() - t_start:.0f}s elapsed)", flush=True)

    if not rows:
        raise SystemExit("no matched detections found - lower --conf or use more images")
    df = pd.DataFrame(rows)
    counts = {"images_used": used, "targets": len(df), "fp32_detections": n_fp_total, "matched_fraction": n_match_total / max(n_fp_total, 1)}
    cfg = {k: v for k, v in vars(a).items()}
    S = summarise(df, out, cfg, sanity, counts)
    print("\n" + (out / "summary.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--int8", required=True)
    ap.add_argument("--images", required=True, help="folder of images (use the VAL split)")
    ap.add_argument("--out", default="results/compare")
    ap.add_argument("--n-images", type=int, default=20)
    ap.add_argument("--max-dets", type=int, default=5, help="max targets per image")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--n-masks", type=int, default=300, help="D-RISE masks per pass (4 passes per image; more = smoother maps)")
    ap.add_argument("--grid", type=int, default=24, help="D-RISE coarse grid (cell ~ 640/grid px)")
    ap.add_argument("--p1", type=float, default=0.5)
    ap.add_argument("--eigen-levels", type=int, nargs="+", default=[0], help="0=P3(stride 8) 1=P4 2=P5")
    ap.add_argument("--noise", type=float, default=0.01, help="std of input noise for the 'FP32 + noise' controls (0-1 scale, ~2.5/255)")
    ap.add_argument("--no-deletion", action="store_true")
    ap.add_argument("--n-vis", type=int, default=4, help="save figure panels for the first N images")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
