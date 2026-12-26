"""Generate 300-DPI 4-Panel Publication Dashboard for BW-MTSC-PRISM (26 Official UEA Datasets)."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uea_data import RESULTS_DIR

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def build_dashboard() -> pathlib.Path:
    summ = json.loads((RESULTS_DIR / "mtsc_prism_summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Local Head-to-Head Mean Accuracy & Macro-F1 (All 26 UEA)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    local_order = sorted(
        summ["local_aggregates"].keys(),
        key=lambda k: summ["local_aggregates"][k]["mean_acc"],
        reverse=True,
    )
    y_pos = np.arange(len(local_order))
    accs = [summ["local_aggregates"][k]["mean_acc"] * 100.0 for k in local_order]
    f1s = [summ["local_aggregates"][k]["mean_macro_f1"] * 100.0 for k in local_order]
    ranks = [summ["local_aggregates"][k]["avg_rank_acc"] for k in local_order]

    h = 0.36
    bars_acc = ax.barh(y_pos - h / 2, accs, height=h, color=["#0f766e" if k == "BW-MTSC-PRISM" else "#3b82f6" for k in local_order], label="Mean Accuracy (%)")
    bars_f1 = ax.barh(y_pos + h / 2, f1s, height=h, color=["#14b8a6" if k == "BW-MTSC-PRISM" else "#93c5fd" for k in local_order], label="Mean Macro-F1 (%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{k}\n(Rank {r:.2f})" for k, r in zip(local_order, ranks)])
    ax.invert_yaxis()
    ax.set_xlabel("26-Dataset Official UEA Score (%)")
    fr = summ["friedman_test"]
    ax.set_title(f"(A) Local Head-to-Head (26 UEA, Friedman p = {fr['accuracy_p']:.2e})")
    ax.set_xlim(0, max(accs) + 15.0)
    for b, val in zip(bars_acc, accs):
        ax.text(val + 0.8, b.get_y() + b.get_height() / 2, f"{val:.2f}%", va="center", ha="left", fontsize=7.5, fontweight="bold")
    for b, val in zip(bars_f1, f1s):
        ax.text(val + 0.8, b.get_y() + b.get_height() / 2, f"{val:.2f}%", va="center", ha="left", fontsize=7.2, color="#334155")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: BW-MTSC-PRISM vs Verbatim Official Published UEA SOTA (26/26)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    pub_comp = summ["published_sota_comparison"]
    full26_models = [k for k, v in pub_comp.items() if v["shared_datasets"] == 26]
    entries = [("BW-MTSC-PRISM (Ours)", summ["local_aggregates"]["BW-MTSC-PRISM"]["mean_acc"] * 100.0, True)]
    for pm in full26_models:
        entries.append((pm.replace("_", " "), pub_comp[pm]["default_split_comparison"]["mean_b"] * 100.0, False))
    entries.sort(key=lambda x: x[1], reverse=True)

    yp = np.arange(len(entries))
    vals = [e[1] for e in entries]
    cols = ["#0f766e" if e[2] else "#64748b" for e in entries]
    bars = ax.barh(yp, vals, height=0.62, color=cols)
    ax.set_yticks(yp)
    ax.set_yticklabels([e[0] for e in entries])
    ax.invert_yaxis()
    ax.set_xlabel("Official Default Train/Test Split Mean Accuracy across All 26 UEA (%)")
    ax.set_title("(B) vs Verbatim Published UEA SOTA (tsml-eval Official 26/26)")
    ax.set_xlim(50.0, max(vals) + 6.5)
    for b, val, is_ours in zip(bars, vals, [e[2] for e in entries]):
        ax.text(
            val + 0.35, b.get_y() + b.get_height() / 2, f"{val:.2f}%",
            va="center", ha="left", fontsize=7.5,
            fontweight="bold" if is_ours else "normal",
            color="#0f766e" if is_ours else "#1e293b",
        )
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    # ------------------------------------------------------------------
    # Panel C: Per-Dataset Delta Accuracy (BW-MTSC-PRISM minus MiniROCKET-Ridge)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    per_ds = summ["per_dataset"]
    ds_deltas = []
    for nm, rec in per_ds.items():
        d = (rec["models"]["BW-MTSC-PRISM"]["accuracy"] - rec["models"]["MiniROCKET-Ridge"]["accuracy"]) * 100.0
        ds_deltas.append((nm, d))
    ds_deltas.sort(key=lambda x: x[1], reverse=True)

    yd = np.arange(len(ds_deltas))
    dv = [x[1] for x in ds_deltas]
    d_cols = ["#0f766e" if v > 0.05 else ("#dc2626" if v < -0.05 else "#94a3b8") for v in dv]
    ax.barh(yd, dv, height=0.72, color=d_cols)
    ax.axvline(0.0, color="#0f172a", linewidth=0.9)
    ax.set_yticks(yd)
    ax.set_yticklabels([x[0] for x in ds_deltas], fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy Gain: BW-MTSC-PRISM minus MiniROCKET-Ridge (pp)")
    w_mr = summ["wilcoxon_vs_local"]["MiniROCKET-Ridge"]["accuracy"]
    ax.set_title(
        f"(C) Per-Dataset Gain vs MiniROCKET-Ridge ({w_mr['wins']}W-{w_mr['ties']}T-{w_mr['losses']}L, p={w_mr['p_value']:.2e})"
    )
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    # ------------------------------------------------------------------
    # Panel D: Controlled 26-Dataset Ablations + Learned Simplex View Weights
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    abls = summ["ablations_26"]
    abl_names = list(abls.keys())
    abl_drops = [abls[k]["vs_full_acc"]["mean_delta"] * 100.0 for k in abl_names]
    abl_p = [abls[k]["vs_full_acc"]["p_value"] for k in abl_names]
    abl_wtl = [
        f"{abls[k]['vs_full_acc']['wins']}W-{abls[k]['vs_full_acc']['ties']}T-{abls[k]['vs_full_acc']['losses']}L"
        for k in abl_names
    ]
    order_a = np.argsort(abl_drops)[::-1]
    abl_names = [abl_names[i] for i in order_a]
    abl_drops = [abl_drops[i] for i in order_a]
    abl_p = [abl_p[i] for i in order_a]
    abl_wtl = [abl_wtl[i] for i in order_a]

    ya = np.arange(len(abl_names))
    a_cols = ["#b91c1c" if v > 0 else "#2563eb" for v in abl_drops]
    bars_a = ax.barh(ya, abl_drops, height=0.58, color=a_cols)
    ax.axvline(0.0, color="#0f172a", linewidth=0.9)
    ax.set_yticks(ya)
    ax.set_yticklabels([k.replace("Abl_No", "No ") for k in abl_names])
    ax.invert_yaxis()
    ax.set_xlabel("Full PRISM minus Ablated Accuracy (pp; >0 = Component Helps)")
    ax.set_title("(D) Controlled 26-Dataset Component Ablation Study")
    lo_x = min(-0.6, min(abl_drops) - 0.6)
    hi_x = max(abl_drops) + max(2.2, 0.45 * max(abs(x) for x in abl_drops))
    ax.set_xlim(lo_x, hi_x)
    for b, val, pv, wtl in zip(bars_a, abl_drops, abl_p, abl_wtl):
        xpos = max(val, 0.0) + 0.12
        ax.text(
            xpos, b.get_y() + b.get_height() / 2,
            f"{val:+.2f} pp ({wtl}, p={pv:.2e})",
            va="center", ha="left", fontsize=7.2, color="#0f172a",
        )
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    # Add compact mean simplex weight box at bottom-right of Panel D
    mw = summ["mean_prism_simplex_weights"]
    w_lines = ["Mean Simplex Weights (26 UEA):"] + [f"  {k}: {v*100:.1f}%" for k, v in sorted(mw.items(), key=lambda kv: -kv[1])]
    ax.text(
        0.98, 0.04, "\n".join(w_lines),
        transform=ax.transAxes, va="bottom", ha="right",
        fontsize=7.0, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
    )

    fig.suptitle(
        "BW-MTSC-PRISM: Log-Euclidean SPD Riemannian + Multi-View Dilated Conv + Hydra + Spectral Coherence (26 Official UEA Benchmarks)",
        fontsize=11.5, fontweight="bold", y=0.985, color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = RESULTS_DIR / "mtsc_prism_dashboard.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved dashboard: {out_path} ({out_path.stat().st_size} bytes)")
    return out_path


if __name__ == "__main__":
    build_dashboard()
