"""Summarise the agreement of every computed table with the values printed in the paper's figure tables."""

from __future__ import annotations

import pandas as pd

from src.panels import RESULTS_DIR

# (file, computed column, paper column, half-width of the paper's rounding)
TABLES = [
    ("exp2_depth_vs_paper", "computed", "paper", 0.005, "Figure 1: market depth"),
    ("exp3_uncertainty_vs_paper", "computed", "paper", 0.005, "Figure 2: residual uncertainty"),
    ("exp4_intensity_vs_paper", "computed", "paper", 0.005, "Figure 3: trading intensity"),
    ("exp5_fig4_vs_paper", "computed", "paper", 0.0005, "Figure 4: cumulative profit"),
    ("exp5_fig5_vs_paper", "computed", "paper", 0.005, "Figure 5: terminal profit"),
    ("exp6_dense_vs_paper", "E_A_central", "E_A_paper", 0.005, "Figure 6: relative elasticity E_A"),
]


def classify(frame: pd.DataFrame, computed: str, paper: str, half: float) -> pd.Series:
    """Entry-wise verdict: reproduced (within rounding or 10%), partially (within 50%), else not reproduced."""
    diff = (frame[computed] - frame[paper]).abs()
    rel = diff / frame[paper].abs().clip(lower=1e-12)
    out = pd.Series("not reproduced", index=frame.index)
    out[(rel <= 0.5) | (diff <= 2 * half)] = "partially reproduced"
    out[(rel <= 0.1) | (diff <= half + 1e-9)] = "reproduced"
    return out


def main() -> None:
    """Write results/comparison_summary.csv with entry counts per verdict for every table."""
    rows = []
    for name, comp, pap, half, label in TABLES:
        frame = pd.read_csv(RESULTS_DIR / f"{name}.csv").dropna(subset=[pap])
        verdict = classify(frame, comp, pap, half)
        diff = (frame[comp] - frame[pap]).abs()
        row = {"table": label, "entries": len(frame), "max_abs_diff": diff.max(), "mean_abs_diff": diff.mean()}
        row.update({k: int((verdict == k).sum()) for k in ["reproduced", "partially reproduced", "not reproduced"]})
        if "t" in frame:
            at1 = frame["t"] == 1.0
            row["not_reproduced_at_t1"] = int(((verdict == "not reproduced") & at1).sum())
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "comparison_summary.csv", index=False)
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
