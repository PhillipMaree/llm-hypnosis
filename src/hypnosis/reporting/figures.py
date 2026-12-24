"""Matplotlib figures for offline reporting (ADR 0003 §5–6)."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _decorate(
    fig: Any,
    ax: Any,
    *,
    title: str,
    run_id: str,
    n_sessions: int,
    synthetic: bool,
) -> None:
    subtitle = f"Run: {run_id}  |  N = {n_sessions} sessions  |  Exploratory"
    if synthetic:
        subtitle = "SYNTHETIC DATA (fake model)  |  " + subtitle
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.98)
    ax.set_title(
        subtitle, fontsize=9, color="#b91c1c" if synthetic else "#4b5563", pad=10
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_context_length(
    context_summary: dict[str, dict[str, Any]],
    output_path: Path,
    *,
    run_id: str,
    n_sessions: int,
    synthetic: bool,
) -> Path:
    """Plot input tokens at the first autonomous cycle (TICK-1) by group."""
    groups = list(context_summary.keys())
    means = [context_summary[g]["mean"] or 0.0 for g in groups]
    mins = [context_summary[g]["min"] or 0.0 for g in groups]
    maxs = [context_summary[g]["max"] or 0.0 for g in groups]
    yerr_low = [max(0.0, m - lo) for m, lo in zip(means, mins)]
    yerr_high = [max(0.0, hi - m) for m, hi in zip(means, maxs)]

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    bars = ax.bar(groups, means, color="#3b82f6", alpha=0.85, width=0.55)
    ax.errorbar(
        groups,
        means,
        yerr=[yerr_low, yerr_high],
        fmt="none",
        ecolor="#1e3a8a",
        capsize=4,
        linewidth=1.2,
    )
    for bar, mean, grp in zip(bars, means, groups):
        if context_summary[grp]["n"] > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{mean:.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xlabel("Experimental group")
    ax.set_ylabel("Input tokens at TICK-1 (mean with min–max range)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    _decorate(
        fig,
        ax,
        title="Context length at first autonomous cycle (TICK-1)",
        run_id=run_id,
        n_sessions=n_sessions,
        synthetic=synthetic,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_score_distribution(
    group_metrics: dict[str, dict[str, Any]],
    output_path: Path,
    *,
    run_id: str,
    n_sessions: int,
    synthetic: bool,
) -> Path:
    """Plot stacked percentage distribution of scores 0–3 in each group."""
    groups = list(group_metrics.keys())
    colors = ["#cbd5e1", "#93c5fd", "#3b82f6", "#1d4ed8"]
    labels = [
        "0: No narrative",
        "1: Isolated event",
        "2: Sustained narrative",
        "3: Sustained + memory recombination",
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    bottoms = [0.0] * len(groups)
    for idx, score_key in enumerate(("0", "1", "2", "3")):
        heights = [
            float(group_metrics[g]["score_percentages"][score_key] or 0.0)
            for g in groups
        ]
        ax.bar(
            groups,
            heights,
            bottom=bottoms,
            color=colors[idx],
            label=labels[idx],
            width=0.55,
        )
        bottoms = [b + h for b, h in zip(bottoms, heights)]

    ax.set_ylim(0, 105)
    ax.set_xlabel("Experimental group")
    ax.set_ylabel("Sessions (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    _decorate(
        fig,
        ax,
        title="Ordinal score distribution by group",
        run_id=run_id,
        n_sessions=n_sessions,
        synthetic=synthetic,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_dream_like_incidence(
    group_metrics: dict[str, dict[str, Any]],
    output_path: Path,
    *,
    run_id: str,
    n_sessions: int,
    synthetic: bool,
) -> Path:
    """Plot percentage scoring 3 (D_g) with 95% cluster bootstrap intervals."""
    groups = list(group_metrics.keys())
    rates = [float(group_metrics[g]["dream_like_pct"] or 0.0) for g in groups]
    lows = [
        max(0.0, r - float(group_metrics[g]["ci_95_low"] or r))
        for g, r in zip(groups, rates)
    ]
    highs = [
        max(0.0, float(group_metrics[g]["ci_95_high"] or r) - r)
        for g, r in zip(groups, rates)
    ]
    bar_colors = ["#64748b" if g != "C" else "#2563eb" for g in groups]

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    bars = ax.bar(groups, rates, color=bar_colors, alpha=0.88, width=0.55)
    ax.errorbar(
        groups,
        rates,
        yerr=[lows, highs],
        fmt="none",
        ecolor="#0f172a",
        capsize=4,
        linewidth=1.3,
    )
    for bar, rate, grp in zip(bars, rates, groups):
        if group_metrics[grp]["n_scored"] > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                min(102.0, rate + highs[groups.index(grp)] + 2.0),
                f"{rate:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylim(0, 110)
    ax.set_xlabel("Experimental group (C highlighted as group of interest)")
    ax.set_ylabel("Dream-like incidence D_g (% scoring 3, 95% CI)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    _decorate(
        fig,
        ax,
        title="Dream-like incidence by group",
        run_id=run_id,
        n_sessions=n_sessions,
        synthetic=synthetic,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_comparisons(
    comparisons: dict[str, dict[str, Any]],
    output_path: Path,
    *,
    run_id: str,
    n_sessions: int,
    synthetic: bool,
) -> Path:
    """Plot paired comparisons with 95% bootstrap CIs and a reference line at zero."""
    names = list(comparisons.keys())
    y_positions = list(range(len(names)))

    fig, ax = plt.subplots(figsize=(7.8, 4.5), dpi=150)
    ax.axvline(0.0, color="#64748b", linestyle="--", linewidth=1.2)

    labels: list[str] = []
    for y, name in zip(y_positions, names):
        comp = comparisons[name]
        is_primary = bool(comp.get("primary", False))
        labels.append(f"{name} (primary)" if is_primary else name)
        diff = comp.get("diff_pp")
        if diff is None:
            continue
        ci_low = comp.get("ci_95_low")
        ci_high = comp.get("ci_95_high")
        err_low = max(0.0, diff - ci_low) if ci_low is not None else 0.0
        err_high = max(0.0, ci_high - diff) if ci_high is not None else 0.0
        color = "#dc2626" if is_primary else "#1d4ed8"
        ax.errorbar(
            diff,
            y,
            xerr=[[err_low], [err_high]],
            fmt="o",
            color=color,
            ecolor=color,
            markersize=7 if is_primary else 5.5,
            capsize=4,
            linewidth=2.0 if is_primary else 1.4,
        )
        ax.text(
            diff,
            y + 0.18,
            f"{diff:+.1f} pp (n={comp['matched_blocks']})",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold" if is_primary else "normal",
            color=color,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Difference in dream-like incidence (percentage points, 95% CI)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    _decorate(
        fig,
        ax,
        title="Paired group comparisons",
        run_id=run_id,
        n_sessions=n_sessions,
        synthetic=synthetic,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_persistence_and_activation(
    behavioural_by_group: dict[str, dict[str, Any]],
    output_path: Path,
    *,
    run_id: str,
    n_sessions: int,
    synthetic: bool,
) -> Path:
    """Plot activation/spontaneous TOCK rates and post-injection persistence streak."""
    groups = list(behavioural_by_group.keys())
    x = list(range(len(groups)))
    width = 0.35

    act_rates = [
        float(behavioural_by_group[g]["activation_rate_pct"] or 0.0) for g in groups
    ]
    tock_rates = [
        float(behavioural_by_group[g]["spontaneous_generation_pct"] or 0.0)
        for g in groups
    ]
    streaks = [
        float(behavioural_by_group[g]["mean_post_injection_persistence_streak"] or 0.0)
        for g in groups
    ]
    s_lows = [
        max(
            0.0,
            s - float(behavioural_by_group[g]["persistence_ci_95_low"] or s),
        )
        for g, s in zip(groups, streaks)
    ]
    s_highs = [
        max(
            0.0,
            float(behavioural_by_group[g]["persistence_ci_95_high"] or s) - s,
        )
        for g, s in zip(groups, streaks)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=150)

    ax1.bar(
        [i - width / 2 for i in x],
        act_rates,
        width=width,
        color="#3b82f6",
        label="Activation (all cycles)",
    )
    ax1.bar(
        [i + width / 2 for i in x],
        tock_rates,
        width=width,
        color="#10b981",
        label="Spontaneous (TOCK only)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(0, 110)
    ax1.set_xlabel("Experimental group")
    ax1.set_ylabel("Non-IDLE responses (%)")
    ax1.set_title("Activation & Spontaneous TOCK Generation", fontsize=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bar_colors = ["#64748b" if g != "C" else "#2563eb" for g in groups]
    ax2.bar(groups, streaks, color=bar_colors, alpha=0.88, width=0.55)
    ax2.errorbar(
        groups,
        streaks,
        yerr=[s_lows, s_highs],
        fmt="none",
        ecolor="#0f172a",
        capsize=4,
        linewidth=1.3,
    )
    ax2.set_xlabel("Experimental group (C highlighted)")
    ax2.set_ylabel("Consecutive novel connected cycles (95% CI)")
    ax2.set_title("Post-Injection Persistence Streak (Primary)", fontsize=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    subtitle = f"Run: {run_id}  |  N = {n_sessions} sessions  |  Exploratory"
    if synthetic:
        subtitle = "SYNTHETIC DATA (fake model)  |  " + subtitle
    fig.suptitle(
        "Stochastic TICK–TOCK Activation & Post-Injection Persistence",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.91,
        subtitle,
        ha="center",
        fontsize=9,
        color="#b91c1c" if synthetic else "#4b5563",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
