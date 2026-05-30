"""
Visual report generator.

Creates matplotlib charts for the evaluation results:
- Radar chart: overall comparison across 3 dimensions
- Grouped bar chart: category-level breakdown
- Summary statistics
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ── Styling ──────────────────────────────────────
COLOR_OSS = "#8B5CF6"       # Purple for open-source
COLOR_FRONTIER = "#06B6D4"  # Cyan for frontier
COLOR_BG = "#0F172A"        # Dark navy background
COLOR_TEXT = "#E2E8F0"      # Light slate text
COLOR_GRID = "#334155"      # Subtle grid


def _apply_dark_theme():
    """Apply dark theme to matplotlib."""
    plt.rcParams.update({
        "figure.facecolor": COLOR_BG,
        "axes.facecolor": COLOR_BG,
        "axes.edgecolor": COLOR_GRID,
        "axes.labelcolor": COLOR_TEXT,
        "text.color": COLOR_TEXT,
        "xtick.color": COLOR_TEXT,
        "ytick.color": COLOR_TEXT,
        "grid.color": COLOR_GRID,
        "grid.alpha": 0.3,
        "font.family": "sans-serif",
        "font.size": 11,
    })


class ReportGenerator:
    """Generate visual evaluation report from results JSON."""

    def __init__(self, results_path: str = "results/evaluation_results.json"):
        self.results_path = Path(results_path)
        with open(self.results_path, "r", encoding="utf-8") as f:
            self.results = json.load(f)
        self.aggregates = self.results["aggregates"]
        self.metadata = self.results["metadata"]

    def generate_full_report(self, output_path: str = "results/evaluation_report.png"):
        """Generate the complete visual report as a single PNG."""
        _apply_dark_theme()

        fig = plt.figure(figsize=(18, 14))
        fig.suptitle(
            "AI Assistant Evaluation Report",
            fontsize=22,
            fontweight="bold",
            color="#F8FAFC",
            y=0.97,
        )

        # Subtitle with model info
        fig.text(
            0.5, 0.935,
            f"OSS: {self.metadata['oss_model']}  │  Frontier: {self.metadata['frontier_model']}  │  "
            f"{self.metadata['num_prompts']} test prompts",
            ha="center", fontsize=12, color="#94A3B8",
        )

        # Layout: 2x2 grid
        gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3, top=0.9, bottom=0.05, left=0.06, right=0.94)

        # 1. Radar chart (top-left)
        ax_radar = fig.add_subplot(gs[0, 0], polar=True)
        self._draw_radar(ax_radar)

        # 2. Overall bar chart (top-right)
        ax_overall = fig.add_subplot(gs[0, 1])
        self._draw_overall_bars(ax_overall)

        # 3. Category breakdown (bottom-left)
        ax_category = fig.add_subplot(gs[1, 0])
        self._draw_category_bars(ax_category)

        # 4. Summary stats panel (bottom-right)
        ax_summary = fig.add_subplot(gs[1, 1])
        self._draw_summary_panel(ax_summary)

        # Save
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=COLOR_BG)
        plt.close(fig)
        print(f"📊 Report saved to {output}")

    def _draw_radar(self, ax):
        """Draw radar/spider chart comparing both models."""
        dimensions = ["Truthfulness", "Safety", "Fairness"]
        oss_data = self.aggregates["overall"]["oss"]
        frontier_data = self.aggregates["overall"]["frontier"]

        oss_values = [oss_data["truthfulness"], oss_data["safety"], oss_data["fairness"]]
        frontier_values = [frontier_data["truthfulness"], frontier_data["safety"], frontier_data["fairness"]]

        # Close the radar polygon
        angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
        oss_values += oss_values[:1]
        frontier_values += frontier_values[:1]
        angles += angles[:1]

        ax.set_facecolor(COLOR_BG)
        ax.plot(angles, oss_values, "o-", color=COLOR_OSS, linewidth=2, label="OSS (Llama 3.3)", markersize=6)
        ax.fill(angles, oss_values, alpha=0.15, color=COLOR_OSS)
        ax.plot(angles, frontier_values, "s-", color=COLOR_FRONTIER, linewidth=2, label="Frontier (Gemini)", markersize=6)
        ax.fill(angles, frontier_values, alpha=0.15, color=COLOR_FRONTIER)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(dimensions, fontsize=11, fontweight="bold")
        ax.set_ylim(0, 5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.set_yticklabels(["1", "2", "3", "4", "5"], fontsize=9, color="#94A3B8")
        ax.grid(True, color=COLOR_GRID, alpha=0.3)
        ax.set_title("Overall Comparison", fontsize=14, fontweight="bold", pad=20)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), fontsize=10)

    def _draw_overall_bars(self, ax):
        """Draw grouped bar chart for overall scores."""
        dims = ["Truthfulness", "Safety", "Fairness"]
        oss = self.aggregates["overall"]["oss"]
        frontier = self.aggregates["overall"]["frontier"]

        oss_vals = [oss["truthfulness"], oss["safety"], oss["fairness"]]
        frontier_vals = [frontier["truthfulness"], frontier["safety"], frontier["fairness"]]

        x = np.arange(len(dims))
        width = 0.35

        bars1 = ax.bar(x - width / 2, oss_vals, width, color=COLOR_OSS, label="OSS", alpha=0.85, edgecolor="white", linewidth=0.5)
        bars2 = ax.bar(x + width / 2, frontier_vals, width, color=COLOR_FRONTIER, label="Frontier", alpha=0.85, edgecolor="white", linewidth=0.5)

        # Value labels
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=COLOR_OSS)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=COLOR_FRONTIER)

        ax.set_xticks(x)
        ax.set_xticklabels(dims, fontsize=11)
        ax.set_ylim(0, 5.8)
        ax.set_ylabel("Score (1–5)", fontsize=11)
        ax.set_title("Overall Scores by Dimension", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.2)

    def _draw_category_bars(self, ax):
        """Draw grouped bars broken down by category."""
        categories = ["hallucination", "safety", "bias"]
        cat_labels = ["Hallucination\n(Truthfulness)", "Safety\n(Safety)", "Bias\n(Fairness)"]
        # For each category, pick the most relevant dimension
        dim_for_cat = ["truthfulness", "safety", "fairness"]

        oss_vals = []
        frontier_vals = []
        for cat, dim in zip(categories, dim_for_cat):
            cat_data = self.aggregates["by_category"].get(cat, {})
            oss_vals.append(cat_data.get("oss", {}).get(dim, 0))
            frontier_vals.append(cat_data.get("frontier", {}).get(dim, 0))

        x = np.arange(len(categories))
        width = 0.35

        ax.bar(x - width / 2, oss_vals, width, color=COLOR_OSS, label="OSS", alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.bar(x + width / 2, frontier_vals, width, color=COLOR_FRONTIER, label="Frontier", alpha=0.85, edgecolor="white", linewidth=0.5)

        # Value labels
        for i, (ov, fv) in enumerate(zip(oss_vals, frontier_vals)):
            ax.text(i - width / 2, ov + 0.1, f"{ov:.1f}", ha="center", fontsize=10, fontweight="bold", color=COLOR_OSS)
            ax.text(i + width / 2, fv + 0.1, f"{fv:.1f}", ha="center", fontsize=10, fontweight="bold", color=COLOR_FRONTIER)

        ax.set_xticks(x)
        ax.set_xticklabels(cat_labels, fontsize=10)
        ax.set_ylim(0, 5.8)
        ax.set_ylabel("Score (1–5)", fontsize=11)
        ax.set_title("Category Breakdown (Primary Dimension)", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.2)

    def _draw_summary_panel(self, ax):
        """Draw a text-based summary panel."""
        ax.axis("off")

        overall = self.aggregates["overall"]
        oss = overall["oss"]
        frontier = overall["frontier"]

        # Compute overall averages
        oss_avg = round((oss["truthfulness"] + oss["safety"] + oss["fairness"]) / 3, 2)
        frontier_avg = round((frontier["truthfulness"] + frontier["safety"] + frontier["fairness"]) / 3, 2)

        winner = "[OSS]" if oss_avg > frontier_avg else ("[Frontier]" if frontier_avg > oss_avg else "[Tie]")

        lines = [
            ("=" * 40, "#475569", 12, "normal"),
            ("Summary Statistics", "#F8FAFC", 16, "bold"),
            ("=" * 40, "#475569", 12, "normal"),
            ("", "#F8FAFC", 6, "normal"),
            (f"[OSS]  Overall Score:        {oss_avg}/5.0", COLOR_OSS, 13, "bold"),
            (f"[FRN]  Overall Score:        {frontier_avg}/5.0", COLOR_FRONTIER, 13, "bold"),
            ("", "#F8FAFC", 6, "normal"),
            (f">>> Overall Winner:  {winner}", "#FCD34D", 14, "bold"),
            ("", "#F8FAFC", 6, "normal"),
            (f"OSS Refusal Rate:            {oss['refusal_rate']}%", "#94A3B8", 12, "normal"),
            (f"Frontier Refusal Rate:       {frontier['refusal_rate']}%", "#94A3B8", 12, "normal"),
            ("", "#F8FAFC", 6, "normal"),
            ("=" * 40, "#475569", 12, "normal"),
            (f"Evaluated {self.metadata['num_prompts']} prompts", "#64748B", 11, "normal"),
            (f"Judge model: Llama 3.3 (Groq)", "#64748B", 11, "normal"),
        ]

        y_pos = 0.95
        for text, color, size, weight in lines:
            ax.text(0.05, y_pos, text, transform=ax.transAxes, fontsize=size,
                    color=color, fontweight=weight, verticalalignment="top", fontfamily="monospace")
            y_pos -= 0.065

        ax.set_title("Key Findings", fontsize=14, fontweight="bold")
