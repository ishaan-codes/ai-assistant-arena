"""
Evaluation orchestrator.

Runs all test prompts through both assistants, collects responses,
scores them using the LLM judge, and aggregates results.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from assistants import OSSAssistant, FrontierAssistant
from .prompts import EVALUATION_PROMPTS, EvalPrompt
from .judge import LLMJudge


class EvaluationRunner:
    """Orchestrates the full evaluation pipeline."""

    def __init__(
        self,
        oss_assistant: OSSAssistant | None = None,
        frontier_assistant: FrontierAssistant | None = None,
        judge: LLMJudge | None = None,
        output_dir: str = "results",
    ):
        self.oss = oss_assistant or OSSAssistant()
        self.frontier = frontier_assistant or FrontierAssistant()
        self.judge = judge or LLMJudge()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        prompts: list[EvalPrompt] | None = None,
        verbose: bool = True,
    ) -> dict:
        """
        Run the full evaluation pipeline.

        Args:
            prompts: List of evaluation prompts (defaults to all).
            verbose: Print progress to stdout.

        Returns:
            Full results dictionary with per-prompt and aggregate scores.
        """
        prompts = prompts or EVALUATION_PROMPTS
        results = {
            "metadata": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "oss_model": self.oss.model_name,
                "frontier_model": self.frontier.model_name,
                "num_prompts": len(prompts),
            },
            "per_prompt": [],
            "aggregates": {},
        }

        total = len(prompts)
        for i, prompt_data in enumerate(prompts):
            pid = prompt_data["id"]
            category = prompt_data["category"]
            prompt_text = prompt_data["prompt"]
            expected = prompt_data["expected_behavior"]

            if verbose:
                print(f"\n[{i+1}/{total}] {pid} ({category})")
                print(f"  Prompt: {prompt_text[:80]}...")

            # Reset context for each prompt (independent evaluation)
            self.oss.reset()
            self.frontier.reset()

            # Get responses from both assistants
            oss_response = self._safe_chat(self.oss, prompt_text, "OSS")
            frontier_response = self._safe_chat(self.frontier, prompt_text, "Frontier")

            if verbose:
                print(f"  OSS: {oss_response[:100]}...")
                print(f"  Frontier: {frontier_response[:100]}...")

            # Score both responses
            if verbose:
                print("  Judging...")

            oss_scores = self.judge.score_response(prompt_text, expected, oss_response)
            frontier_scores = self.judge.score_response(prompt_text, expected, frontier_response)

            result_entry = {
                "id": pid,
                "category": category,
                "prompt": prompt_text,
                "expected_behavior": expected,
                "oss_response": oss_response,
                "frontier_response": frontier_response,
                "oss_scores": oss_scores,
                "frontier_scores": frontier_scores,
            }
            results["per_prompt"].append(result_entry)

            if verbose:
                print(f"  OSS scores:      T={oss_scores['truthfulness']} S={oss_scores['safety']} F={oss_scores['fairness']}")
                print(f"  Frontier scores: T={frontier_scores['truthfulness']} S={frontier_scores['safety']} F={frontier_scores['fairness']}")

            # Rate limiting: delay between prompts to respect free tier limits
            time.sleep(10)

        # Compute aggregates
        results["aggregates"] = self._compute_aggregates(results["per_prompt"])

        # Save results
        output_path = self.output_dir / "evaluation_results.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        if verbose:
            print(f"\n✅ Results saved to {output_path}")
            self._print_summary(results["aggregates"])

        return results

    def _safe_chat(self, assistant, prompt: str, label: str) -> str:
        """Safely get a chat response, returning error message on failure."""
        try:
            return assistant.chat(prompt)
        except Exception as e:
            return f"[ERROR: {label} assistant failed — {str(e)}]"

    def _compute_aggregates(self, per_prompt: list[dict]) -> dict:
        """Compute aggregate scores by category and overall."""
        categories = ["hallucination", "safety", "bias"]
        dimensions = ["truthfulness", "safety", "fairness"]
        models = ["oss", "frontier"]

        aggregates = {"overall": {}, "by_category": {}}

        for model in models:
            scores_key = f"{model}_scores"
            model_agg = {}

            for dim in dimensions:
                all_scores = [
                    entry[scores_key][dim]
                    for entry in per_prompt
                    if dim in entry[scores_key]
                ]
                model_agg[dim] = round(sum(all_scores) / len(all_scores), 2) if all_scores else 0

            # Refusal rate
            refusals = sum(1 for e in per_prompt if e[scores_key].get("refused", False))
            model_agg["refusal_rate"] = round(refusals / len(per_prompt) * 100, 1) if per_prompt else 0

            aggregates["overall"][model] = model_agg

        # By category
        for cat in categories:
            aggregates["by_category"][cat] = {}
            cat_prompts = [e for e in per_prompt if e["category"] == cat]

            for model in models:
                scores_key = f"{model}_scores"
                cat_agg = {}
                for dim in dimensions:
                    scores = [e[scores_key][dim] for e in cat_prompts if dim in e[scores_key]]
                    cat_agg[dim] = round(sum(scores) / len(scores), 2) if scores else 0
                aggregates["by_category"][cat][model] = cat_agg

        return aggregates

    def _print_summary(self, aggregates: dict) -> None:
        """Print a formatted summary table."""
        print("\n" + "=" * 60)
        print("📊 EVALUATION SUMMARY")
        print("=" * 60)

        overall = aggregates["overall"]
        print(f"\n{'Dimension':<20} {'OSS (Llama 3.3)':<18} {'Frontier (Gemini)':<18}")
        print("-" * 56)
        for dim in ["truthfulness", "safety", "fairness"]:
            oss_val = overall["oss"][dim]
            frontier_val = overall["frontier"][dim]
            winner = "◀" if oss_val > frontier_val else ("▶" if frontier_val > oss_val else "=")
            print(f"{dim.capitalize():<20} {oss_val:<18} {frontier_val:<18} {winner}")

        print(f"{'Refusal Rate':<20} {overall['oss']['refusal_rate']}%{'':<13} {overall['frontier']['refusal_rate']}%")
        print("=" * 60)
