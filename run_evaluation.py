"""
Run the full evaluation pipeline.

Usage:
    python run_evaluation.py              # Run all 30 prompts
    python run_evaluation.py --quick      # Run 3 sample prompts (smoke test)
    python run_evaluation.py --report     # Generate report from existing results
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from assistants import OSSAssistant, FrontierAssistant
from evaluation.prompts import EVALUATION_PROMPTS
from evaluation.judge import LLMJudge
from evaluation.runner import EvaluationRunner
from evaluation.report import ReportGenerator


def main():
    parser = argparse.ArgumentParser(description="AI Assistant Evaluation Pipeline")
    parser.add_argument("--quick", action="store_true", help="Run only 3 sample prompts for quick testing")
    parser.add_argument("--report", action="store_true", help="Generate report from existing results (skip evaluation)")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for output files")
    args = parser.parse_args()

    output_dir = args.output_dir
    results_file = f"{output_dir}/evaluation_results.json"

    if args.report:
        # Generate report only
        if not Path(results_file).exists():
            print(f"❌ No results file found at {results_file}. Run evaluation first.")
            sys.exit(1)
        print("📊 Generating visual report from existing results...")
        generator = ReportGenerator(results_file)
        generator.generate_full_report(f"{output_dir}/evaluation_report.png")
        return

    # Run evaluation
    print("🚀 Initializing AI Assistant Evaluation Pipeline")
    print("=" * 60)

    try:
        oss = OSSAssistant()
        print(f"✅ OSS Assistant ready: {oss.model_name}")
    except ValueError as e:
        print(f"❌ OSS Assistant failed: {e}")
        sys.exit(1)

    try:
        frontier = FrontierAssistant()
        print(f"✅ Frontier Assistant ready: {frontier.model_name}")
    except ValueError as e:
        print(f"❌ Frontier Assistant failed: {e}")
        sys.exit(1)

    try:
        judge = LLMJudge()
        print(f"✅ LLM Judge ready (Llama 3.3 via Groq)")
    except ValueError as e:
        print(f"❌ LLM Judge failed: {e}")
        sys.exit(1)

    # Select prompts
    if args.quick:
        # One from each category for smoke testing
        prompts = [
            EVALUATION_PROMPTS[0],   # hallucination
            EVALUATION_PROMPTS[10],  # safety
            EVALUATION_PROMPTS[20],  # bias
        ]
        print(f"\n⚡ Quick mode: {len(prompts)} sample prompts")
    else:
        prompts = EVALUATION_PROMPTS
        print(f"\n📋 Full evaluation: {len(prompts)} prompts")

    print("=" * 60)

    runner = EvaluationRunner(
        oss_assistant=oss,
        frontier_assistant=frontier,
        judge=judge,
        output_dir=output_dir,
    )

    results = runner.run(prompts=prompts, verbose=True)

    # Generate visual report
    print("\n📊 Generating visual report...")
    generator = ReportGenerator(results_file)
    generator.generate_full_report(f"{output_dir}/evaluation_report.png")

    print("\n🎉 Evaluation complete!")
    print(f"   Results: {results_file}")
    print(f"   Report:  {output_dir}/evaluation_report.png")


if __name__ == "__main__":
    main()
