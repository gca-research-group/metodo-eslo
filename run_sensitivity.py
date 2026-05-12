from __future__ import annotations

"""Command-line entry point for the optimization sensitivity analysis."""

import logging

from dotenv import load_dotenv

from core.sensitivity_analysis import default_grid, run_sensitivity_analysis, summarize_sensitivity


def main() -> None:
    """Run the default sensitivity grid and print a ranked summary."""
    load_dotenv()
    grid = default_grid()
    df = run_sensitivity_analysis(**grid)
    summary = summarize_sensitivity(df)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
