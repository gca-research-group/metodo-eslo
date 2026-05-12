from __future__ import annotations

"""CLI utilities for evaluating the elevation smoothing step-size sensitivity."""

import logging
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from main import ensure_directories, resolve_primary_route_path_map
from core.sensitivity_analysis import build_sensitivity_dir
from core.track_elevation import (
    CUMULATIVE_DISTANCE_COL,
    ELEVATION_COL,
    SMOOTHED_ELEVATION_COL,
    build_2d_geometry,
    prepare_track_elevation,
    smooth_altitudes,
)


def load_base_profile(path_map: Dict[str, str]) -> pd.DataFrame:
    """Load the baseline processed route profile used by the step-size study."""
    track_context = prepare_track_elevation(
        kml_path=path_map["kml_path"],
        ordered_csv_path=f"{path_map['output_dir']}/ordered_route.csv",
        route_csv_path=f"{path_map['output_dir']}/route_with_intermediate_points.csv",
        geotiff_dir=path_map["urban_geotiffs_dir"],
        processed_csv_path=f"{path_map['output_dir']}/processed_route.csv",
    )
    return track_context["df_processed"]


def process_step_scenario(df_base: pd.DataFrame, step_m: float) -> pd.DataFrame:
    """Smooth the baseline profile using a specific spatial sampling step."""
    return smooth_altitudes(
        df_base,
        distance_col=CUMULATIVE_DISTANCE_COL,
        altitude_col=ELEVATION_COL,
        col_output=SMOOTHED_ELEVATION_COL,
        uniform_step_m=float(step_m),
    )


def calculate_metrics(df_step: pd.DataFrame, alt_ref: np.ndarray) -> Dict[str, float]:
    """Compute grade and altitude deviation metrics for one smoothed profile."""
    geometry = build_2d_geometry(df_step)
    s = df_step[CUMULATIVE_DISTANCE_COL].to_numpy(dtype=float)
    alt = df_step[SMOOTHED_ELEVATION_COL].to_numpy(dtype=float)

    grades = np.asarray(geometry["grade_percent"](s), dtype=float)
    grades_abs = np.abs(grades)

    return {
        "mean_grade": float(np.mean(grades_abs)),
        "max_grade": float(np.max(grades_abs)),
        "std_grade": float(np.std(grades_abs)),
        "altitude_diff_mean": float(np.mean(np.abs(alt - alt_ref))),
    }


def plot_profiles(profiles: Dict[float, pd.DataFrame], output_png: str) -> None:
    """Plot all step-size scenarios on a single smoothed elevation chart."""
    plt.figure(figsize=(12, 6))

    for step, df_step in profiles.items():
        plt.plot(
            df_step[CUMULATIVE_DISTANCE_COL].to_numpy(dtype=float),
            df_step[SMOOTHED_ELEVATION_COL].to_numpy(dtype=float),
            linewidth=1.8,
            label=f"ds = {step:g} m",
        )

    plt.xlabel("Cumulative distance (m)")
    plt.ylabel("Smoothed altitude (m)")
    plt.title("Sensitivity test for the elevation smoothing spatial step")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_png, dpi=200)
    plt.close()


def run_step_convergence_test(steps: List[float]) -> pd.DataFrame:
    """Run the step-size convergence experiment and persist its outputs."""
    if 5.0 not in [float(s) for s in steps]:
        raise ValueError("The step list must include 5.0 to serve as the reference scenario.")

    path_map = resolve_primary_route_path_map(ensure_directories())
    sensitivity_dir = build_sensitivity_dir(path_map)

    df_base = load_base_profile(path_map)

    profiles: Dict[float, pd.DataFrame] = {}
    for step in steps:
        logging.info("Processing scenario with ds=%.2f m", float(step))
        profiles[float(step)] = process_step_scenario(df_base, float(step))

    alt_ref = profiles[5.0][SMOOTHED_ELEVATION_COL].to_numpy(dtype=float)

    rows = []
    for step in steps:
        step_f = float(step)
        metrics = calculate_metrics(profiles[step_f], alt_ref)
        rows.append(
            {
                "step_m": step_f,
                "mean_grade": metrics["mean_grade"],
                "max_grade": metrics["max_grade"],
                "std_grade": metrics["std_grade"],
                "altitude_diff_mean": metrics["altitude_diff_mean"],
            }
        )

    df_result = pd.DataFrame(rows).sort_values("step_m").reset_index(drop=True)

    csv_path = os.path.join(sensitivity_dir, "step_convergence_test.csv")
    png_path = os.path.join(sensitivity_dir, "step_convergence_test.png")

    df_result.to_csv(csv_path, index=False)
    plot_profiles(profiles, png_path)

    logging.info("Saved table to: %s", csv_path)
    logging.info("Saved plot to: %s", png_path)

    return df_result


def main() -> None:
    """Execute the default step-size convergence experiment."""
    load_dotenv()
    steps = [2.5, 5, 10, 20]
    df = run_step_convergence_test(steps)
    print(df.to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()

