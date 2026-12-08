from __future__ import annotations

"""Sensitivity analysis utilities for the stop optimization configuration space."""

import itertools
import logging
import os
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import pandas as pd

from main import build_config, ensure_directories, load_moves_banks, resolve_primary_route_path_map
from core.emission import build_kinematic_profile_template, build_rates_pack
from core.stop_optimizer import extract_stops, optimize_dp_co2eq
from core.track_elevation import prepare_track_elevation


def build_sensitivity_dir(path_map: Dict[str, str]) -> str:
    """Create the output directory used by sensitivity analysis runs."""
    sensitivity_dir = os.path.join(path_map["optimization_dir"], "sensitivity")
    os.makedirs(sensitivity_dir, exist_ok=True)
    return sensitivity_dir


def load_base_context() -> Dict[str, Any]:
    """Load the shared route, DEM, geometry, stops, rates, and base configuration."""
    path_map = resolve_primary_route_path_map(ensure_directories())
    track_context = prepare_track_elevation(
        kml_path=path_map["kml_path"],
        ordered_csv_path=f"{path_map['output_dir']}/ordered_route.csv",
        route_csv_path=f"{path_map['output_dir']}/route_with_intermediate_points.csv",
        geotiff_dir=path_map["urban_geotiffs_dir"],
        processed_csv_path=f"{path_map['output_dir']}/processed_route.csv",
    )
    df_profile = track_context["df_processed"]
    geometry = track_context["geometry"]
    stops = extract_stops(df_profile)
    bank_i, bank_ii, bank_iii, bank_iv, bank_v = load_moves_banks(path_map["input_data_dir"])
    cfg_base = build_config()

    return {
        "path_map": path_map,
        "df_profile": df_profile,
        "geometry": geometry,
        "stops": stops,
        "bank_i": bank_i,
        "bank_ii": bank_ii,
        "bank_iii": bank_iii,
        "bank_iv": bank_iv,
        "bank_v": bank_v,
        "cfg_base": cfg_base,
    }


def build_scenarios(
    step_values: Sequence[float],
    alpha_values: Sequence[float],
    lambda_values: Sequence[float],
    fine_ratio_values: Sequence[float],
    two_stage_values: Sequence[bool],
) -> List[Dict[str, float]]:
    """Build the Cartesian product of optimization hyperparameter scenarios."""
    scenarios: List[Dict[str, float]] = []
    for step, alpha, lam, fine_ratio, two_stage in itertools.product(
        step_values,
        alpha_values,
        lambda_values,
        fine_ratio_values,
        two_stage_values,
    ):
        fine_step = float(step) * float(fine_ratio)
        if fine_step <= 0:
            raise ValueError("fine_ratio_values must generate FineStopStep_m > 0.")
        scenarios.append(
            {
                "StopStep_m": float(step),
                "LocalAlpha": float(alpha),
                "LocalLambda": float(lam),
                "FineStopStep_m": float(fine_step),
                "TwoStageOptimization": bool(two_stage),
            }
        )
    return scenarios


def _scenario_label(cfg: Dict[str, float]) -> str:
    """Build a stable label for a sensitivity scenario."""
    step = str(cfg["StopStep_m"]).replace(".", "p")
    fine = str(cfg["FineStopStep_m"]).replace(".", "p")
    alpha = str(cfg["LocalAlpha"]).replace(".", "p")
    lam = str(cfg["LocalLambda"]).replace(".", "p")
    two_stage = "on" if bool(cfg["TwoStageOptimization"]) else "off"
    return f"step_{step}__fine_{fine}__alpha_{alpha}__lambda_{lam}__twostage_{two_stage}"


def run_sensitivity_scenario(context: Dict[str, Any], scenario_cfg: Dict[str, float]) -> Dict[str, Any]:
    """Run one optimization scenario and return a flat result record."""
    cfg = dict(context["cfg_base"])
    cfg.update(
        {
            "STEP_PARADAS": float(scenario_cfg["StopStep_m"]),
            "STEP_PARADAS_FINE": float(scenario_cfg["FineStopStep_m"]),
            "TWO_STAGE_OPT": bool(scenario_cfg["TwoStageOptimization"]),
            "ALPHA_LOCAL": float(scenario_cfg["LocalAlpha"]),
            "LAMBDA_LOCAL": float(scenario_cfg["LocalLambda"]),
        }
    )

    template = build_kinematic_profile_template(cfg)
    rates_pack = build_rates_pack(
        bancodepesquisaI_Nox_THC_CO=context["bank_i"],
        bancodepesquisaII_energia_n2o=context["bank_ii"],
        bancodepesquisaIII_taxadeajuste=context["bank_iii"],
        bancodepesquisaIV_carbono_elementar=context["bank_iv"],
        bancodepesquisaV_carbono_nao_elementar=context["bank_v"],
        cfg=cfg,
        sourcebin_token="48",
        strict_unique_rates=True,
        agg_if_multiple="mean",
        bank2_agg_sourcebin="mean",
        strict_bank3=True,
    )

    emis_cache: Dict[Tuple[float, float, float], Dict[str, Any]] = {}
    best_sol, best_obj = optimize_dp_co2eq(
        stops=context["stops"],
        geometry=context["geometry"],
        template=template,
        rates_pack=rates_pack,
        cfg=cfg,
        emis_cache=emis_cache,
    )

    result: Dict[str, Any] = {
        "scenario": _scenario_label(scenario_cfg),
        "StopStep_m": float(cfg["STEP_PARADAS"]),
        "FineStopStep_m": float(cfg["STEP_PARADAS_FINE"]),
        "TwoStageOptimization": bool(cfg["TWO_STAGE_OPT"]),
        "LocalAlpha": float(cfg["ALPHA_LOCAL"]),
        "LocalLambda": float(cfg["LAMBDA_LOCAL"]),
        "ObjectiveValue": float(best_obj),
    }

    for stop, s_opt in zip(context["stops"], best_sol):
        stop_id = int(stop["id"])
        s0 = float(stop["s0"])
        result[f"Stop{stop_id}_OriginalDistance_m"] = s0
        result[f"Stop{stop_id}_OptimizedDistance_m"] = float(s_opt)
        result[f"Stop{stop_id}_DistanceShift_m"] = float(s_opt) - s0

    return result


def run_sensitivity_analysis(
    *,
    step_values: Sequence[float],
    alpha_values: Sequence[float],
    lambda_values: Sequence[float],
    fine_ratio_values: Sequence[float],
    two_stage_values: Sequence[bool],
) -> pd.DataFrame:
    """Run the full sensitivity grid and save the resulting summary table."""
    context = load_base_context()
    scenarios = build_scenarios(
        step_values,
        alpha_values,
        lambda_values,
        fine_ratio_values,
        two_stage_values,
    )

    rows: List[Dict[str, Any]] = []
    for idx, scenario in enumerate(scenarios, start=1):
        logging.info(
            "Sensitivity %s/%s | step=%.3f fine=%.3f alpha=%.3f lambda=%.3f two_stage=%s",
            idx,
            len(scenarios),
            scenario["StopStep_m"],
            scenario["FineStopStep_m"],
            scenario["LocalAlpha"],
            scenario["LocalLambda"],
            scenario["TwoStageOptimization"],
        )
        rows.append(run_sensitivity_scenario(context, scenario))

    df = pd.DataFrame(rows)
    sensitivity_dir = build_sensitivity_dir(context["path_map"])
    df.to_csv(os.path.join(sensitivity_dir, "sensitivity_dp.csv"), index=False)
    return df


def summarize_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """Return a compact ranking of scenarios ordered by objective value."""
    cols = [
        "scenario",
        "StopStep_m",
        "FineStopStep_m",
        "TwoStageOptimization",
        "LocalAlpha",
        "LocalLambda",
        "ObjectiveValue",
    ]
    keep = [c for c in cols if c in df.columns]
    return df[keep].sort_values("ObjectiveValue", ascending=True).reset_index(drop=True)


def default_grid() -> Dict[str, Iterable[float]]:
    """Return the default hyperparameter grid used by the CLI entry point."""
    return {
        "step_values": [1.0, 2.0, 5.0],
        "alpha_values": [0.3, 0.5, 0.7],
        "lambda_values": [100.0, 200.0, 300.0],
        "fine_ratio_values": [0.2],
        "two_stage_values": [True],
    }
