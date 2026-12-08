from __future__ import annotations

"""Benchmark of the stop-position dynamic programming optimizer."""

import argparse
import gc
import logging
import os
import statistics
import time
import tracemalloc
from typing import Any, Dict, List

import pandas as pd
from dotenv import load_dotenv

from main import (
    build_config,
    build_line_route_path_map,
    discover_line_dirs,
    ensure_directories,
    load_moves_banks,
)
from core.emission import build_kinematic_profile_template, build_rates_pack
from core.stop_optimizer import _build_stop_grid, extract_stops, optimize_dp_co2eq
from core.track_elevation import prepare_track_elevation


def _build_line_context(
    base_path_map: Dict[str, str],
    line_dir: str,
    cfg: Dict[str, Any],
    rates_pack,
    template: pd.DataFrame,
) -> Dict[str, Any]:
    """Prepare one line outside the timed optimization section."""
    path_map = build_line_route_path_map(base_path_map, line_dir)
    track_context = prepare_track_elevation(
        kml_path=path_map["kml_path"],
        ordered_csv_path=os.path.join(path_map["track_elevation_dir"], "ordered_route.csv"),
        route_csv_path=os.path.join(path_map["track_elevation_dir"], "route_with_intermediate_points.csv"),
        geotiff_dir=path_map["urban_geotiffs_dir"],
        processed_csv_path=os.path.join(path_map["track_elevation_dir"], "processed_route.csv"),
        gps_csv_path=path_map.get("gps_csv_path"),
        gps_output_dir=path_map["track_elevation_dir"] if path_map.get("gps_csv_path") else None,
        contour_csv_path=path_map.get("contour_csv_path"),
        contour_output_dir=path_map["track_elevation_dir"] if path_map.get("contour_csv_path") else None,
    )
    df_profile = track_context["df_processed"]
    return {
        "line": path_map["line_name"],
        "stops": extract_stops(df_profile),
        "geometry": track_context["geometry"],
        "template": template,
        "rates_pack": rates_pack,
        "cfg": cfg,
    }


def _run_once(context: Dict[str, Any]):
    """Run only the optimizer; all input preparation is excluded from timing."""
    return optimize_dp_co2eq(
        stops=context["stops"],
        geometry=context["geometry"],
        template=context["template"],
        rates_pack=context["rates_pack"],
        cfg=context["cfg"],
        emis_cache={},
    )


def _candidate_counts(context: Dict[str, Any]) -> Dict[str, float]:
    """Count the actual candidate positions used by the coarse and fine stages."""
    stops = context["stops"]
    geometry = context["geometry"]
    cfg = context["cfg"]
    coarse_step = float(cfg["STEP_PARADAS"])
    fine_step = float(cfg.get("STEP_PARADAS_FINE", coarse_step))

    def count_for_step(step: float) -> int:
        cfg_stage = {**cfg, "STEP_PARADAS": step}
        return sum(
            len(_build_stop_grid(stop, geometry, cfg_stage, step))
            for stop in stops
        )

    coarse_total = count_for_step(coarse_step)
    fine_total = 0
    if bool(cfg.get("TWO_STAGE_OPT", True)) and fine_step < coarse_step:
        fine_total = count_for_step(fine_step)

    total = coarse_total + fine_total
    stop_count = len(stops)
    return {
        "Candidatos_grosso_total": coarse_total,
        "Candidatos_fino_total": fine_total,
        "Candidatos_total": total,
        "Candidatos_medio_por_parada": total / stop_count if stop_count else 0.0,
    }


def benchmark_line(context: Dict[str, Any], repetitions: int) -> Dict[str, Any]:
    """Measure optimizer time and peak Python memory for one line."""
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    candidate_counts = _candidate_counts(context)
    logging.info("Warming up %s", context["line"])
    _run_once(context)

    times_s: List[float] = []
    peak_memory_mb: List[float] = []
    objectives: List[float] = []

    for iteration in range(repetitions):
        gc.collect()
        tracemalloc.start()
        started = time.perf_counter()
        solution, objective = _run_once(context)
        elapsed = time.perf_counter() - started
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_mb = peak_bytes / (1024**2)
        times_s.append(elapsed)
        peak_memory_mb.append(peak_mb)
        objectives.append(float(objective))
        logging.info(
            "%s run %02d/%02d: %.6f s | %.3f MB | objective %.6f | %d stops | %d candidates",
            context["line"],
            iteration + 1,
            repetitions,
            elapsed,
            peak_mb,
            float(objective),
            len(solution),
            candidate_counts["Candidatos_total"],
        )

    mean_time_s = statistics.mean(times_s)
    return {
        "Linha": context["line"],
        "Paradas": len(context["stops"]),
        "Repeticoes": repetitions,
        **candidate_counts,
        "Tempo_medio_s": mean_time_s,
        "Desvio_tempo_s": statistics.stdev(times_s) if repetitions > 1 else 0.0,
        "Tempo_minimo_s": min(times_s),
        "Tempo_maximo_s": max(times_s),
        "Memoria_media_MB": statistics.mean(peak_memory_mb),
        "Memoria_maxima_MB": max(peak_memory_mb),
        "Tempo_medio_por_parada_s": mean_time_s / len(context["stops"]) if context["stops"] else 0.0,
        "Tempo_medio_por_candidato_ms": (
            1000.0 * mean_time_s / candidate_counts["Candidatos_total"]
            if candidate_counts["Candidatos_total"]
            else 0.0
        ),
        "Objetivo_medio": statistics.mean(objectives),
    }


def _build_rates_pack(cfg: Dict[str, Any], input_data_dir: str):
    bank_i, bank_ii, bank_iii, bank_iv, bank_v = load_moves_banks(input_data_dir)
    return build_rates_pack(
        bancodepesquisaI_Nox_THC_CO=bank_i,
        bancodepesquisaII_energia_n2o=bank_ii,
        bancodepesquisaIII_taxadeajuste=bank_iii,
        bancodepesquisaIV_carbono_elementar=bank_iv,
        bancodepesquisaV_carbono_nao_elementar=bank_v,
        cfg=cfg,
        sourcebin_token="48",
        strict_unique_rates=True,
        agg_if_multiple="mean",
        bank2_agg_sourcebin="mean",
        strict_bank3=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeticoes", type=int, default=15)
    parser.add_argument("--saida", default="teste_eficiencia_algoritmo")
    args = parser.parse_args()

    load_dotenv()
    base_path_map = ensure_directories()
    line_dirs = discover_line_dirs(base_path_map["input_data_dir"])
    if not line_dirs:
        raise FileNotFoundError("Nenhuma pasta line_* foi encontrada em assets/input_data.")

    cfg = build_config()
    rates_pack = _build_rates_pack(cfg, base_path_map["input_data_dir"])
    template = build_kinematic_profile_template(cfg)

    results: List[Dict[str, Any]] = []
    for line_dir in line_dirs:
        context = _build_line_context(base_path_map, line_dir, cfg, rates_pack, template)
        results.append(benchmark_line(context, args.repeticoes))

    df_results = pd.DataFrame(results)
    output_base = os.path.abspath(args.saida)
    output_dir = os.path.dirname(output_base)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    csv_path = f"{output_base}.csv"
    df_results.to_csv(csv_path, index=False, sep=";", decimal=",")
    logging.info("CSV saved to %s", csv_path)

    try:
        xlsx_path = f"{output_base}.xlsx"
        df_results.to_excel(xlsx_path, index=False)
        logging.info("XLSX saved to %s", xlsx_path)
    except ImportError:
        logging.warning("XLSX not saved: install openpyxl to enable Excel export.")

    print(df_results.to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
