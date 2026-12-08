from __future__ import annotations

"""Application entry point for the stop optimization and MOVES export pipeline."""

import logging
import os
import re
import numpy as np
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Tuple

import pandas as pd
from dotenv import load_dotenv

from core.emission import (
    DELTA_TIME_COL,
    build_kinematic_profile_template,
    build_rates_pack,
    export_links_csv_from_kinematic_profile,
    export_operating_mode_distribution,
    generate_kinematic_launch_profile,
    integrate_kinematic_profile_emissions_with_ghg,
    load_parameters,
)
from core.visualization import (
    build_reference_profile_comparison_metrics,
    build_global_dataframe,
    plot_absolute_by_stop_in_blocks,
    plot_elevation_reference_comparison,
    plot_elevation_profile_with_optimization,
    plot_elevation_profiles,
    plot_global_comparison,
)
from core.stop_optimizer import (
    _effective_window,
    build_stop_emissions_dataframe,
    export_stop_results_csv,
    extract_stops,
    build_stop_results_dataframe,
    load_config,
    optimize_dp_co2eq,
    refine_solution_by_global_objective,
)
from core.track_elevation import (
    CUMULATIVE_DISTANCE_COL,
    ELEVATION_COL,
    LAT_COL,
    LON_COL,
    NAME_COL,
    SMOOTHED_ELEVATION_COL,
    prepare_track_elevation,
)

try:
    import ezdxf
except ImportError:
    ezdxf = None


def ensure_directories() -> Dict[str, str]:
    """Create and return the directory structure required by the pipeline."""
    path_map = {
        "output_root_dir": "assets/output",
        "input_data_dir": "assets/input_data",
        "urban_geotiffs_dir": "assets/urban_geotiffs",
    }
    for directory_path in path_map.values():
        os.makedirs(directory_path, exist_ok=True)
    path_map["output_dir"] = path_map["output_root_dir"]
    return path_map


def _sanitize_route_name(name: str) -> str:
    normalized = re.sub(r"[^\w\-]+", "_", name.strip())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "route"


def discover_input_kmls(input_data_dir: str) -> List[str]:
    """Return all KML files stored directly under the input data directory."""
    kml_files = [
        os.path.join(input_data_dir, entry.name)
        for entry in os.scandir(input_data_dir)
        if entry.is_file() and entry.name.lower().endswith(".kml")
    ]
    return sorted(kml_files)


def discover_line_dirs(input_data_dir: str) -> List[str]:
    """Return all `line_*` directories under the input data directory."""
    line_dirs = [
        os.path.join(input_data_dir, entry.name)
        for entry in os.scandir(input_data_dir)
        if entry.is_dir() and entry.name.startswith("line_")
    ]
    return sorted(line_dirs)


def _extract_line_id(line_dir: str) -> str:
    line_name = os.path.basename(os.path.normpath(line_dir))
    parts = line_name.split("_", 1)
    return parts[1] if len(parts) == 2 and parts[1] else line_name


def _format_output_line_name(line_id: str) -> str:
    return f"line {line_id}".strip()


def _build_profile_output_dirs(profile_root_dir: str) -> Dict[str, str]:
    track_elevation_dir = os.path.join(profile_root_dir, "track_elevation")
    optimization_results_dir = os.path.join(profile_root_dir, "optimization_results")
    moves_dir = os.path.join(profile_root_dir, "moves_files")
    emission_original_dir = os.path.join(profile_root_dir, "emission_original")
    emission_opt_dir = os.path.join(profile_root_dir, "emission_opt")

    for directory_path in (
        profile_root_dir,
        track_elevation_dir,
        optimization_results_dir,
        moves_dir,
        emission_original_dir,
        emission_opt_dir,
    ):
        os.makedirs(directory_path, exist_ok=True)

    return {
        "profile_root_dir": profile_root_dir,
        "track_elevation_dir": track_elevation_dir,
        "optimization_dir": optimization_results_dir,
        "optimization_results_dir": optimization_results_dir,
        "moves_dir": moves_dir,
        "emission_original_dir": emission_original_dir,
        "emission_opt_dir": emission_opt_dir,
        "dxf_output_path": os.path.join(track_elevation_dir, "original_elevation_profile.dxf"),
        "optimized_profile_dxf_path": os.path.join(track_elevation_dir, "optimized_elevation_profile.dxf"),
        "route_optimized_kml_path": os.path.join(track_elevation_dir, "optimized_route.kml"),
    }


def resolve_line_kml_path(line_dir: str) -> str:
    """Resolve the primary KML file inside a `line_*` directory."""
    line_id = _extract_line_id(line_dir)
    candidates = [os.path.join(line_dir, f"line_{line_id}.kml")]
    for path in candidates:
        if os.path.exists(path):
            return path

    kml_files = sorted(
        os.path.join(line_dir, entry.name)
        for entry in os.scandir(line_dir)
        if entry.is_file() and entry.name.lower().endswith(".kml")
    )
    if not kml_files:
        raise FileNotFoundError(f"No KML file was found in {line_dir}.")
    return kml_files[0]


def resolve_optional_contour_csv_path(line_dir: str) -> str | None:
    """Resolve an optional contour CSV inside a `line_*` directory."""
    line_id = _extract_line_id(line_dir)
    candidates = [
        os.path.join(line_dir, f"contours_{line_id}.csv"),
        os.path.join(line_dir, "contours.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def resolve_optional_gps_csv_path(line_dir: str) -> str | None:
    """Resolve an optional GPS CSV inside a `line_*` directory."""
    line_id = _extract_line_id(line_dir)
    candidates = [
        os.path.join(line_dir, f"gps_{line_id}.csv"),
        os.path.join(line_dir, "gps.csv"),
        os.path.join(line_dir, "track_gps.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def build_route_path_map(base_path_map: Dict[str, str], kml_path: str) -> Dict[str, str]:
    """Build the output directory structure for a specific input KML file."""
    route_name = _sanitize_route_name(os.path.splitext(os.path.basename(kml_path))[0])
    route_root_dir = os.path.join(base_path_map["output_root_dir"], route_name)
    os.makedirs(route_root_dir, exist_ok=True)
    profile_paths = _build_profile_output_dirs(os.path.join(route_root_dir, "kml_emission"))

    return {
        **base_path_map,
        **profile_paths,
        "route_name": route_name,
        "profile_label": "kml_emission",
        "kml_path": kml_path,
        "gps_csv_path": None,
        "contour_csv_path": None,
        "route_root_dir": route_root_dir,
        "output_dir": profile_paths["track_elevation_dir"],
    }


def build_line_route_path_map(base_path_map: Dict[str, str], line_dir: str) -> Dict[str, str]:
    """Build the output directory structure for a `line_*` input directory."""
    line_name = os.path.basename(os.path.normpath(line_dir))
    line_id = _extract_line_id(line_dir)
    route_name = _format_output_line_name(line_id)
    route_root_dir = os.path.join(base_path_map["output_root_dir"], route_name)
    os.makedirs(route_root_dir, exist_ok=True)
    profile_paths = _build_profile_output_dirs(os.path.join(route_root_dir, "kml_emission"))

    return {
        **base_path_map,
        **profile_paths,
        "line_dir": line_dir,
        "line_name": line_name,
        "line_id": line_id,
        "route_name": route_name,
        "profile_label": "kml_emission",
        "kml_path": resolve_line_kml_path(line_dir),
        "gps_csv_path": resolve_optional_gps_csv_path(line_dir),
        "contour_csv_path": resolve_optional_contour_csv_path(line_dir),
        "route_root_dir": route_root_dir,
        "output_dir": profile_paths["track_elevation_dir"],
    }


def build_contour_emission_path_map(path_map: Dict[str, str]) -> Dict[str, str]:
    """Build the output subtree used by the contour-profile emissions pipeline."""
    route_root_dir = str(path_map["route_root_dir"])
    profile_paths = _build_profile_output_dirs(os.path.join(route_root_dir, "contour_emission"))
    return {
        **path_map,
        **profile_paths,
        "output_dir": profile_paths["track_elevation_dir"],
        "profile_label": "contour_emission",
    }


def resolve_primary_route_path_map(base_path_map: Dict[str, str]) -> Dict[str, str]:
    """Return the route path map used by single-route utilities."""
    input_dir = base_path_map["input_data_dir"]
    line_dirs = discover_line_dirs(input_dir)
    if line_dirs:
        return build_line_route_path_map(base_path_map, line_dirs[0])

    preferred_kml = os.path.join(input_dir, "line.kml")
    if os.path.exists(preferred_kml):
        return build_route_path_map(base_path_map, preferred_kml)

    kml_files = discover_input_kmls(input_dir)
    if not kml_files:
        raise FileNotFoundError(
            f"No KML files were found in {input_dir}. Add files such as line_1.kml, line_2.kml, etc."
        )
    return build_route_path_map(base_path_map, kml_files[0])


def _resolve_existing_input_path_recursive(input_dir: str, filenames: List[str]) -> str:
    """Return the first existing file from the input tree, prioritizing the `banks` subtree."""
    banks_dir = os.path.join(input_dir, "banks")
    search_roots = [banks_dir, input_dir] if os.path.isdir(banks_dir) else [input_dir]

    for root in search_roots:
        for dirpath, _, file_names in os.walk(root):
            file_map = {name.lower(): os.path.join(dirpath, name) for name in file_names}
            for filename in filenames:
                matched = file_map.get(filename.lower())
                if matched and os.path.exists(matched):
                    return matched

    raise FileNotFoundError(
        f"None of the expected input files were found in {input_dir} or its subdirectories: {filenames}"
    )


def load_moves_banks(
    input_data_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the MOVES reference tables used by the emissions model."""
    bank_i_path = os.getenv("MOVES_BANK_I") or os.getenv("MOVES_BANCO_I")
    if not bank_i_path:
        bank_i_path = _resolve_existing_input_path_recursive(
            input_data_dir,
            ["bank1_nox_thc_co.csv", "bank1_nox_thc_co.csv.csv"],
        )

    bank_ii_path = os.getenv("MOVES_BANK_II") or os.getenv("MOVES_BANCO_II")
    if not bank_ii_path:
        bank_ii_path = _resolve_existing_input_path_recursive(
            input_data_dir,
            ["bank2_energy_n2o.csv", "bank2_energy_n2o.csv.csv"],
        )

    bank_iii_path = os.getenv("MOVES_BANK_III") or os.getenv("MOVES_BANCO_III")
    if not bank_iii_path:
        bank_iii_path = _resolve_existing_input_path_recursive(
            input_data_dir,
            ["bank3_adjustment_rate.csv", "bank3_adjustment_rate.csv.csv"],
        )

    bank_iv_path = os.getenv("MOVES_BANK_IV") or os.getenv("MOVES_BANCO_IV")
    if not bank_iv_path:
        bank_iv_path = _resolve_existing_input_path_recursive(
            input_data_dir,
            ["bank4_elemental_carbon.csv", "bank4_elemental_carbon.csv.csv"],
        )

    bank_v_path = os.getenv("MOVES_BANK_V") or os.getenv("MOVES_BANCO_V")
    if not bank_v_path:
        bank_v_path = _resolve_existing_input_path_recursive(
            input_data_dir,
            ["bank5_non_elemental_carbon.csv", "bank5_non_elemental_carbon.csv.csv"],
        )

    return (
        pd.read_csv(bank_i_path),
        pd.read_csv(bank_ii_path),
        pd.read_csv(bank_iii_path),
        pd.read_csv(bank_iv_path, dtype={"sourceBinID": "string"}),
        pd.read_csv(bank_v_path, dtype={"sourceBinID": "string"}),
    )


def build_config() -> Dict[str, Any]:
    """Merge emissions and optimization settings into a single configuration mapping."""
    cfg_emissions = load_parameters(dict(os.environ))
    cfg_optimization = load_config()
    return {**cfg_emissions, **cfg_optimization}


def build_stop_kinematic_profiles(
    stop: Dict[str, Any],
    s_opt: float,
    geometry: Dict[str, Any],
    template: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build baseline and optimized launch profiles for a single stop."""
    stop_id = int(stop["id"])
    stop_name = str(stop["name"])
    s0 = float(stop["s0"])
    s1 = float(s_opt)
    b0, a0 = _effective_window(s0, geometry, cfg)
    b1, a1 = _effective_window(s1, geometry, cfg)

    df_base_profile = generate_kinematic_launch_profile(
        s_parada_2d=s0,
        geometry=geometry,
        template=template,
        cfg=cfg,
        dist_before_m=float(b0),
        dist_after_m=float(a0),
        stop_id=stop_id,
        stop_name=stop_name,
    )
    df_optimized_profile = generate_kinematic_launch_profile(
        s_parada_2d=s1,
        geometry=geometry,
        template=template,
        cfg=cfg,
        dist_before_m=float(b1),
        dist_after_m=float(a1),
        stop_id=stop_id,
        stop_name=stop_name,
    )
    return df_base_profile, df_optimized_profile


def _resolve_velocity_mph(emissions: Dict[str, Any]) -> float:
    for key in ("v_avg_mph_from_dist_time", "v_avg_mph_timeweighted"):
        value = emissions.get(key)
        if value is not None:
            return float(value)
    return float("nan")


def build_operation_data_stop_dataframe(emissions: Dict[str, Any]) -> pd.DataFrame:
    """Build the one-row operational summary exported for one stop profile."""
    row = {
        "SHO_h": float(emissions.get("SHO_h", float("nan"))),
        "Distance_m": float(emissions.get("distance_m", float("nan"))),
        "Distance_mi": float(emissions.get("distance_mi", float("nan"))),
        "Velocity_mph": _resolve_velocity_mph(emissions),
        "Energy_kJ": float(emissions.get("ENERGY_kJ", float("nan"))),
    }
    return pd.DataFrame([row])
def _resolve_plot_metric(df_stop_results: pd.DataFrame, cfg: Dict[str, Any]) -> str:
    """Return the plotting metric available in the per-distance stop results table."""
    metric = str(cfg.get("CO2EQ_KEY", "CO2eq_g")).strip()

    if df_stop_results is None:
        return metric

    preferred_metrics: List[str] = []
    if metric.endswith("_g"):
        preferred_metrics.extend(
            [
                metric.replace("_g", "_g/m"),
                metric.replace("_g", "_gpm"),
                metric,
            ]
        )
    else:
        preferred_metrics.append(metric)

    for candidate in preferred_metrics:
        if f"{candidate}_base" in df_stop_results.columns:
            return candidate

    return preferred_metrics[0] if preferred_metrics else metric



def _ordered_pollutant_keys(emissions: Dict[str, Any]) -> List[str]:
    keys = []
    for key in emissions:
        if not isinstance(key, str) or key.startswith("__") or not key.endswith("_g"):
            continue
        if key not in emissions:
            continue
        if f"{key}ph" not in emissions and f"{key}mi" not in emissions:
            continue
        keys.append(key)

    preferred_order = [
        "CH4_g",
        "CO2_g",
        "CO2eq_g",
        "CO_g",
        "NOx_g",
        "THC_g",
        "NO2_g",
        "EC_g",
        "NonECPM_g",
        "PM2.5_g",
    ]
    ranked = [key for key in preferred_order if key in keys]
    ranked.extend(sorted(key for key in keys if key not in preferred_order))
    return ranked


def build_emission_stop_dataframe(emissions: Dict[str, Any]) -> pd.DataFrame:
    """Build the pollutant table exported for one stop profile."""
    rows = []
    for key in _ordered_pollutant_keys(emissions):
        pollutant = key[:-2] if key.endswith("_g") else key
        pollutant = {
            "EC": "Carbono elementar",
            "NonECPM": "Carbono não elementar",
        }.get(pollutant, pollutant)
        rows.append(
            {
                "Pollutant": pollutant,
                "g_per_h": float(emissions.get(f"{key}ph", float("nan"))),
                "g_per_m": float(emissions.get(f"{key}pm", float("nan"))),
                "g_per_mi": float(emissions.get(f"{key}mi", float("nan"))),
                "g_window": float(emissions.get(key, float("nan"))),
            }
        )

    return pd.DataFrame(rows, columns=["Pollutant", "g_per_h", "g_per_m", "g_per_mi", "g_window"])


def _build_stop_points_dataframe(stops: List[Dict[str, Any]], geometry: Dict[str, Any], positions: List[float]) -> pd.DataFrame:
    # [1] Map discrete stop positions back to route coordinates.
    coord_fn = geometry["coord"]
    rows = []
    for stop, s in zip(stops, positions):
        lat, lon, alt = coord_fn(float(s))
        rows.append(
            {
                NAME_COL: str(stop.get("name", "")),
                "StopDistance_m": float(s),
                LAT_COL: float(lat),
                LON_COL: float(lon),
                ELEVATION_COL: float(alt),
            }
        )
    return pd.DataFrame(rows)


def export_altimetric_profile_dxf(
    df_route: pd.DataFrame,
    df_stops: pd.DataFrame,
    output_path: str,
    *,
    profile_layer: str,
    stop_layer: str,
) -> None:
    """Export the altimetric profile polyline and stop points as a DXF."""
    if ezdxf is None:
        logging.warning("Altimetric DXF export skipped because the optional dependency 'ezdxf' is not installed.")
        return
    if df_route is None or df_route.empty:
        logging.warning("Altimetric DXF export skipped because the route dataframe is empty.")
        return
    if CUMULATIVE_DISTANCE_COL not in df_route.columns:
        raise ValueError(f"Altimetric DXF export requires '{CUMULATIVE_DISTANCE_COL}'.")

    altitude_col = SMOOTHED_ELEVATION_COL if SMOOTHED_ELEVATION_COL in df_route.columns else ELEVATION_COL
    if altitude_col not in df_route.columns:
        raise ValueError(f"Altimetric DXF export requires '{SMOOTHED_ELEVATION_COL}' or '{ELEVATION_COL}'.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = ezdxf.new()
    msp = doc.modelspace()

    profile_points = [
        (float(row[CUMULATIVE_DISTANCE_COL]), float(row[altitude_col]))
        for _, row in df_route[[CUMULATIVE_DISTANCE_COL, altitude_col]].iterrows()
    ]
    if profile_points:
        msp.add_lwpolyline(profile_points, dxfattribs={"layer": profile_layer})

    if df_stops is not None and not df_stops.empty and {"StopDistance_m", ELEVATION_COL}.issubset(df_stops.columns):
        for _, row in df_stops.iterrows():
            msp.add_point((float(row["StopDistance_m"]), float(row[ELEVATION_COL])), dxfattribs={"layer": stop_layer})

    doc.saveas(output_path)


def export_optimized_route_kml(
    df_route: pd.DataFrame,
    df_stops_opt: pd.DataFrame,
    output_path: str,
    *,
    route_name: str,
) -> None:
    """Export the optimized route as a KML with route geometry and optimized stop placemarks."""
    if df_route is None or df_route.empty:
        logging.warning("Optimized route KML export skipped because the route dataframe is empty.")
        return
    if not {LON_COL, LAT_COL}.issubset(df_route.columns):
        raise ValueError(f"Optimized route KML export requires '{LON_COL}' and '{LAT_COL}' columns.")

    def _ground_coordinate(lon: float, lat: float) -> str:
        return f"{float(lon)},{float(lat)}"

    ET.register_namespace("", "http://www.opengis.net/kml/2.2")
    kml = ET.Element("{http://www.opengis.net/kml/2.2}kml")
    document = ET.SubElement(kml, "{http://www.opengis.net/kml/2.2}Document")
    ET.SubElement(document, "{http://www.opengis.net/kml/2.2}name").text = f"{route_name}_optimized"

    route_pm = ET.SubElement(document, "{http://www.opengis.net/kml/2.2}Placemark")
    ET.SubElement(route_pm, "{http://www.opengis.net/kml/2.2}name").text = "Optimized Route"
    line = ET.SubElement(route_pm, "{http://www.opengis.net/kml/2.2}LineString")
    ET.SubElement(line, "{http://www.opengis.net/kml/2.2}tessellate").text = "1"
    ET.SubElement(line, "{http://www.opengis.net/kml/2.2}altitudeMode").text = "clampToGround"

    route_coords = []
    for _, row in df_route.iterrows():
        route_coords.append(_ground_coordinate(row[LON_COL], row[LAT_COL]))
    ET.SubElement(line, "{http://www.opengis.net/kml/2.2}coordinates").text = " ".join(route_coords)

    if df_stops_opt is not None and not df_stops_opt.empty:
        for idx, row in df_stops_opt.iterrows():
            pm = ET.SubElement(document, "{http://www.opengis.net/kml/2.2}Placemark")
            stop_name = f"Stop {idx + 1}"
            ET.SubElement(pm, "{http://www.opengis.net/kml/2.2}name").text = stop_name
            point = ET.SubElement(pm, "{http://www.opengis.net/kml/2.2}Point")
            ET.SubElement(point, "{http://www.opengis.net/kml/2.2}altitudeMode").text = "clampToGround"
            ET.SubElement(point, "{http://www.opengis.net/kml/2.2}coordinates").text = (
                _ground_coordinate(row[LON_COL], row[LAT_COL])
            )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ET.ElementTree(kml).write(output_path, encoding="utf-8", xml_declaration=True)


def export_stop_moves_artifacts(
    df_kinematic_profile: pd.DataFrame,
    *,
    variant: str,
    stop_id: int,
    moves_dir: str,
    rates_pack,
    cfg: Dict[str, Any],
    emission_original_dir: str,
    emission_opt_dir: str,
    county_id: int,
    zone_id: int,
    road_type_id: int,
    hour_day_id: int,
    source_type_id: int,
    pol_process_ids: List[int],
) -> None:
    """Export MOVES-compatible artifacts and aggregate emissions for one stop variant."""
    if df_kinematic_profile is None or df_kinematic_profile.empty:
        logging.warning("Stop %s %s has no exportable kinematic profile. Skipping export.", stop_id, variant.upper())
        return

    suffix = f"{variant}_stop{stop_id + 1}"
    export_links_csv_from_kinematic_profile(
        df_perfil_cinematico_base=df_kinematic_profile,
        out_csv=f"{moves_dir}/Links_{suffix}.csv",
        stop_id_base=None,
        countyID=county_id,
        zoneID=zone_id,
        linkID_main=1,
        roadTypeID_main=road_type_id,
        linkVolume_main=1.0,
        linkDescription_main=suffix,
    )
    export_operating_mode_distribution(
        df_perfil_cinematico=df_kinematic_profile,
        out_csv=f"{moves_dir}/OperatingModeDistribution_{suffix}.csv",
        sourceTypeID=source_type_id,
        hourDayID=hour_day_id,
        linkID=1,
        polProcessIDs=pol_process_ids,
        dt_col=DELTA_TIME_COL,
        opmode_col="opModeID",
    )

    emissions = integrate_kinematic_profile_emissions_with_ghg(
        df_kinematic_profile,
        rates_pack,
        cfg=cfg,
        strict=True,
    )
    variant_dir = emission_original_dir if str(variant).lower() == "base" else emission_opt_dir
    # [2] Keep operational and pollutant summaries in separate report tables.
    build_operation_data_stop_dataframe(emissions).to_csv(
        os.path.join(variant_dir, f"operation_data_stop{stop_id + 1}.csv"),
        index=False,
    )
    build_emission_stop_dataframe(emissions).to_csv(
        os.path.join(variant_dir, f"emission_stop{stop_id + 1}.csv"),
        index=False,
    )


def export_moves_for_stops(
    *,
    stops: List[Dict[str, Any]],
    best_sol: List[float],
    geometry: Dict[str, Any],
    template: pd.DataFrame,
    rates_pack,
    cfg: Dict[str, Any],
    moves_dir: str,
    emission_original_dir: str,
    emission_opt_dir: str,
    county_id: int = 53013,
    zone_id: int = 530130,
    road_type_id: int = 5,
    hour_day_id: int = 165,
    source_type_id: int = 42,
) -> None:
    """Export MOVES input files for each baseline and optimized stop position."""
    dist_after_export = float(cfg.get("DIST_AFTER_M", 100.0))
    pol_process_ids = [101, 201, 301, 601, 9101, 11201, 11801]
    s_max = float(geometry["s_max"])

    def available_forward_window_m(s_center: float) -> float:
        return max(0.0, min(dist_after_export, s_max - float(s_center)))

    for stop, s_opt in zip(stops, best_sol):
        stop_id = int(stop["id"])
        stop_name = str(stop.get("name", f"Stop_{stop_id}"))
        positions = {
            "base": float(stop["s0"]),
            "opt": float(s_opt),
        }

        for variant, s_center in positions.items():
            forward_window_m = available_forward_window_m(s_center)
            if forward_window_m <= 1e-9:
                logging.warning(
                    "MOVES validation: skipping stop_id=%s %s (s=%.3f) because the domain does not provide any forward distance.",
                    stop_id,
                    variant.upper(),
                    s_center,
                )
                continue

            df_kinematic_profile = generate_kinematic_launch_profile(
                s_parada_2d=s_center,
                geometry=geometry,
                template=template,
                cfg=cfg,
                dist_before_m=0.0,
                dist_after_m=forward_window_m,
                stop_id=stop_id,
                stop_name=stop_name,
            )
            export_stop_moves_artifacts(
                df_kinematic_profile,
                variant=variant,
                stop_id=stop_id,
                moves_dir=moves_dir,
                rates_pack=rates_pack,
                cfg=cfg,
                emission_original_dir=emission_original_dir,
                emission_opt_dir=emission_opt_dir,
                county_id=county_id,
                zone_id=zone_id,
                road_type_id=road_type_id,
                hour_day_id=hour_day_id,
                source_type_id=source_type_id,
                pol_process_ids=pol_process_ids,
            )

    logging.info(
        "Per-stop MOVES export completed (baseline and optimized, using up to %.1f m forward and clipping to the available distance).",
        dist_after_export,
    )


def export_audit_kinematic_profiles(
    stops: List[Dict[str, Any]],
    best_sol: List[float],
    geometry: Dict[str, Any],
    template: pd.DataFrame,
    cfg: Dict[str, Any],
    optimization_dir: str,
) -> None:
    """Export concatenated baseline and optimized kinematic profiles for auditing."""
    base_profiles: List[pd.DataFrame] = []
    optimized_profiles: List[pd.DataFrame] = []

    for stop, s_opt in zip(stops, best_sol):
        df_base_profile, df_optimized_profile = build_stop_kinematic_profiles(
            stop,
            s_opt,
            geometry,
            template,
            cfg,
        )
        if df_base_profile is not None and not df_base_profile.empty:
            base_profiles.append(df_base_profile)
        if df_optimized_profile is not None and not df_optimized_profile.empty:
            optimized_profiles.append(df_optimized_profile)

    df_base_profile = pd.concat(base_profiles, ignore_index=True) if base_profiles else pd.DataFrame()
    df_optimized_profile = pd.concat(optimized_profiles, ignore_index=True) if optimized_profiles else pd.DataFrame()
    df_base_profile.to_csv(f"{optimization_dir}/kinematic_profile_base.csv", index=False)
    df_optimized_profile.to_csv(f"{optimization_dir}/kinematic_profile_optimized_dp.csv", index=False)

def export_plots(
    df_profile: pd.DataFrame,
    df_stops_opt: pd.DataFrame,
    df_stop_results_gm: pd.DataFrame,
    altitude_fn,
    cfg: Dict[str, Any],
    track_elevation_dir: str,
    optimization_results_dir: str,
    *,
    df_gps: pd.DataFrame | None = None,
    df_contours: pd.DataFrame | None = None,
) -> None:
    """Generate route profile and optimization comparison plots."""
    plot_elevation_profiles(
        df_profile,
        os.path.join(track_elevation_dir, "base_profile.svg"),
        altitude_fn=altitude_fn,
        stop_text="Stop",
        col_s=CUMULATIVE_DISTANCE_COL,
    )

    plot_elevation_profile_with_optimization(
        df_profile,
        df_stops_opt,
        output_image=os.path.join(track_elevation_dir, "optimized_profile_dp.svg"),
        col_s=CUMULATIVE_DISTANCE_COL,
        altitude_fn=altitude_fn,
        col_s_opt="StopDistance_m",
        col_alt_opt=ELEVATION_COL,
    )

    if (df_gps is not None and not df_gps.empty) or (df_contours is not None and not df_contours.empty):
        plot_elevation_reference_comparison(
            df_profile,
            os.path.join(track_elevation_dir, "reference_profile_comparison.svg"),
            altitude_fn=altitude_fn,
            df_gps=df_gps,
            df_curvas_nivel=df_contours,
            stop_text="Stop",
            col_s=CUMULATIVE_DISTANCE_COL,
        )
        df_reference_metrics = build_reference_profile_comparison_metrics(
            df_profile,
            df_gps=df_gps,
            df_curvas_nivel=df_contours,
            col_s=CUMULATIVE_DISTANCE_COL,
            col_alt_orig=ELEVATION_COL,
            col_alt_suav=SMOOTHED_ELEVATION_COL,
        )
        if not df_reference_metrics.empty:
            df_reference_metrics.to_csv(
                os.path.join(track_elevation_dir, "reference_profile_comparison_metrics.csv"),
                index=False,
            )

    metric = _resolve_plot_metric(df_stop_results_gm, cfg)
    try:
        requested_metrics = [
            "CO2eq_g/m",
            "CO2_g/m",
            "CO_g/m",
            "NOx_g/m",
            "THC_g/m",
            "CH4_g/m",
            "N2O_g/m",
            "NO2_g/m",
            "PM2.5_g/m",
        ]
        all_metrics = [
            candidate
            for candidate in requested_metrics
            if f"{candidate}_base" in df_stop_results_gm.columns
            and f"{candidate}_opt" in df_stop_results_gm.columns
        ]

        if all_metrics:
            df_global = build_global_dataframe(df_stop_results_gm, metrics=all_metrics)
            plot_global_comparison(
                df_global,
                output_png=os.path.join(
                    optimization_results_dir,
                    "global_comparison_all_gases_g_per_m.svg",
                ),
            )
            for candidate in all_metrics:
                safe_name = candidate.replace("/", "_").replace("$", "").replace(" ", "_")
                plot_absolute_by_stop_in_blocks(
                    df_stop_results_gm,
                    metric=candidate,
                    output_png=os.path.join(
                        optimization_results_dir,
                        f"absolute_by_stop_{safe_name}.svg",
                    ),
                )
    except Exception as exc:
        logging.warning("Global plots failed (non-critical): %s", exc)


def run_emissions_pipeline_for_profile(
    *,
    df_profile: pd.DataFrame,
    geometry: Dict[str, Any],
    path_map: Dict[str, str],
    cfg: Dict[str, Any],
    rates_pack,
    df_gps: pd.DataFrame | None = None,
    df_contours: pd.DataFrame | None = None,
) -> None:
    """Run optimization, reporting, and MOVES exports for one processed profile."""
    altitude_fn = geometry["altitude_fn"]
    stops = extract_stops(df_profile)
    template = build_kinematic_profile_template(cfg)
    emis_cache: Dict[Tuple[float, float, float], Dict[str, Any]] = {}
    best_sol, best_obj = optimize_dp_co2eq(
        stops=stops,
        geometry=geometry,
        template=template,
        rates_pack=rates_pack,
        cfg=cfg,
        emis_cache=emis_cache,
    )
    logging.info(
        "DP completed. OBJ=%.6f (%s, mode=%s)",
        best_obj,
        cfg.get("CO2EQ_KEY", "CO2eq_g"),
        cfg.get("OBJ_MODE", "g_per_m"),
    )

    best_sol, refined_obj = refine_solution_by_global_objective(
        stops=stops,
        sol=best_sol,
        geometry=geometry,
        template=template,
        rates_pack=rates_pack,
        cfg=cfg,
        emis_cache=emis_cache,
    )
    logging.info(
        "Post-refinement completed. Global objective=%.6f (%s, mode=%s)",
        refined_obj,
        cfg.get("CO2EQ_KEY", "CO2eq_g"),
        cfg.get("OBJ_MODE", "g_per_m"),
    )

    df_stops_original = _build_stop_points_dataframe(
    stops,
    geometry,
    [float(stop["s0"]) for stop in stops]
)

    df_stops_opt = _build_stop_points_dataframe(
        stops,
        geometry,
        best_sol
    )

    # Distância da parada original
    df_stops_opt["OriginalStopDistance_m"] = df_stops_original["StopDistance_m"]

    # Deslocamento em relação à posição original (m)
    df_stops_opt["StopShift_m"] = (
        df_stops_opt["StopDistance_m"]
        - df_stops_opt["OriginalStopDistance_m"]
    )

    df_stops_opt.to_csv(
        os.path.join(
            path_map["optimization_results_dir"],
            "optimized_stops_dp.csv"
        ),
        index=False,
    )
    export_altimetric_profile_dxf(
        df_profile,
        df_stops_opt,
        path_map["optimized_profile_dxf_path"],
        profile_layer="PROFILE_OPTIMIZED",
        stop_layer="STOPS_OPTIMIZED",
    )
    export_optimized_route_kml(
        df_profile,
        df_stops_opt,
        path_map["route_optimized_kml_path"],
        route_name=path_map["route_name"],
    )

    export_audit_kinematic_profiles(
        stops,
        best_sol,
        geometry,
        template,
        cfg,
        path_map["optimization_results_dir"],
    )

    df_stop_results = build_stop_results_dataframe(
        stops=stops,
        best_sol=best_sol,
        geometry=geometry,
        template=template,
        rates_pack=rates_pack,
        cfg=cfg,
        emis_cache=emis_cache,
    )

    df_stop_results_gm = build_stop_emissions_dataframe(
        stops=stops,
        best_sol=best_sol,
        geometry=geometry,
        template=template,
        rates_pack=rates_pack,
        cfg=cfg,
        emis_cache=emis_cache,
    )
    export_stop_results_csv(
        df_stop_results_gm,
        os.path.join(path_map["optimization_results_dir"], "stop_results_gm.csv"),
    )

    export_moves_for_stops(
        stops=stops,
        best_sol=best_sol,
        geometry=geometry,
        template=template,
        rates_pack=rates_pack,
        cfg=cfg,
        moves_dir=path_map["moves_dir"],
        emission_original_dir=path_map["emission_original_dir"],
        emission_opt_dir=path_map["emission_opt_dir"],
        county_id=53013,
        zone_id=530130,
        road_type_id=5,
        hour_day_id=165,
        source_type_id=42,
    )


    export_plots(
        df_profile,
        df_stops_opt,
        df_stop_results_gm,
        altitude_fn,
        cfg,
        path_map["track_elevation_dir"],
        path_map["optimization_results_dir"],
        df_gps=df_gps,
        df_contours=df_contours,
    )
def export_global_resume(base_output_dir: str, profile_type: str) -> None:
    rows = []

    for entry in os.scandir(base_output_dir):
        if not entry.is_dir():
            continue

        csv_path = os.path.join(
            entry.path,
            profile_type,
            "optimization_results",
            "stop_results_gm.csv",
        )

        if not os.path.exists(csv_path):
            continue

        df = pd.read_csv(csv_path)

        df.insert(0, "Line", entry.name)

        rows.append(df)

    if not rows:
        return

    df_all = pd.concat(rows, ignore_index=True)

    fixed_cols = [
        "Line",
        "StopID",
        "OriginalDistance_m",
        "OptimizedDistance_m",
        "OptimizationStatus",
    ]

    pollutant_cols = [
        c
        for c in df_all.columns
        if (
            (
                c.endswith("_base")
                or c.endswith("_opt")
                or (c.endswith("_pct") and "/mi_" in c)
            )
            and ("/m_" in c or "/mi_" in c)
        )
    ]

    keep_cols = [c for c in fixed_cols if c in df_all.columns]
    keep_cols.extend(
        [c for c in pollutant_cols if c not in keep_cols]
    )

    df_all = df_all[keep_cols]

    output_name = (
        "resume_kml.csv"
        if profile_type == "kml_emission"
        else "resume_contour.csv"
    )

    df_all.to_csv(
        os.path.join(base_output_dir, output_name),
        index=False,
    )

def run_pipeline_for_route(path_map: Dict[str, str]) -> None:
    """Run the full end-to-end optimization and reporting workflow for one route."""
    logging.info("Starting pipeline for route '%s'...", path_map["route_name"])
    contour_csv_path = path_map.get("contour_csv_path")
    gps_csv_path = path_map.get("gps_csv_path")
    track_context = prepare_track_elevation(
        kml_path=path_map["kml_path"],
        ordered_csv_path=os.path.join(path_map["track_elevation_dir"], "ordered_route.csv"),
        route_csv_path=os.path.join(path_map["track_elevation_dir"], "route_with_intermediate_points.csv"),
        geotiff_dir=path_map["urban_geotiffs_dir"],
        processed_csv_path=os.path.join(path_map["track_elevation_dir"], "processed_route.csv"),
        dxf_output_path=path_map["dxf_output_path"],
        gps_csv_path=gps_csv_path,
        gps_output_dir=path_map["track_elevation_dir"] if gps_csv_path is not None else None,
        contour_csv_path=contour_csv_path,
        contour_output_dir=path_map["track_elevation_dir"] if contour_csv_path is not None else None,
    )

    bank_i, bank_ii, bank_iii, bank_iv, bank_v = load_moves_banks(path_map["input_data_dir"])
    cfg = build_config()

    logging.info(
        "DP window (bidirectional): before=%.1f m, after=%.1f m | partial=%s | obj=%s | coarse_step=%.3f | fine_step=%.3f | two_stage=%s | alpha=%.3f | lambda=%.3f",
        float(cfg.get("DIST_BEFORE_M", 100.0)),
        float(cfg.get("DIST_AFTER_M", 100.0)),
        str(cfg.get("ALLOW_PARTIAL_WINDOW", True)),
        str(cfg.get("OBJ_MODE", "g_per_m")),
        float(cfg.get("STEP_PARADAS", 0.0)),
        float(cfg.get("STEP_PARADAS_FINE", cfg.get("STEP_PARADAS", 0.0))),
        str(cfg.get("TWO_STAGE_OPT", True)),
        float(cfg["ALPHA_LOCAL"]),
        float(cfg["LAMBDA_LOCAL"]),
    )

    rates_pack = build_rates_pack(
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
    logging.info(
        "Bank III: modelYear=%s | energy_adjustment_factor=%.6f",
        str(cfg.get("ano_fabricacao")),
        float(getattr(rates_pack, "energy_adjustment_factor", 1.0)),
    )

    run_emissions_pipeline_for_profile(
        df_profile=track_context["df_processed"],
        geometry=track_context["geometry"],
        path_map=path_map,
        cfg=cfg,
        rates_pack=rates_pack,
        df_gps=track_context.get("df_gps"),
        df_contours=track_context.get("df_contours"),
    )

    if "df_contours" in track_context and "geometry_contours" in track_context:
        contour_path_map = build_contour_emission_path_map(path_map)
        track_context["df_contours"].to_csv(
            os.path.join(contour_path_map["track_elevation_dir"], "processed_route.csv"),
            index=False,
        )
        run_emissions_pipeline_for_profile(
            df_profile=track_context["df_contours"],
            geometry=track_context["geometry_contours"],
            path_map=contour_path_map,
            cfg=cfg,
            rates_pack=rates_pack,
        )

    logging.info(
        "Pipeline completed for route '%s'. Outputs saved to %s",
        path_map["route_name"],
        path_map.get("route_root_dir", path_map["output_dir"]),
    )


def main() -> None:
    """Run the full end-to-end optimization and reporting workflow."""
    load_dotenv()
    base_path_map = ensure_directories()
    line_dirs = discover_line_dirs(base_path_map["input_data_dir"])
    failures: List[Tuple[str, str]] = []
    total_routes = 0
    if line_dirs:
        total_routes = len(line_dirs)
        logging.info("Found %d line(s) in %s", len(line_dirs), base_path_map["input_data_dir"])
        for index, line_dir in enumerate(line_dirs, start=1):
            route_path_map = build_line_route_path_map(base_path_map, line_dir)
            logging.info(
                "Processing line %d/%d: %s",
                index,
                len(line_dirs),
                os.path.basename(line_dir),
            )
            try:
                run_pipeline_for_route(route_path_map)
            except Exception as exc:
                logging.exception("Line '%s' failed.", route_path_map.get("line_name", route_path_map["route_name"]))
                failures.append((route_path_map.get("line_name", route_path_map["route_name"]), str(exc)))
    else:
        kml_files = discover_input_kmls(base_path_map["input_data_dir"])
        if not kml_files:
            raise FileNotFoundError(
                f"No line directories or KML files were found in {base_path_map['input_data_dir']}. "
                "Add directories such as line_1, line_2, etc., or KML files directly in the input folder."
            )

        total_routes = len(kml_files)
        logging.info("Found %d KML file(s) in %s", len(kml_files), base_path_map["input_data_dir"])
        for index, kml_path in enumerate(kml_files, start=1):
            route_path_map = build_route_path_map(base_path_map, kml_path)
            logging.info(
                "Processing route %d/%d: %s",
                index,
                len(kml_files),
                os.path.basename(kml_path),
            )
            try:
                run_pipeline_for_route(route_path_map)
            except Exception as exc:
                logging.exception("Route '%s' failed.", route_path_map["route_name"])
                failures.append((route_path_map["route_name"], str(exc)))

    if failures:
        failure_summary = ", ".join(f"{route_name}: {error}" for route_name, error in failures)
        raise RuntimeError(f"{len(failures)} route(s) failed during processing: {failure_summary}")

    export_global_resume(base_path_map["output_root_dir"], "kml_emission")
    export_global_resume(base_path_map["output_root_dir"], "contour_emission")

    logging.info(
        "Algorithm finished successfully. %d route(s)/line(s) processed. Outputs available in %s",
        total_routes,
        base_path_map["output_dir"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
