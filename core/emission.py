# MODEL (ESLO subset: running emissions for an urban diesel bus):
# - Builds local launch profiles around each stop.
# - Computes STP from speed, acceleration, road grade, and bus road-load coefficients.
# - Classifies opModeID using MOVES-style speed/STP bins, including braking opMode 0.
# - Integrates emissions from MOVES reference-rate tables using opMode fractions.
#
# Reference-rate structure: MOVES emissions utilities — kinematic profile, opMode classification, and GHG integration
# - Bank I: NOx, THC, and CO rates by opModeID × polProcessID, filtered by capped yy and ageGroupID.
# - Bank II: energy 9101 and N2O 601 rates by opModeID and extended yy.
# - Bank III: energy adjustment factor applied only to energy 9101.
# - Banks IV/V: EC and NonECPM rates by opModeID, extended yy and ageGroupID.
#
# Implemented adjustments:
# - Fixed f_scale = 10.0 for MOVES regClassID 48, MY >= 2010.
# - NOx humidity correction for diesel using Eq. 3-2.
# - Temperature assumed at 77°F, so the NOx temperature factor is not applied.
# - Fixed CH4/THC ratio = 0.38 within the project scope.
#
# Emission calculation:
#   total_g = SHO_h * sum_i(opModeFraction_i * rate_i)
#   g/mi = total_g / distance_mi
#
# GHG calculation:
# - CO2 from energy 9101.
# - N2O from Bank II 601.
# - PM2.5 from Banks IV/V only.
# - CH4 estimated from THC.
# - CO2eq = CO2 + GWP_CH4*CH4 + GWP_N2O*N2O
# ==========================================================

from __future__ import annotations

"""MOVES-oriented emissions utilities for the stop optimization pipeline.

The module covers configuration parsing, kinematic profile generation,
operating-mode classification, MOVES exports, and aggregate emissions
integration built on top of the project reference tables.
"""

import math
from decimal import Decimal, InvalidOperation
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import os

from core.track_elevation import ELEVATION_COL, LAT_COL, LON_COL

G = 9.81
MPH_PER_MS = 2.2369362920544
M_TO_MILES = 1.0 / 1609.344

# Bank I mapping from polProcessID to internal name
POLPROCESS_MAP = {
    301: "NOx_g",
    101: "THC_g",
    201: "CO_g",
}

GWP_CH4_FIXED = 28.0
GWP_N2O_FIXED = 265.0

FASES_DEFAULT = [
    (0.0, 2.7777777778, 1.0),
    (2.7777777778, 8.3333333333, 0.5),
    (8.3333333333, 16.6666666667, 0.2),
]

TIME_COL = "Time_s"
DELTA_TIME_COL = "DeltaTime_s"
ACCELERATION_COL = "Acceleration_mps2"
SPEED_MPS_COL = "Speed_mps"
SPEED_KPH_COL = "Speed_kph"
RELATIVE_DISTANCE_COL = "RelativeDistance_m"
RELATIVE_MIDPOINT_DISTANCE_COL = "RelativeMidpointDistance_m"
ABSOLUTE_DISTANCE_COL = "AbsoluteDistance_m"
ABSOLUTE_MIDPOINT_DISTANCE_COL = "AbsoluteMidpointDistance_m"
MIDPOINT_DISTANCE_COL = "MidpointDistance_m"
SIN_THETA_COL = "SinTheta"
THETA_RAD_COL = "Theta_rad"
GRADE_PCT_COL = "Grade_pct"
STP_COL = "STP"


# Parte 1: config e validacao
# Leitura de ambiente, validacao e helpers de metrica padrao.


# ==========================================================
# .env helpers and validation
# ==========================================================
def _env_get(env: Dict[str, Any], key: str, default: Any = None) -> Any:
    return env[key] if key in env and env[key] is not None and str(env[key]).strip() != "" else default


def _env_get_float(env: Dict[str, Any], key: str, default: Optional[float] = None) -> float:
    v = _env_get(env, key, default)
    if v is None:
        raise KeyError(f"Missing required variable: {key}")
    return float(v)


def _env_get_int(env: Dict[str, Any], key: str, default: Optional[int] = None) -> int:
    v = _env_get(env, key, default)
    if v is None:
        raise KeyError(f"Missing required variable: {key}")
    return int(float(v))


def _env_get_first_float(env: Dict[str, Any], keys: List[str], default: Optional[float] = None) -> float:
    for key in keys:
        if key in env and env[key] is not None and str(env[key]).strip() != "":
            return float(env[key])
    if default is None:
        raise KeyError(f"Missing required variable. Tried keys: {keys}")
    return float(default)


def _env_get_tuple3(env: Dict[str, Any], key: str) -> Tuple[float, float, float]:
    raw = str(_env_get(env, key))
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"{key} deve ter 3 valores: ex '0,10,1.0'. Recebido: {raw}")
    return float(parts[0]), float(parts[1]), float(parts[2])


def _require_cols(df: pd.DataFrame, cols: List[str], name: str) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError(f"{name} is missing required columns: {miss}")


# ==========================================================
# Idade -> ageGroupID e source-bin year codes
# ==========================================================
def _set_mass_emission_metrics(
    out: Dict[str, float],
    key: str,
    total_g: float,
    *,
    sho_h: float,
    dist_m: float,
    dist_mi: float,
) -> None:
    total_g = float(total_g)
    rate_gph = float(total_g / sho_h) if sho_h > 0 else 0.0
    rate_gpm = float(total_g / dist_m) if dist_m > 0 else 0.0
    rate_gmi = float(total_g / dist_mi) if dist_mi > 0 else 0.0

    out[key] = total_g
    out[f"{key}ph"] = rate_gph
    out[f"{key}pm"] = rate_gpm
    out[f"{key}mi"] = rate_gmi
    out[f"{key}/h"] = rate_gph
    out[f"{key}/m"] = rate_gpm
    out[f"{key}/mi"] = rate_gmi


def age_years_to_age_group_id(age_years: float) -> int:
    if age_years <= 3:
        return 3
    if age_years <= 5:
        return 405
    if age_years <= 7:
        return 607
    if age_years <= 9:
        return 809
    if age_years <= 14:
        return 1014
    if age_years <= 19:
        return 1519
    return 2099


def model_year_to_yy(model_year: int) -> int:
    if not isinstance(model_year, int):
        raise TypeError("ano_fabricacao deve ser int.")
    if 2010 <= model_year <= 2013:
        return 30
    if 2014 <= model_year <= 2016:
        return 31
    if 2017 <= model_year <= 2018:
        return 32
    if 2019 <= model_year <= 2020:
        return 35
    if 2021 <= model_year <= 2023:
        return 36
    if 2024 <= model_year <= 2026:
        return 40
    raise ValueError("ano_fabricacao fora do intervalo suportado (2010–2026).")

# ==========================================================
# Bus road-load coefficients (EPA PERE)
# ==========================================================
def calculate_bus_road_load_coefficients(mass_kg: float) -> Tuple[float, float, float]:
    if mass_kg <= 0:
        raise ValueError("massa_kg deve ser > 0.")
    M = mass_kg / 1000.0
    A = 0.0643 * M
    B = 0.0
    C = 0.00117 + 0.000052 * M
    return A, B, C


# ==========================================================
# load_parameters (emissions + GHG)
# ==========================================================
def load_parameters(env: Dict[str, Any]) -> Dict[str, Any]:
    """Load emissions parameters from environment variables."""
    massa_kg = _env_get_float(env, "BUS_MASS_KG")
    A, B, C = calculate_bus_road_load_coefficients(massa_kg)

    manufacture_year = _env_get_int(env, "BUS_FABRICATION_YEAR")
    ref_year = _env_get_int(env, "REF_YEAR")
    vehicle_age_years = float(ref_year - manufacture_year)
    if vehicle_age_years < 0:
        raise ValueError(
            f"Negative vehicle age: REF_YEAR={ref_year} < BUS_FABRICATION_YEAR={manufacture_year}"
        )

    age_group_id = age_years_to_age_group_id(vehicle_age_years)
    model_year_group_id = model_year_to_yy(manufacture_year)

    # Defaults aligned with the current scenario (urban diesel bus).
    sourceTypeID = int(_env_get(env, "MOVES_SOURCETYPEID", 42))
    regClassID = int(_env_get(env, "MOVES_REGCLASSID", 48))
    fuelTypeID = int(_env_get(env, "MOVES_FUELTYPEID", 2))

    carbon_g_per_kj = float(_env_get(env, "CARBON_G_PER_KJ", 0.0202))
    oxidation_frac = float(_env_get(env, "OXIDATION_FRAC", 1.0))

    # CH4/THC FIXO no seu escopo (regClass 48, fuelSubtype 20, MY>=2010): 0.38
    ch4_thc_ratio_fixed = float(_env_get(env, "CH4THC_RATIO_FIXED", 0.38))
    if ch4_thc_ratio_fixed < 0:
        raise ValueError("CH4THC_RATIO_FIXED cannot be negative.")

    cfg: Dict[str, Any] = {
        "m_kg": massa_kg,
        "A": A,
        "B": B,
        "C": C,

        # >>> MOVES-consistente para regClass 48 MY>=2010: fscale = 10.0
        "f_scale": 10.0,

        "dist_max_m": float(_env_get_first_float(env, ["EVALUATION_DISTANCE_M", "DISTANCIA_AVALIACAO_M"], 100.0)),
        "dt": float(_env_get(env, "DT", 1.0)),
        "DS_M": _env_get(env, "DS_M", ""),

        "ano_fabricacao": int(manufacture_year),
        "manufacture_year": int(manufacture_year),
        "ref_year": int(ref_year),
        "idade_anos": float(vehicle_age_years),
        "vehicle_age_years": float(vehicle_age_years),
        "ageGroupID": int(age_group_id),
        "yy": int(model_year_group_id),
        "yy_extended": int(model_year_group_id),

        "carbon_g_per_kj": carbon_g_per_kj,
        "oxidation_frac": oxidation_frac,

        "CH4THC_RATIO_FIXED": float(ch4_thc_ratio_fixed),

        "CO2EQ_KEY": str(_env_get(env, "CO2EQ_KEY", _env_get(env, "CO2E_KEY", "CO2eq_g"))),

        # Fixed scenario values. If needed later, expose them via env.
        "TEMP_K": float(_env_get_first_float(env, ["TEMP_K"], 298.15)),
        "REL_HUMIDITY_FRAC": float(_env_get_first_float(env, ["REL_HUMIDITY_FRAC"], 0.30)),
        "PRESSURE_PA": float(_env_get_first_float(env, ["PRESSURE_PA"], 101325.0)),
    }

    if "TEMP_K" not in env and "TEMP_F" in env and str(env["TEMP_F"]).strip() != "":
        cfg["TEMP_K"] = (float(env["TEMP_F"]) - 32.0) * (5.0 / 9.0) + 273.15
    if "REL_HUMIDITY_FRAC" not in env and "REL_HUMIDITY_PCT" in env and str(env["REL_HUMIDITY_PCT"]).strip() != "":
        cfg["REL_HUMIDITY_FRAC"] = float(env["REL_HUMIDITY_PCT"]) / 100.0
    if "PRESSURE_PA" not in env and "PRESSURE_KPA" in env and str(env["PRESSURE_KPA"]).strip() != "":
        cfg["PRESSURE_PA"] = float(env["PRESSURE_KPA"]) * 1000.0

    phases = []
    phase_keys = [("PHASE1", "FASE1"), ("PHASE2", "FASE2"), ("PHASE3", "FASE3")]
    for primary_key, legacy_key in phase_keys:
        key = primary_key if primary_key in env and str(env[primary_key]).strip() != "" else legacy_key
        if key in env and str(env[key]).strip() != "":
            v_i, v_f, acc = _env_get_tuple3(env, key)
            phases.append((v_i, v_f, acc))
    cfg["fases_fisicas"] = phases if phases else FASES_DEFAULT
    cfg["physical_phases"] = cfg["fases_fisicas"]

    return cfg


# ==========================================================
# STP (VSP-like) MOVES
# ==========================================================
# Part 2: physics and opmode
# Simplified physics rules and opModeID classification.


def calculate_stp(v_ms: float, a_ms2: float, sin_theta: float, cfg: Dict[str, Any]) -> float:
    if v_ms < 0.1 and a_ms2 <= 0:
        return 0.0

    m_kg = float(cfg["m_kg"])
    A = float(cfg["A"])
    B = float(cfg["B"])
    C = float(cfg["C"])
    f_scale = float(cfg["f_scale"])

    p_road_kw = A * v_ms + B * (v_ms**2) + C * (v_ms**3)

    m_ton = m_kg / 1000.0
    sin_theta = max(-1.0, min(1.0, float(sin_theta)))
    p_inert_grade_kw = m_ton * v_ms * (a_ms2 + G * sin_theta)

    return (p_road_kw + p_inert_grade_kw) / f_scale


# ==========================================================
# opModeID por regra fixa + braking opMode 0
# ==========================================================
def get_opmode_id_rule(v_ms: float, a_ms2: float, stp: float) -> int:
    """
    MOVES-like logic (minimum required behavior):
      - v~0 => 1 (idle)
      - braking => 0 (deceleration proxy)
      - otherwise => speed (mph) and STP (skW) bins
    """
    v_ms = float(v_ms)
    a_ms2 = float(a_ms2)
    stp = float(stp)

    v_mph = v_ms * MPH_PER_MS

    if v_ms < 0.1:
        return 1

    # braking (opMode 0): minimum proxy
    if a_ms2 <= -0.5 and v_mph >= 1.0:
        return 0

    if v_mph < 25.0:
        if stp < 0:
            return 11
        if stp < 3:
            return 12
        if stp < 6:
            return 13
        if stp < 9:
            return 14
        if stp < 12:
            return 15
        return 16

    if v_mph < 50.0:
        if stp < 0:
            return 21
        if stp < 3:
            return 22
        if stp < 6:
            return 23
        if stp < 9:
            return 24
        if stp < 12:
            return 25
        if stp < 18:
            return 27
        if stp < 24:
            return 28
        if stp < 30:
            return 29
        return 30

    if stp < 6:
        return 33
    if stp < 12:
        return 35
    if stp < 18:
        return 37
    if stp < 24:
        return 38
    if stp < 30:
        return 39
    return 40


# ==========================================================
# Kinematic microprofile: template + local application
# ==========================================================
# Part 3: kinematic profile
# Kinematic template and local application on top of the route geometry.


def _prepare_phases(physical_phases: List[Tuple[float, float, float]]):
    phases_data = []
    for v_i_ms, v_f_ms, acc in physical_phases:
        v_i_ms = float(v_i_ms)
        v_f_ms = float(v_f_ms)
        acc = float(acc)
        if acc <= 0:
            raise ValueError("acc must be > 0 in all phases.")
        if v_f_ms <= v_i_ms:
            continue
        t_total = (v_f_ms - v_i_ms) / acc
        phases_data.append({"v_i_ms": v_i_ms, "v_f_ms": v_f_ms, "acc": acc, "t_total": t_total})
    return phases_data


def build_kinematic_profile_template(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Build the reusable launch-profile template used at each stop position."""
    dt = float(cfg.get("dt", 1.0))
    if dt <= 0:
        raise ValueError("DT deve ser > 0.")

    dist_before = float(cfg.get("DIST_BEFORE_M", 0.0))
    dist_after = float(cfg.get("DIST_AFTER_M", float(cfg.get("dist_max_m", 100.0))))
    dist_max = (dist_before + dist_after) if dist_before > 0.0 else dist_after

    if dist_max <= 0:
        return pd.DataFrame(
            columns=[
                TIME_COL,
                DELTA_TIME_COL,
                ACCELERATION_COL,
                SPEED_MPS_COL,
                SPEED_KPH_COL,
                RELATIVE_DISTANCE_COL,
                RELATIVE_MIDPOINT_DISTANCE_COL,
            ]
        )

    ds_step = cfg.get("DS_M", None)
    ds_step = None if ds_step is None or str(ds_step).strip() == "" else float(ds_step)
    if ds_step is not None and ds_step <= 0:
        ds_step = None

    phases = _prepare_phases(cfg.get("physical_phases", cfg["fases_fisicas"]))
    if not phases:
        raise ValueError("No valid physical phase was found to build the template.")

    registros = []
    s_rel = 0.0
    total_time = 0.0
    v_cur = max(float(phases[0]["v_i_ms"]), 0.0)

    if ds_step is not None:
        ds = float(ds_step)
        for phase in phases:
            a = float(phase["acc"])
            v_f = float(phase["v_f_ms"])
            v_cur = max(v_cur, float(phase["v_i_ms"]))

            if v_cur >= v_f - 1e-12:
                continue

            while v_cur < v_f - 1e-12:
                rem_dist = dist_max - s_rel
                if rem_dist <= 1e-12:
                    break

                ds_eff = min(ds, rem_dist)

                v1_sq = v_cur * v_cur + 2.0 * a * ds_eff
                v1_sq = max(v1_sq, 0.0)
                v_end = math.sqrt(v1_sq)

                if v_end > v_f + 1e-12:
                    ds_needed = (v_f * v_f - v_cur * v_cur) / (2.0 * a)
                    ds_needed = max(ds_needed, 0.0)
                    if ds_needed <= 1e-12:
                        break
                    ds_eff = min(ds_needed, rem_dist)
                    v_end = v_f

                dt_eff = (v_end - v_cur) / a
                if dt_eff <= 1e-12:
                    break

                v_avg = 0.5 * (v_cur + v_end)
                s_mid_rel = s_rel + 0.5 * ds_eff
                s_rel_end = s_rel + ds_eff

                registros.append(
                    {
                        TIME_COL: float(total_time),
                        DELTA_TIME_COL: float(dt_eff),
                        SPEED_MPS_COL: float(v_avg),
                        SPEED_KPH_COL: float(v_avg * 3.6),
                        ACCELERATION_COL: float(a),
                        RELATIVE_DISTANCE_COL: float(s_rel_end),
                        RELATIVE_MIDPOINT_DISTANCE_COL: float(s_mid_rel),
                    }
                )

                s_rel = s_rel_end
                total_time += dt_eff
                v_cur = max(v_end, 0.0)

                if s_rel >= dist_max - 1e-12:
                    break

            if s_rel >= dist_max - 1e-12:
                break

        return pd.DataFrame(registros)

    raise ValueError("DS_M is not defined: build_kinematic_profile_template currently supports distance-based templates only.")


def generate_kinematic_launch_profile(
    s_parada_2d: float,
    geometry: Dict[str, Any],
    template: pd.DataFrame,
    cfg: Dict[str, Any],
    *,
    dist_before_m: float = 0.0,
    dist_after_m: Optional[float] = None,
    stop_id: Optional[int] = None,
    stop_name: Optional[str] = None,
) -> pd.DataFrame:
    """Project the reusable launch-profile template onto a specific stop position."""
    if template is None or template.empty:
        return pd.DataFrame()

    if dist_after_m is None:
        dist_after_m = float(cfg.get("DIST_AFTER_M", cfg.get("dist_max_m", 100.0)))

    dist_before_m = float(dist_before_m)
    dist_after_m = float(dist_after_m)

    s_center = float(s_parada_2d)
    win_lo = s_center - dist_before_m
    win_hi = s_center + dist_after_m
    if win_hi <= win_lo + 1e-9:
        return pd.DataFrame()

    s_min = float(geometry["s_min"])
    s_max = float(geometry["s_max"])
    if not (s_min <= s_center <= s_max):
        return pd.DataFrame()

    effective_before_m = min(dist_before_m, max(0.0, s_center - s_min))
    effective_after_m = min(dist_after_m, max(0.0, s_max - s_center))
    effective_window_m = float(effective_before_m + effective_after_m)

    if RELATIVE_DISTANCE_COL not in template.columns or RELATIVE_MIDPOINT_DISTANCE_COL not in template.columns:
        raise KeyError(
            f"template must contain '{RELATIVE_DISTANCE_COL}' and '{RELATIVE_MIDPOINT_DISTANCE_COL}'."
        )

    df = template.copy()

    shift = dist_before_m
    df[ABSOLUTE_DISTANCE_COL] = s_center + (
        pd.to_numeric(df[RELATIVE_DISTANCE_COL], errors="raise").astype(float) - shift
    )
    df[ABSOLUTE_MIDPOINT_DISTANCE_COL] = s_center + (
        pd.to_numeric(df[RELATIVE_MIDPOINT_DISTANCE_COL], errors="raise").astype(float) - shift
    )

    keep = (
        (df[ABSOLUTE_DISTANCE_COL] >= win_lo - 1e-9)
        & (df[ABSOLUTE_DISTANCE_COL] <= win_hi + 1e-9)
        & (df[ABSOLUTE_MIDPOINT_DISTANCE_COL] >= win_lo - 1e-9)
        & (df[ABSOLUTE_MIDPOINT_DISTANCE_COL] <= win_hi + 1e-9)
        & (df[ABSOLUTE_DISTANCE_COL] >= s_min - 1e-9)
        & (df[ABSOLUTE_DISTANCE_COL] <= s_max + 1e-9)
        & (df[ABSOLUTE_MIDPOINT_DISTANCE_COL] >= s_min - 1e-9)
        & (df[ABSOLUTE_MIDPOINT_DISTANCE_COL] <= s_max + 1e-9)
    )
    df = df.loc[keep].copy()
    if df.empty:
        return df

    s0 = float(df[ABSOLUTE_DISTANCE_COL].min())
    df[RELATIVE_DISTANCE_COL] = df[ABSOLUTE_DISTANCE_COL].astype(float) - s0
    df[MIDPOINT_DISTANCE_COL] = df[ABSOLUTE_MIDPOINT_DISTANCE_COL].astype(float)
    df[RELATIVE_MIDPOINT_DISTANCE_COL] = df[ABSOLUTE_MIDPOINT_DISTANCE_COL].astype(float) - s0

    coord_fn = geometry.get("coord", None)
    theta_fn = geometry.get("theta", None)

    xs = df[MIDPOINT_DISTANCE_COL].astype(float).to_numpy()

    if coord_fn is not None:
        lats = np.empty(len(xs), dtype=float)
        lons = np.empty(len(xs), dtype=float)
        alts = np.empty(len(xs), dtype=float)
        for i, s in enumerate(xs):
            lat, lon, alt = coord_fn(float(s))
            lats[i] = float(lat)
            lons[i] = float(lon)
            alts[i] = float(alt)
        df[LAT_COL] = lats
        df[LON_COL] = lons
        df[ELEVATION_COL] = alts
    else:
        df[LAT_COL] = np.nan
        df[LON_COL] = np.nan
        df[ELEVATION_COL] = np.nan

    v = pd.to_numeric(df[SPEED_MPS_COL], errors="raise").astype(float).to_numpy()
    a = pd.to_numeric(df[ACCELERATION_COL], errors="raise").astype(float).to_numpy()

    if theta_fn is not None:
        sin_th = np.array([float(theta_fn(float(s))) for s in xs], dtype=float)
        sin_th = np.clip(sin_th, -1.0, 1.0)
        theta = np.arcsin(sin_th)
        grade_pct = np.tan(theta) * 100.0
    else:
        sin_th = np.zeros(len(xs), dtype=float)
        theta = np.zeros(len(xs), dtype=float)
        grade_pct = np.zeros(len(xs), dtype=float)

    stp = np.empty(len(xs), dtype=float)
    opm = np.empty(len(xs), dtype=int)
    for i in range(len(xs)):
        stp[i] = float(calculate_stp(float(v[i]), float(a[i]), float(sin_th[i]), cfg))
        opm[i] = int(get_opmode_id_rule(float(v[i]), float(a[i]), float(stp[i])))

    df[SIN_THETA_COL] = sin_th
    df[THETA_RAD_COL] = theta
    df[GRADE_PCT_COL] = grade_pct
    df[STP_COL] = stp
    df["opModeID"] = opm

    df["stop_id"] = stop_id
    df["stop_name"] = stop_name

    df = df.sort_values(ABSOLUTE_DISTANCE_COL).reset_index(drop=True)
    df = df[
        [
            "stop_id",
            "stop_name",
            TIME_COL,
            DELTA_TIME_COL,
            SPEED_MPS_COL,
            SPEED_KPH_COL,
            ACCELERATION_COL,
            SIN_THETA_COL,
            THETA_RAD_COL,
            GRADE_PCT_COL,
            STP_COL,
            "opModeID",
            ABSOLUTE_DISTANCE_COL,
            RELATIVE_DISTANCE_COL,
            MIDPOINT_DISTANCE_COL,
            LAT_COL,
            LON_COL,
            ELEVATION_COL,
        ]
    ]
    df.attrs["effective_before_m"] = float(effective_before_m)
    df.attrs["effective_after_m"] = float(effective_after_m)
    df.attrs["effective_window_m"] = float(effective_window_m)
    df.attrs["requested_before_m"] = float(dist_before_m)
    df.attrs["requested_after_m"] = float(dist_after_m)
    return df


# ==========================================================
# Banco I (yy helper)
# ==========================================================
def _normalize_sourcebin_str(sourceBinID: Any) -> str:
    s = str(sourceBinID).strip()
    if not s:
        return ""
    s = s.replace(",", "")
    if "e" in s.lower() or "." in s:
        try:
            return format(Decimal(s), "f").split(".")[0]
        except (InvalidOperation, ValueError):
            return s
    return s


def extract_sourcebin_fields(
    sourceBinID: Any,
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Extract fuelTypeID, regClassID and short model-year-group code (yy).

    Expected sourceBinID layout used by the project banks:
        1 | FF | TT | RR | YY | ...
    where FF is fuelTypeID, RR is regClassID and YY is the short
    model-year-group code used by the project.
    """
    s = _normalize_sourcebin_str(sourceBinID)
    if len(s) < 9:
        return None, None, None

    fuel_str = s[1:3]
    reg_str = s[5:7]
    yy_str = s[7:9]

    if not fuel_str.isdigit() or not reg_str.isdigit() or not yy_str.isdigit():
        return None, None, None

    return int(fuel_str), int(reg_str), int(yy_str)


def _filter_by_yy(
    df: pd.DataFrame,
    yy: int,
    *,
    token: str = "48",
    col_sourcebin: str = "sourceBinID",
) -> pd.DataFrame:
    """Filter source bins by regulatory class and short model-year group.

    The argument name ``token`` is retained for compatibility with the rest of
    the project; it represents the regulatory class (48 for Urban Bus).
    """
    if col_sourcebin not in df.columns:
        return df

    reg_class_id = int(token)
    t = df.copy()
    parsed = t[col_sourcebin].apply(extract_sourcebin_fields)
    t["_regClass_extr"] = parsed.apply(lambda x: x[1])
    t["_yy_extr"] = parsed.apply(lambda x: x[2])

    t = t.loc[
        (t["_regClass_extr"] == reg_class_id)
        & (t["_yy_extr"] == int(yy))
    ].copy()

    return t.drop(columns=["_regClass_extr", "_yy_extr"])


# ==========================================================
# Kinematic profile metrics such as SHO, distance, and average speed
# ==========================================================
# Parte 4: agregacao e export MOVES
# Kinematic profile metrics, OMD, and helper exports for MOVES


def metrics_from_kinematic_profile(
    df_perfil_cinematico: pd.DataFrame,
    *,
    dt_col: str = DELTA_TIME_COL,
    v_col: str = SPEED_MPS_COL,
    dist_col_candidates=(RELATIVE_DISTANCE_COL, ABSOLUTE_DISTANCE_COL),
    assumed_length_m_if_missing: float = 100.0,
) -> Dict[str, float]:
    """Compute aggregate time, distance, and average-speed metrics for a profile."""
    if df_perfil_cinematico is None or df_perfil_cinematico.empty:
        raise ValueError("df_perfil_cinematico vazio")

    for c in (dt_col, v_col):
        if c not in df_perfil_cinematico.columns:
            raise KeyError(f"df_perfil_cinematico precisa ter coluna '{c}'")

    dt = pd.to_numeric(df_perfil_cinematico[dt_col], errors="raise").astype(float)
    v_ms = pd.to_numeric(df_perfil_cinematico[v_col], errors="raise").astype(float)

    time_s = float(dt.sum())
    if time_s <= 0:
        raise ValueError("Soma dt_s <= 0")

    v_avg_ms = float((v_ms * dt).sum() / time_s)
    v_avg_mph_time = v_avg_ms * MPH_PER_MS

    dist_m: Optional[float] = None
    try:
        if hasattr(df_perfil_cinematico, "attrs"):
            eff = df_perfil_cinematico.attrs.get("effective_window_m", None)
            if eff is not None:
                eff = float(eff)
                if eff > 0:
                    dist_m = eff
    except Exception:
        dist_m = None

    if dist_m is None:
        for dc in dist_col_candidates:
            if dc in df_perfil_cinematico.columns:
                s = pd.to_numeric(df_perfil_cinematico[dc], errors="coerce").astype(float)
                if dc == RELATIVE_DISTANCE_COL:
                    dist_m = float(s.max())
                else:
                    dist_m = float(s.max() - s.min())
                break

    if dist_m is None or dist_m <= 0:
        dist_m = float(assumed_length_m_if_missing)

    dist_mi = dist_m * M_TO_MILES
    if dist_mi <= 0:
        raise ValueError("Invalid distance (mi)")

    # Align with the logic used in MOVES Links.csv: sourceHours = linkLength/linkAvgSpeed.
    sho_h = time_s / 3600.0
    if v_avg_mph_time > 0:
        sho_h = dist_mi / v_avg_mph_time

    v_avg_mph_dist = dist_mi / sho_h

    return {
        "time_s": time_s,
        "SHO_h": sho_h,
        "distance_m": float(dist_m),
        "distance_mi": float(dist_mi),
        "v_avg_mph_timeweighted": float(v_avg_mph_time),
        "v_avg_mph_from_dist_time": float(v_avg_mph_dist),
    }


# ==========================================================
# OMD (time fraction per opMode)
# ==========================================================
def omd_from_kinematic_profile(
    df_perfil_cinematico: pd.DataFrame,
    *,
    dt_col: str = DELTA_TIME_COL,
    opmode_col: str = "opModeID",
) -> pd.DataFrame:
    """Build the operating mode distribution from a kinematic profile."""
    if df_perfil_cinematico is None or df_perfil_cinematico.empty:
        raise ValueError("df_perfil_cinematico vazio")
    if dt_col not in df_perfil_cinematico.columns or opmode_col not in df_perfil_cinematico.columns:
        raise ValueError(f"df_perfil_cinematico precisa ter '{dt_col}' e '{opmode_col}'")

    dt = pd.to_numeric(df_perfil_cinematico[dt_col], errors="raise").astype(float)
    T = float(dt.sum())
    if T <= 0:
        raise ValueError("Soma dt_s <= 0 para OMD")

    base = df_perfil_cinematico.groupby(opmode_col, as_index=False)[dt_col].sum().rename(columns={dt_col: "time_s"})
    base["opModeFraction"] = base["time_s"].astype(float) / T
    base = base.drop(columns=["time_s"])
    base[opmode_col] = base[opmode_col].astype(int)

    s = float(base["opModeFraction"].sum())
    if not np.isclose(s, 1.0, atol=1e-9):
        raise ValueError(f"OMD does not sum to 1 (sum={s}).")

    return base.rename(columns={opmode_col: "opModeID"})[["opModeID", "opModeFraction"]]


# ==========================================================
# Export MOVES: OperatingModeDistribution.csv
# ==========================================================
def export_operating_mode_distribution(
    df_perfil_cinematico: pd.DataFrame,
    out_csv: str,
    *,
    sourceTypeID: int,
    hourDayID: int,
    linkID: int,
    polProcessIDs: list[int],
    dt_col: str = DELTA_TIME_COL,
    opmode_col: str = "opModeID",
) -> pd.DataFrame:
    """Export a MOVES OperatingModeDistribution table for one profile."""
    base = omd_from_kinematic_profile(df_perfil_cinematico, dt_col=dt_col, opmode_col=opmode_col)

    frames = []
    for pp in polProcessIDs:
        tmp = base.copy()
        tmp.insert(0, "polProcessID", int(pp))
        tmp.insert(0, "linkID", int(linkID))
        tmp.insert(0, "hourDayID", int(hourDayID))
        tmp.insert(0, "sourceTypeID", int(sourceTypeID))
        frames.append(tmp)

    out = pd.concat(frames, ignore_index=True)

    out = out.groupby(["sourceTypeID", "hourDayID", "linkID", "polProcessID", "opModeID"], as_index=False)[
        "opModeFraction"
    ].sum()
    gcols = ["sourceTypeID", "hourDayID", "linkID", "polProcessID"]
    out["opModeFraction"] = out["opModeFraction"] / out.groupby(gcols)["opModeFraction"].transform("sum")

    chk = out.groupby(gcols)["opModeFraction"].sum()
    if not np.allclose(chk.values, 1.0, atol=1e-9):
        raise ValueError(f"Soma opModeFraction != 1 por grupo MOVES: {chk}")

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def export_links_csv_from_kinematic_profile(
    df_perfil_cinematico_base: pd.DataFrame,
    out_csv: str,
    *,
    stop_id_base: int | None = 0,
    countyID: int = 53013,
    zoneID: int = 530130,
    linkID_main: int = 1,
    roadTypeID_main: int = 5,
    linkVolume_main: float = 1.0,
    linkDescription_main: str = "perfil_base",
    linkID_dummy: int = 2,
    roadTypeID_dummy: int = 1,
    linkLength_dummy: float = 0.00001,
    linkVolume_dummy: float = 0.0,
    linkDescription_dummy: str = "offnetwork_dummy",
) -> pd.DataFrame:
    """Export a MOVES Links table derived from a kinematic profile."""
    if df_perfil_cinematico_base is None or df_perfil_cinematico_base.empty:
        raise ValueError("df_perfil_cinematico vazio")

    df_base = df_perfil_cinematico_base
    if stop_id_base is not None:
        if "stop_id" not in df_perfil_cinematico_base.columns:
            raise KeyError("df_perfil_cinematico nao tem coluna stop_id.")
        df_base = df_perfil_cinematico_base[df_perfil_cinematico_base["stop_id"] == stop_id_base]

    if df_base.empty:
        raise ValueError("Filtering the baseline stop produced an empty result (stop_id_base).")

    if GRADE_PCT_COL not in df_base.columns:
        raise KeyError(f"df_perfil_cinematico must contain column {GRADE_PCT_COL}")

    for c in (DELTA_TIME_COL, SPEED_MPS_COL):
        if c not in df_base.columns:
            raise KeyError(f"df_perfil_cinematico must contain column {c}")

    linkAvgGrade = float(pd.to_numeric(df_base[GRADE_PCT_COL], errors="raise").astype(float).mean() / 100.0)

    dt = pd.to_numeric(df_base[DELTA_TIME_COL], errors="raise").astype(float)
    v_ms = pd.to_numeric(df_base[SPEED_MPS_COL], errors="raise").astype(float)
    T = float(dt.sum())
    if T <= 0:
        raise ValueError("The dt_s sum is <= 0 for the baseline stop.")

    v_avg_ms = float((v_ms * dt).sum() / T)
    linkAvgSpeed_mph = v_avg_ms * MPH_PER_MS

    length_m: float | None = None
    try:
        if hasattr(df_base, "attrs"):
            eff = df_base.attrs.get("effective_window_m", None)
            if eff is not None:
                eff = float(eff)
                if eff > 0:
                    length_m = eff
    except Exception:
        length_m = None

    if (length_m is None or length_m <= 0) and (RELATIVE_DISTANCE_COL in df_base.columns):
        s = pd.to_numeric(df_base[RELATIVE_DISTANCE_COL], errors="coerce").astype(float)
        mx = float(s.max())
        if mx > 0:
            length_m = mx

    if (length_m is None or length_m <= 0) and (ABSOLUTE_DISTANCE_COL in df_base.columns):
        s = pd.to_numeric(df_base[ABSOLUTE_DISTANCE_COL], errors="coerce").astype(float)
        rng = float(s.max() - s.min())
        if rng > 0:
            length_m = rng

    if length_m is None or length_m <= 0:
        length_m = 100.0

    linkLength_mi = float(length_m * M_TO_MILES)

    out = pd.DataFrame(
        [
            {
                "linkID": int(linkID_main),
                "countyID": int(countyID),
                "zoneID": int(zoneID),
                "roadTypeID": int(roadTypeID_main),
                "linkLength": float(linkLength_mi),
                "linkVolume": float(linkVolume_main),
                "linkAvgSpeed": float(linkAvgSpeed_mph),
                "linkAvgGrade": float(linkAvgGrade),
                "linkDescription": str(linkDescription_main),
            },
            {
                "linkID": int(linkID_dummy),
                "countyID": int(countyID),
                "zoneID": int(zoneID),
                "roadTypeID": int(roadTypeID_dummy),
                "linkLength": float(linkLength_dummy),
                "linkVolume": float(linkVolume_dummy),
                "linkAvgSpeed": 0.0,
                "linkAvgGrade": 0.0,
                "linkDescription": str(linkDescription_dummy),
            },
        ],
        columns=[
            "linkID",
            "countyID",
            "zoneID",
            "roadTypeID",
            "linkLength",
            "linkVolume",
            "linkAvgSpeed",
            "linkAvgGrade",
            "linkDescription",
        ],
    )

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


# ==========================================================
# Banco I rates (g/hr) por opModeID×polProcessID
# ==========================================================
def rates_bank1_pol(
    bancodepesquisaI_Nox_THC_CO: pd.DataFrame,
    cfg: Dict[str, Any],
    *,
    sourcebin_token: str = "48",
    strict_unique_rates: bool = True,
    agg_if_multiple: str = "mean",
) -> pd.DataFrame:
    required = {"sourceBinID", "opModeID", "polProcessID", "ageGroupID", "baseRate"}
    missing = required - set(bancodepesquisaI_Nox_THC_CO.columns)
    if missing:
        raise ValueError(f"Bank I is missing required columns: {sorted(missing)}")

    # Calculated once in load_parameters() and reused here.
    ageGroupID = int(cfg["ageGroupID"])
    yy = int(cfg["yy"])

    p = bancodepesquisaI_Nox_THC_CO.copy()
    p = _filter_by_yy(p, yy, token=sourcebin_token, col_sourcebin="sourceBinID")
    if p.empty:
        raise ValueError(f"Bank I became empty after filtering yy={yy} (token='{sourcebin_token}').")

    p = p.loc[p["ageGroupID"] == int(ageGroupID), ["sourceBinID", "opModeID", "polProcessID", "baseRate"]].copy()
    p = p[p["polProcessID"].isin(POLPROCESS_MAP.keys())].copy()
    if p.empty:
        raise ValueError(f"Banco I: sem linhas para (yy={yy}, ageGroupID={ageGroupID}) nos poluentes esperados.")

    if strict_unique_rates and p.duplicated(subset=["sourceBinID", "opModeID", "polProcessID"]).any():
        raise ValueError("Bank I has multiple rows for the same (sourceBinID, opModeID, polProcessID).")

    if agg_if_multiple not in ("mean", "median"):
        raise ValueError("agg_if_multiple deve ser 'mean' ou 'median'.")

    if agg_if_multiple == "mean":
        rates = p.groupby(["opModeID", "polProcessID"], as_index=False)["baseRate"].mean()
    else:
        rates = p.groupby(["opModeID", "polProcessID"], as_index=False)["baseRate"].median()

    rates = rates.rename(columns={"baseRate": "rate_g_per_hr"})
    rates["opModeID"] = pd.to_numeric(rates["opModeID"], errors="raise").astype(int)
    rates["polProcessID"] = pd.to_numeric(rates["polProcessID"], errors="raise").astype(int)
    return rates


# ==========================================================
# Banco II rates por opModeID (agrega sobre sourceBin)
# ==========================================================
def bank2_rates_by_opmode(
    bancodepesquisaII_energia_n2o: pd.DataFrame,
    *,
    polProcessID: int,
    sourceBinID: Optional[int] = None,
    sourcebin_yy: Optional[int] = None,
    sourcebin_token: str = "48",
    agg_sourcebin: str = "mean",
    strict: bool = True,
) -> pd.DataFrame:
    _require_cols(bancodepesquisaII_energia_n2o, ["sourceBinID", "polProcessID", "opModeID", "meanBaseRate"], "Banco II")

    t = bancodepesquisaII_energia_n2o.copy()
    t = t.dropna(subset=["sourceBinID", "polProcessID", "opModeID", "meanBaseRate"]).copy()
    t["polProcessID"] = pd.to_numeric(t["polProcessID"], errors="raise").astype(int)
    t = t.loc[t["polProcessID"] == int(polProcessID)].copy()
    if t.empty:
        raise ValueError(f"Banco II vazio para polProcessID={polProcessID}")

    t["opModeID"] = pd.to_numeric(t["opModeID"], errors="raise").astype(int)
    t["meanBaseRate"] = pd.to_numeric(t["meanBaseRate"], errors="raise").astype(float)
    t["sourceBinID"] = t["sourceBinID"].astype(str).str.strip()

    if sourcebin_yy is not None:
        t = _filter_by_yy(t, int(sourcebin_yy), token=sourcebin_token, col_sourcebin="sourceBinID")
        if t.empty:
            raise ValueError(
                f"Banco II sem linhas para yy={sourcebin_yy} (token='{sourcebin_token}') e polProcessID={polProcessID}"
            )

    if sourceBinID is not None:
        t = t.loc[t["sourceBinID"] == str(sourceBinID).strip()].copy()
        if t.empty:
            raise ValueError(f"Banco II sem linhas para sourceBinID={sourceBinID} e polProcessID={polProcessID}")
        if strict and t.duplicated(subset=["opModeID"]).any():
            raise ValueError(
                f"Bank II has multiple rows per opModeID in sourceBinID={sourceBinID} (polProcessID={polProcessID})"
            )
        out = t.groupby("opModeID", as_index=False)["meanBaseRate"].mean()
        return out.rename(columns={"meanBaseRate": "rate_per_hr"})

    if agg_sourcebin not in ("mean", "median"):
        raise ValueError("agg_sourcebin deve ser 'mean' ou 'median'")

    if agg_sourcebin == "mean":
        out = t.groupby("opModeID", as_index=False)["meanBaseRate"].mean()
    else:
        out = t.groupby("opModeID", as_index=False)["meanBaseRate"].median()

    return out.rename(columns={"meanBaseRate": "rate_per_hr"})


# ==========================================================
# Banks IV/V: PM2.5 component rates by opModeID
# ==========================================================
def pm25_rates_by_opmode(
    banco_pm25: pd.DataFrame,
    cfg: Dict[str, Any],
    *,
    polProcessID: int,
    sourcebin_token: str = "48",
) -> pd.DataFrame:
    """Prepare EC or NonECPM running-exhaust rates for the selected bus.

    Expected updated Bank IV/V columns:
      sourceBinID, polProcessID, opModeID, ageGroupID,
      adjustedRate_g_per_hr

    The final PM2.5 calculation uses adjustedRate_g_per_hr because the
    adjustment already present in the updated CSV must not be applied again.
    """
    _require_cols(
        banco_pm25,
        [
            "sourceBinID",
            "polProcessID",
            "opModeID",
            "ageGroupID",
            "adjustedRate_g_per_hr",
        ],
        "Banco PM2.5",
    )

    yy = int(cfg["yy_extended"])
    ageGroupID = int(cfg["ageGroupID"])
    fuelTypeID = int(cfg.get("fuelTypeID", 2))

    t = banco_pm25.copy()
    t = t.dropna(
        subset=[
            "sourceBinID",
            "polProcessID",
            "opModeID",
            "ageGroupID",
            "adjustedRate_g_per_hr",
        ]
    ).copy()

    t["sourceBinID"] = t["sourceBinID"].astype(str).str.strip()
    t["polProcessID"] = pd.to_numeric(t["polProcessID"], errors="raise").astype(int)
    t["opModeID"] = pd.to_numeric(t["opModeID"], errors="raise").astype(int)
    t["ageGroupID"] = pd.to_numeric(t["ageGroupID"], errors="raise").astype(int)
    t["adjustedRate_g_per_hr"] = pd.to_numeric(
        t["adjustedRate_g_per_hr"], errors="raise"
    ).astype(float)

    # Select EC (11201) or NonECPM (11801).
    t = t.loc[t["polProcessID"] == int(polProcessID)].copy()
    if t.empty:
        raise ValueError(f"Banco PM2.5 vazio para polProcessID={polProcessID}")

    # Select Urban Bus regulatory class and the model-year group.
    t = _filter_by_yy(
        t,
        yy,
        token=sourcebin_token,
        col_sourcebin="sourceBinID",
    )
    if t.empty:
        raise ValueError(
            f"Banco PM2.5 sem linhas para regClassID={sourcebin_token}, "
            f"yy={yy}, polProcessID={polProcessID}"
        )

    # The updated PM2.5 banks contain more than one fuel type for the same
    # regClass/yy (e.g. 02=diesel and 03=CNG). Keep only the configured fuel.
    parsed_fuel = t["sourceBinID"].apply(extract_sourcebin_fields)
    t["_fuelType_extr"] = parsed_fuel.apply(lambda x: x[0])
    t = t.loc[t["_fuelType_extr"] == fuelTypeID].drop(columns=["_fuelType_extr"]).copy()
    if t.empty:
        raise ValueError(
            f"Banco PM2.5 sem linhas para fuelTypeID={fuelTypeID}, "
            f"regClassID={sourcebin_token}, yy={yy}, polProcessID={polProcessID}"
        )

    # Select the MOVES age group of the vehicle.
    t = t.loc[t["ageGroupID"] == ageGroupID].copy()
    if t.empty:
        raise ValueError(
            f"Banco PM2.5 sem linhas para fuelTypeID={fuelTypeID}, "
            f"regClassID={sourcebin_token}, yy={yy}, "
            f"ageGroupID={ageGroupID}, polProcessID={polProcessID}"
        )

    opmode_offset_by_yy = {
        20: 1900,
        30: 2000,
        31: 2000,
        32: 2000,
        35: 2100,
        36: 2100,
        40: 2100,
    }
    opmode_offset = opmode_offset_by_yy.get(yy)
    if opmode_offset is not None:
        prefixed = t["opModeID"].between(opmode_offset, opmode_offset + 40)
        t.loc[prefixed, "opModeID"] -= opmode_offset

    rate_counts = t.groupby("opModeID")["adjustedRate_g_per_hr"].nunique()
    conflicting_modes = rate_counts.loc[rate_counts > 1].index
    if len(conflicting_modes):
        details = (
            t.loc[
                t["opModeID"].isin(conflicting_modes),
                ["sourceBinID", "opModeID", "adjustedRate_g_per_hr"],
            ]
            .sort_values(["opModeID", "sourceBinID"])
            .to_string(index=False)
        )
        raise ValueError(
            "Banco PM2.5 possui taxas distintas para o mesmo opModeID "
            f"(polProcessID={polProcessID}, yy={yy}, ageGroupID={ageGroupID}, "
            f"fuelTypeID={fuelTypeID}):\n{details}"
        )

    rates = t.drop_duplicates(subset=["opModeID"])[
        ["opModeID", "adjustedRate_g_per_hr"]
    ].rename(columns={"adjustedRate_g_per_hr": "rate_g_per_hr"})
    rates["opModeID"] = pd.to_numeric(rates["opModeID"], errors="raise").astype(int)
    rates["rate_g_per_hr"] = pd.to_numeric(rates["rate_g_per_hr"], errors="raise").astype(float)

    return rates


# ==========================================================
# Bank III energy adjustment factor
# ==========================================================
def extract_bank3_adjustment_factor(
    banco3: pd.DataFrame,
    *,
    model_year: int,
    polProcessID: int = 9101,
    sourceTypeID: Optional[int] = None,
    regClassID: Optional[int] = None,
    fuelTypeID: Optional[int] = None,
    strict: bool = True,
    default_before_year: int = 2021,  # <- REGRA: antes disso, fator=1
) -> float:
    my = int(model_year)
    if my < int(default_before_year):
        return 1.0

    required = {"polProcessID", "beginModelYearID", "endModelYearID", "emissionRateAdjustment"}
    missing = required - set(banco3.columns)
    if missing:
        raise ValueError(f"Bank III is missing required columns: {sorted(missing)}")

    t = banco3.copy()
    t["polProcessID"] = pd.to_numeric(t["polProcessID"], errors="raise").astype(int)
    t["beginModelYearID"] = pd.to_numeric(t["beginModelYearID"], errors="raise").astype(int)
    t["endModelYearID"] = pd.to_numeric(t["endModelYearID"], errors="raise").astype(int)
    t["emissionRateAdjustment"] = pd.to_numeric(t["emissionRateAdjustment"], errors="raise").astype(float)

    t = t[t["polProcessID"] == int(polProcessID)].copy()
    if t.empty:
        if strict:
            raise ValueError(f"Banco III vazio para polProcessID={polProcessID} (modelYear={my})")
        return 1.0

    if sourceTypeID is not None and "sourceTypeID" in t.columns:
        t["sourceTypeID"] = pd.to_numeric(t["sourceTypeID"], errors="raise").astype(int)
        t = t[t["sourceTypeID"] == int(sourceTypeID)].copy()

    if regClassID is not None and "regClassID" in t.columns:
        t["regClassID"] = pd.to_numeric(t["regClassID"], errors="raise").astype(int)
        t = t[t["regClassID"] == int(regClassID)].copy()

    if fuelTypeID is not None and "fuelTypeID" in t.columns:
        t["fuelTypeID"] = pd.to_numeric(t["fuelTypeID"], errors="raise").astype(int)
        t = t[t["fuelTypeID"] == int(fuelTypeID)].copy()

    if t.empty:
        if strict:
            raise ValueError(
                f"Bank III has no rows after filters (polProcessID={polProcessID}, sourceTypeID={sourceTypeID}, regClassID={regClassID}, fuelTypeID={fuelTypeID})"
            )
        return 1.0

    sel = t[(t["beginModelYearID"] <= my) & (my <= t["endModelYearID"])].copy()
    if sel.empty:
        if strict:
            raise ValueError(f"Banco III: nenhum ajuste para modelYear={my} (polProcessID={polProcessID})")
        return 1.0

    sel["_span"] = sel["endModelYearID"] - sel["beginModelYearID"]
    sel = sel.sort_values(["_span", "beginModelYearID"]).drop(columns=["_span"])

    if strict and len(sel) > 1:
        raise ValueError(f"Bank III has multiple overlapping rows for modelYear={my}. Rows={len(sel)}")

    f = float(sel.iloc[0]["emissionRateAdjustment"])
    if strict and f <= 0:
        raise ValueError(f"Bank III has an invalid emissionRateAdjustment (<=0): {f}")

    return f


# ==========================================================
# NOx humidity adjustment (diesel Eq 3-2) a partir de RH%
# ==========================================================
def _sat_vapor_pressure_kpa(T_c: float) -> float:
    # Magnus-Tetens (aprox 0–50°C)
    return 0.61094 * math.exp((17.625 * float(T_c)) / (float(T_c) + 243.04))


def _water_mole_fraction_from_rh(T_c: float, rh_fraction: float, P_kpa: float = 101.325) -> float:
    rh = float(rh_fraction)
    rh = min(max(rh, 0.0), 1.0)
    P_kpa = float(P_kpa)
    if P_kpa <= 0:
        raise ValueError(f"PRESSURE_KPA invalida (<=0): {P_kpa}")

    es = _sat_vapor_pressure_kpa(float(T_c))  # kPa
    e = rh * es  # kPa
    if e >= P_kpa * 0.999999:
        e = P_kpa * 0.999999
    # MOVES A6: diesel usa fracao molar de H2O no ar (nH2O / n_ar_total).
    return float(e / P_kpa)


def humidity_factor_K_diesel_from_rh(
    *,
    temp_k: float,
    rh_fraction: float,
    pressure_pa: float,
    A: float = 9.953,
    B: float = 0.832,
    x_min: float = 0.002,
    x_max: float = 0.035,
) -> float:
    """
    Diesel (Eq 3-2): 1/K = A*x_H2O + B
    - RH% + TempF + pressure => x_H2O (molar fraction) => clamp(x) => K
    Return only K to keep output changes minimal.
    """
    T_c = float(temp_k) - 273.15
    P_kpa = float(pressure_pa) / 1000.0

    x = _water_mole_fraction_from_rh(T_c, rh_fraction, P_kpa=float(P_kpa))
    x = min(max(float(x), float(x_min)), float(x_max))

    denom = float(A) * x + float(B)
    if denom <= 0:
        raise ValueError(f"Invalid denominator in 1/K: {denom}")
    K = 1.0 / denom
    if K <= 0:
        raise ValueError(f"Invalid K: {K}")
    return float(K)


# ==========================================================
# RatesPack + fast calculation (OMD x rates) including GHG
# ==========================================================
# Parte 5: rates e integracao final
# Preparacao dos bancos e integracao final das emissoes.


@dataclass(frozen=True)
class RatesPack:
    bank1_rates: pd.DataFrame  # opModeID, polProcessID, rate_g_per_hr
    bank2_energy_9101: pd.DataFrame  # opModeID, rate_kj_per_hr
    bank2_n2o_601: pd.DataFrame  # opModeID, rate_g_per_hr
    bank4_elemental_carbon: pd.DataFrame  # opModeID, rate_g_per_hr
    bank5_non_elemental_carbon: pd.DataFrame  # opModeID, rate_g_per_hr

    energy_adjustment_factor: float  # Banco III (aplica somente energia 9101)

    ch4_thc_ratio: float  # FIXO
    carbon_g_per_kj: float
    oxidation_frac: float


def build_rates_pack(
    bancodepesquisaI_Nox_THC_CO: pd.DataFrame,
    bancodepesquisaII_energia_n2o: pd.DataFrame,
    bancodepesquisaIII_taxadeajuste: pd.DataFrame,
    bancodepesquisaIV_carbono_elementar: pd.DataFrame,
    bancodepesquisaV_carbono_nao_elementar: pd.DataFrame,
    cfg: Dict[str, Any],
    *,
    sourcebin_token: str = "48",
    strict_unique_rates: bool = True,
    agg_if_multiple: str = "mean",
    bank2_agg_sourcebin: str = "mean",
    strict_bank3: bool = True,
) -> RatesPack:
    """Prepare the reference-rate bundle used by aggregate emissions integration."""
    yy = int(cfg["yy"])
    yy_extended = int(cfg["yy_extended"])

    r1 = rates_bank1_pol(
        bancodepesquisaI_Nox_THC_CO,
        cfg,
        sourcebin_token=sourcebin_token,
        strict_unique_rates=strict_unique_rates,
        agg_if_multiple=agg_if_multiple,
    )

    e9101 = bank2_rates_by_opmode(
        bancodepesquisaII_energia_n2o,
        polProcessID=9101,
        sourcebin_yy=yy_extended,
        sourcebin_token=sourcebin_token,
        agg_sourcebin=bank2_agg_sourcebin,
        strict=True,
    ).rename(columns={"rate_per_hr": "rate_kj_per_hr"})

    n601 = bank2_rates_by_opmode(
        bancodepesquisaII_energia_n2o,
        polProcessID=601,
        sourcebin_yy=yy_extended,
        sourcebin_token=sourcebin_token,
        agg_sourcebin=bank2_agg_sourcebin,
        strict=True,
    ).rename(columns={"rate_per_hr": "rate_g_per_hr"})

    elemental_carbon = pm25_rates_by_opmode(
        bancodepesquisaIV_carbono_elementar,
        cfg,
        polProcessID=11201,
        sourcebin_token=sourcebin_token,
    )

    non_elemental_carbon = pm25_rates_by_opmode(
        bancodepesquisaV_carbono_nao_elementar,
        cfg,
        polProcessID=11801,
        sourcebin_token=sourcebin_token,
    )

    adj = extract_bank3_adjustment_factor(
        bancodepesquisaIII_taxadeajuste,
        model_year=int(cfg["ano_fabricacao"]),
        polProcessID=9101,
        sourceTypeID=int(cfg.get("sourceTypeID", 42)),
        regClassID=int(cfg.get("regClassID", 48)),
        fuelTypeID=int(cfg.get("fuelTypeID", 2)),
        strict=strict_bank3,
    )

    ratio = float(cfg.get("CH4THC_RATIO_FIXED", 0.38))
    if ratio < 0:
        raise ValueError("CH4THC_RATIO_FIXED negativo.")

    return RatesPack(
        bank1_rates=r1,
        bank2_energy_9101=e9101,
        bank2_n2o_601=n601,
        bank4_elemental_carbon=elemental_carbon,
        bank5_non_elemental_carbon=non_elemental_carbon,
        energy_adjustment_factor=float(adj),
        ch4_thc_ratio=ratio,
        carbon_g_per_kj=float(cfg["carbon_g_per_kj"]),
        oxidation_frac=float(cfg["oxidation_frac"]),
    )


def _co2_from_energy_kj(energy_kj: float, rp: RatesPack) -> float:
    return float(energy_kj) * rp.carbon_g_per_kj * rp.oxidation_frac * (44.0 / 12.0)


def integrate_kinematic_profile_emissions_with_ghg(
    df_perfil_cinematico: pd.DataFrame,
    rates_pack: RatesPack,
    *,
    cfg: Optional[Dict[str, Any]] = None,
    strict: bool = True,
) -> Dict[str, float]:
    """Integrate emissions and greenhouse gases across a kinematic profile."""
    if df_perfil_cinematico is None or df_perfil_cinematico.empty:
        return {}

    met = metrics_from_kinematic_profile(df_perfil_cinematico)
    SHO_h = float(met["SHO_h"])
    dist_m = float(met["distance_m"])
    dist_mi = float(met["distance_mi"])
    if dist_mi <= 0:
        raise ValueError("distance_mi <= 0")

    df_omd = omd_from_kinematic_profile(df_perfil_cinematico)

    out: Dict[str, float] = {
        "SHO_h": SHO_h,
        "distance_m": dist_m,
        "distance_mi": dist_mi,
        "v_avg_mph_timeweighted": float(met["v_avg_mph_timeweighted"]),
        "v_avg_mph_from_dist_time": float(met["v_avg_mph_from_dist_time"]),
    }

    # ---- Banco I ----
    r1 = rates_pack.bank1_rates
    df_pol = df_omd.merge(r1, on="opModeID", how="left")
    if strict and df_pol["rate_g_per_hr"].isna().any():
        falt = df_pol.loc[df_pol["rate_g_per_hr"].isna(), "opModeID"].unique().tolist()
        raise ValueError(f"Banco I sem rate_g_per_hr para opModeID: {falt}")

    df_pol = df_pol.dropna(subset=["rate_g_per_hr"]).copy()
    if not df_pol.empty:
        df_pol["contrib_gph"] = df_pol["opModeFraction"].astype(float) * df_pol["rate_g_per_hr"].astype(float)
        resumo = (
            df_pol.groupby("polProcessID", as_index=False)["contrib_gph"]
            .sum()
            .rename(columns={"contrib_gph": "rate_avg_gph"})
        )
        for _, r in resumo.iterrows():
            pp = int(r["polProcessID"])
            name = POLPROCESS_MAP.get(pp, str(pp))
            rate_gph = float(r["rate_avg_gph"])
            total_g = rate_gph * SHO_h
            _set_mass_emission_metrics(out, name, total_g, sho_h=SHO_h, dist_m=dist_m, dist_mi=dist_mi)

    # ---- NOx humidity adjustment (diesel, fixed scenario RH%) ----
    # Apply only to existing keys instead of creating new ones.
    if "NOx_g" in out:
        # Scenario defaults, without relying on cfg here.
        temp_k = float((cfg or {}).get("TEMP_K", 298.15))
        rh_frac = float((cfg or {}).get("REL_HUMIDITY_FRAC", 0.30))
        pressure_pa = float((cfg or {}).get("PRESSURE_PA", 101325.0))

        # Optional: if df_perfil_cinematico.attrs sets these values elsewhere, honor them.
        try:
            if hasattr(df_perfil_cinematico, "attrs"):
                temp_k = float(df_perfil_cinematico.attrs.get("TEMP_K", temp_k))
                rh_frac = float(df_perfil_cinematico.attrs.get("REL_HUMIDITY_FRAC", rh_frac))
                pressure_pa = float(df_perfil_cinematico.attrs.get("PRESSURE_PA", pressure_pa))
        except Exception:
            pass

        nox_factor = humidity_factor_K_diesel_from_rh(
            temp_k=temp_k,
            rh_fraction=rh_frac,
            pressure_pa=pressure_pa,
        )

        out["NOx_g"] = float(out["NOx_g"]) * nox_factor
        if "NOx_gph" in out:
            out["NOx_gph"] = float(out["NOx_gph"]) * nox_factor
        if "NOx_gpm" in out:
            out["NOx_gpm"] = float(out["NOx_gpm"]) * nox_factor
        if "NOx_gmi" in out:
            out["NOx_gmi"] = float(out["NOx_gmi"]) * nox_factor
        if "NOx_g/h" in out:
            out["NOx_g/h"] = float(out["NOx_g/h"]) * nox_factor
        if "NOx_g/m" in out:
            out["NOx_g/m"] = float(out["NOx_g/m"]) * nox_factor
        if "NOx_g/mi" in out:
            out["NOx_g/mi"] = float(out["NOx_g/mi"]) * nox_factor

    # ---- Banco II energia 9101 -> CO2 ----
    e9101 = rates_pack.bank2_energy_9101
    df_e = df_omd.merge(e9101, on="opModeID", how="left")
    if strict and df_e["rate_kj_per_hr"].isna().any():
        falt = df_e.loc[df_e["rate_kj_per_hr"].isna(), "opModeID"].unique().tolist()
        raise ValueError(f"Banco II (9101) sem rate_kj_per_hr para opModeID: {falt}")
    df_e = df_e.dropna(subset=["rate_kj_per_hr"]).copy()

    energy_rate_kjph_base = float((df_e["opModeFraction"].astype(float) * df_e["rate_kj_per_hr"].astype(float)).sum())

    adj = float(rates_pack.energy_adjustment_factor)
    if strict and adj <= 0:
        raise ValueError(f"Invalid energy_adjustment_factor (<=0): {adj}")

    energy_rate_kjph = float(energy_rate_kjph_base * adj)

    energy_kj = energy_rate_kjph * SHO_h
    co2_g = _co2_from_energy_kj(energy_kj, rates_pack)

    out["ENERGY_kJ"] = float(energy_kj)
    out["ENERGY_kJph"] = float(energy_rate_kjph)
    out["ENERGY_kJph_base"] = float(energy_rate_kjph_base)
    out["ENERGY_adjustment_factor"] = float(adj)


    _set_mass_emission_metrics(out, "CO2_g", co2_g, sho_h=SHO_h, dist_m=dist_m, dist_mi=dist_mi)

    # ---- N2O (601) ----
    n601 = rates_pack.bank2_n2o_601
    df_n = df_omd.merge(n601, on="opModeID", how="left")
    if strict and df_n["rate_g_per_hr"].isna().any():
        falt = df_n.loc[df_n["rate_g_per_hr"].isna(), "opModeID"].unique().tolist()
        raise ValueError(f"Banco II (601) sem rate_g_per_hr para opModeID: {falt}")
    df_n = df_n.dropna(subset=["rate_g_per_hr"]).copy()

    n2o_rate_gph = float((df_n["opModeFraction"].astype(float) * df_n["rate_g_per_hr"].astype(float)).sum())
    n2o_g = n2o_rate_gph * SHO_h

    _set_mass_emission_metrics(out, "N2O_g", n2o_g, sho_h=SHO_h, dist_m=dist_m, dist_mi=dist_mi)

    # ---- Banks IV/V: PM2.5 = Elemental Carbon + NonECPM ----
    # Bank IV/V rates were already filtered by extended yy and ageGroupID in build_rates_pack().
    ec = rates_pack.bank4_elemental_carbon
    df_ec = df_omd.merge(ec, on="opModeID", how="left")
    if strict and df_ec["rate_g_per_hr"].isna().any():
        falt = df_ec.loc[df_ec["rate_g_per_hr"].isna(), "opModeID"].unique().tolist()
        raise ValueError(f"Banco IV sem rate_g_per_hr para opModeID: {falt}")
    df_ec = df_ec.dropna(subset=["rate_g_per_hr"]).copy()
    elemental_carbon_rate_gph = float(
        (df_ec["opModeFraction"].astype(float) * df_ec["rate_g_per_hr"].astype(float)).sum()
    )

    nec = rates_pack.bank5_non_elemental_carbon
    df_nec = df_omd.merge(nec, on="opModeID", how="left")
    if strict and df_nec["rate_g_per_hr"].isna().any():
        falt = df_nec.loc[df_nec["rate_g_per_hr"].isna(), "opModeID"].unique().tolist()
        raise ValueError(f"Banco V sem rate_g_per_hr para opModeID: {falt}")
    df_nec = df_nec.dropna(subset=["rate_g_per_hr"]).copy()
    non_elemental_carbon_rate_gph = float(
        (df_nec["opModeFraction"].astype(float) * df_nec["rate_g_per_hr"].astype(float)).sum()
    )

    # Running-exhaust PM2.5 is computed from tailpipe EC + NonECPM only.
    pm25_tailpipe_rate_gph = float(elemental_carbon_rate_gph + non_elemental_carbon_rate_gph)
    pm25_rate_gph = float(pm25_tailpipe_rate_gph)
    elemental_carbon_g = float(elemental_carbon_rate_gph * SHO_h)
    non_elemental_carbon_g = float(non_elemental_carbon_rate_gph * SHO_h)

    _set_mass_emission_metrics(
        out,
        "EC_g",
        elemental_carbon_g,
        sho_h=SHO_h,
        dist_m=dist_m,
        dist_mi=dist_mi,
    )
    _set_mass_emission_metrics(
        out,
        "NonECPM_g",
        non_elemental_carbon_g,
        sho_h=SHO_h,
        dist_m=dist_m,
        dist_mi=dist_mi,
    )
    pm25_g = float(elemental_carbon_g + non_elemental_carbon_g)

    # Diagnostic outputs are useful when validating against MOVES.
    out["PM2.5_tailpipe_gph"] = float(pm25_tailpipe_rate_gph)
    out["PM2.5_rate_gph"] = float(pm25_rate_gph)

    _set_mass_emission_metrics(
        out,
        "PM2.5_g",
        pm25_g,
        sho_h=SHO_h,
        dist_m=dist_m,
        dist_mi=dist_mi,
    )

    # ---- CH4 via THC (FIXO) ----
    thc_g = float(out.get("THC_g", 0.0))
    ch4_g = float(thc_g * float(rates_pack.ch4_thc_ratio))

    out["HC_g"] = thc_g
    if "THC_gph" in out:
        out["HC_gph"] = float(out["THC_gph"])
    if "THC_gpm" in out:
        out["HC_gpm"] = float(out["THC_gpm"])
    if "THC_gmi" in out:
        out["HC_gmi"] = float(out["THC_gmi"])
    if "THC_g/h" in out:
        out["HC_g/h"] = float(out["THC_g/h"])
    if "THC_g/m" in out:
        out["HC_g/m"] = float(out["THC_g/m"])
    if "THC_g/mi" in out:
        out["HC_g/mi"] = float(out["THC_g/mi"])
    _set_mass_emission_metrics(out, "CH4_g", ch4_g, sho_h=SHO_h, dist_m=dist_m, dist_mi=dist_mi)

    # ---- CO2eq ----
    co2eq_g = float(co2_g + GWP_CH4_FIXED * ch4_g + GWP_N2O_FIXED * n2o_g)

    _set_mass_emission_metrics(out, "CO2eq_g", co2eq_g, sho_h=SHO_h, dist_m=dist_m, dist_mi=dist_mi)


    return out
