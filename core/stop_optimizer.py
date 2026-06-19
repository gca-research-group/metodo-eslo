# MODEL (ESLO subset: stop relocation + emission minimization):
# - Dynamic programming optimization on a discrete spatial grid.
# - Emissions evaluated from local launch profiles.
# - Objective based on CO2eq or normalized emissions.
#
# Implemented processing:
# - Stop extraction from route profiles.
# - Feasible candidate generation with spacing constraints.
# - Emission evaluation for candidate positions.
# - Coarse/fine optimization stages.
#
# Constraints:
# - Maximum stop displacement.
# - Minimum spacing between stops.
# - Optional fixed stops.
#
# Outputs:
# - Optimized stop positions.
# - Baseline vs optimized emissions.
# - CSV reporting utilities.
#
# Main pipeline:
#   route profile -> candidate grid -> emission evaluation
#                 -> DP optimization -> reporting
# ==========================================================

from __future__ import annotations

"""Discrete stop optimization utilities for route relocation and reporting."""

import math
import os
from typing import Dict, Any, List, Tuple, Optional

import pandas as pd

from core.emission import (
    generate_kinematic_launch_profile,
    integrate_kinematic_profile_emissions_with_ghg,
)
from core.track_elevation import CUMULATIVE_DISTANCE_COL, NAME_COL

MI_PER_M = 1.0 / 1609.344

CO2EQ_KEY_ALIASES = {
    "CO2e_g": "CO2eq_g",
}

STOP_NAME_PATTERN = r"Stop|Parada"
FIXED_STOP_NAME_PATTERN = r"FixedStop|Fixed Stop|Fixa"

# optimizer_config


# ==========================================================
# Environment configuration
# ==========================================================
def load_config() -> dict:
    """Load optimization settings from environment variables."""
    def _normalize_co2eq_key(key: str) -> str:
        return CO2EQ_KEY_ALIASES.get(str(key).strip(), str(key).strip())

    def _req_float(k: str) -> float:
        v = os.getenv(k)
        if v is None or str(v).strip() == "":
            raise KeyError(f"Missing environment variable: {k}")
        return float(v)

    def _opt_bool(k: str, default: bool) -> bool:
        v = os.getenv(k)
        if v is None or str(v).strip() == "":
            return default
        return str(v).strip().lower() not in ("0", "false", "no")

    def _req_bool(k: str) -> bool:
        v = os.getenv(k)
        if v is None or str(v).strip() == "":
            raise KeyError(f"Missing environment variable: {k}")
        return str(v).strip().lower() not in ("0", "false", "no")

    def _req_str(k: str) -> str:
        v = os.getenv(k)
        if v is None or str(v).strip() == "":
            raise KeyError(f"Missing environment variable: {k}")
        return str(v).strip()

    def _req_first_str(*keys: str) -> str:
        for key in keys:
            v = os.getenv(key)
            if v is not None and str(v).strip() != "":
                return str(v).strip()
        raise KeyError(f"Missing environment variable. Tried keys: {list(keys)}")

    def _req_first_float(*keys: str) -> float:
        for key in keys:
            v = os.getenv(key)
            if v is not None and str(v).strip() != "":
                return float(v)
        raise KeyError(f"Missing environment variable. Tried keys: {list(keys)}")

    coarse_step = _req_first_float("STOP_STEP_M", "STEP_PARADAS")
    fine_step = _req_first_float("STOP_FINE_STEP_M", "STEP_PARADAS_FINE")

    return {
        "MIN_DIST": _req_first_float("MIN_STOP_SPACING_M", "DISTANCIA_MINIMA_ENTRE_PARADAS"),
        "MAX_DESLOC": _req_first_float("MAX_STOP_SHIFT_M", "MAX_DESLOCAMENTO_PARADAS"),
        "STEP_PARADAS": coarse_step,
        "STEP_PARADAS_FINE": fine_step,
        "TWO_STAGE_OPT": _req_bool("TWO_STAGE_OPT"),
        "ALPHA_LOCAL": _req_float("ALPHA_LOCAL"),
        "LAMBDA_LOCAL": _req_float("LAMBDA_LOCAL"),
        "CO2EQ_KEY": _normalize_co2eq_key(_req_first_str("CO2EQ_KEY", "CO2E_KEY")),

        "DIST_BEFORE_M": _req_float("DIST_BEFORE_M"),
        "DIST_AFTER_M": _req_float("DIST_AFTER_M"),

        "ALLOW_PARTIAL_WINDOW": _req_bool("ALLOW_PARTIAL_WINDOW"),

        # abs_g | g_per_m
        "OBJ_MODE": _req_str("OBJ_MODE"),

        # Optional safeguard against degenerate windows.
        "MIN_WINDOW_M": _req_float("MIN_WINDOW_M"),

        # ---- performance/memory ----
        # Dynamic programming does not need to keep the full profile.
        "EMIS_RETURN_PERFIL": _opt_bool("EMIS_RETURN_PERFIL", False),
        # "lite" caches scalars only; "full" also stores __df_perfil_cinematico__.
        "EMIS_CACHE_MODE": _req_str("EMIS_CACHE_MODE"),
    }


# optimizer_core

# ==========================================================
# Stop extraction
# ==========================================================
def extract_stops(route_profile: pd.DataFrame) -> List[Dict[str, Any]]:
    """Extract stop candidates from the processed route profile."""
    if route_profile is None or route_profile.empty:
        raise ValueError("route_profile is empty or None in extract_stops.")
    if NAME_COL not in route_profile.columns:
        raise KeyError(f"route_profile is missing the '{NAME_COL}' column.")
    if CUMULATIVE_DISTANCE_COL not in route_profile.columns:
        raise KeyError(f"route_profile is missing the '{CUMULATIVE_DISTANCE_COL}' column.")

    name = route_profile[NAME_COL].astype(str)
    mask_stop = name.str.contains(STOP_NAME_PATTERN, case=False, na=False, regex=True)
    if not mask_stop.any():
        raise ValueError(
            f"No stops were found because '{NAME_COL}' does not contain 'Stop' or 'Parada'."
        )

    dfp = route_profile.loc[mask_stop, [NAME_COL, CUMULATIVE_DISTANCE_COL]].copy()
    dfp["is_fixed"] = dfp[NAME_COL].str.contains(FIXED_STOP_NAME_PATTERN, case=False, na=False, regex=True)

    stops: List[Dict[str, Any]] = []
    for i, row in dfp.reset_index(drop=True).iterrows():
        stops.append(
            {
                "id": int(i),
                "name": str(row[NAME_COL]),
                "s0": float(row[CUMULATIVE_DISTANCE_COL]),
                "is_fixed": bool(row["is_fixed"]),
            }
        )

    stops.sort(key=lambda p: float(p["s0"]))
    return stops


# ==========================================================
# Utilities
# ==========================================================
def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def _effective_window(s: float, geometry: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[float, float]:
    """Return the effective backward and forward distances allowed at ``s``."""
    s_min = float(geometry["s_min"])
    s_max = float(geometry["s_max"])
    db = float(cfg["DIST_BEFORE_M"])
    da = float(cfg["DIST_AFTER_M"])

    before_eff = min(db, max(0.0, float(s) - s_min))
    after_eff = min(da, max(0.0, s_max - float(s)))
    return before_eff, after_eff


def _candidate_allowed(s: float, geometry: Dict[str, Any], cfg: Dict[str, Any]) -> bool:
    """
    If ALLOW_PARTIAL_WINDOW is False, require a full window.
    If it is True, accept partial coverage as long as a minimum total distance exists.
    """
    min_win = float(cfg.get("MIN_WINDOW_M", 1.0))
    if bool(cfg.get("ALLOW_PARTIAL_WINDOW", True)):
        b, a = _effective_window(s, geometry, cfg)
        return (b + a) >= min_win
    else:
        s_min = float(geometry["s_min"])
        s_max = float(geometry["s_max"])
        db = float(cfg["DIST_BEFORE_M"])
        da = float(cfg["DIST_AFTER_M"])
        return (s - db) >= s_min - 1e-9 and (s + da) <= s_max + 1e-9


def snap_grid(x: float, step: float) -> float:
    if step <= 0:
        return float(x)
    return round(float(x) / float(step)) * float(step)


def _grid_range(low: float, high: float, step: float) -> List[float]:
    if step <= 0:
        raise ValueError("step must be > 0 for the discrete grid.")

    lo = snap_grid(low, step)
    hi = snap_grid(high, step)

    if lo < low - 1e-9:
        lo += step
    if hi > high + 1e-9:
        hi -= step

    if lo > hi + 1e-12:
        return []

    n = int(math.floor((hi - lo) / step + 1e-12)) + 1
    return [lo + k * step for k in range(n)]


# ==========================================================
# Stop bounds
# ==========================================================
def get_stop_bounds(p: Dict[str, Any], geometry: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[float, float]:
    s_min = float(geometry["s_min"])
    s_max = float(geometry["s_max"])
    max_desloc = float(cfg["MAX_DESLOC"])

    s0 = _clamp(float(p["s0"]), s_min, s_max)
    is_fixed = bool(p.get("is_fixed", False))

    if is_fixed:
        low = high = s0
    else:
        low = s0 - max_desloc
        high = s0 + max_desloc

    low = max(low, s_min)
    high = min(high, s_max)

    if not bool(cfg.get("ALLOW_PARTIAL_WINDOW", True)):
        db = float(cfg["DIST_BEFORE_M"])
        da = float(cfg["DIST_AFTER_M"])
        low = max(low, s_min + db)
        high = min(high, s_max - da)

    if low > high:
        raise ValueError(f"Stop {p.get('id')} is infeasible because low>high after applying bounds.")

    return low, high


def _build_stop_grid(
    p: Dict[str, Any],
    geometry: Dict[str, Any],
    cfg: Dict[str, Any],
    step: float,
    *,
    center: Optional[float] = None,
    radius: Optional[float] = None,
) -> List[float]:
    low, high = get_stop_bounds(p, geometry, cfg)

    if center is not None:
        radius_eff = 0.0 if radius is None else max(0.0, float(radius))
        low = max(low, float(center) - radius_eff)
        high = min(high, float(center) + radius_eff)

    if low > high + 1e-12:
        return []

    grid = _grid_range(low, high, step)
    grid = [float(s) for s in grid if _candidate_allowed(float(s), geometry, cfg)]

    anchors = [float(p["s0"])]
    if center is not None:
        anchors.append(float(center))

    for anchor in anchors:
        if low - 1e-9 <= anchor <= high + 1e-9 and _candidate_allowed(anchor, geometry, cfg):
            grid.append(anchor)

    return sorted(set(grid))


# ==========================================================
# Objective function
# ==========================================================
def _objective_from_emissions(emis: Dict[str, Any], cfg: Dict[str, Any]) -> float:
    """
    Return the scalar objective minimized by the optimizer.
    


    """
    key = CO2EQ_KEY_ALIASES.get(str(cfg.get("CO2EQ_KEY", "CO2eq_g")), str(cfg.get("CO2EQ_KEY", "CO2eq_g")))
    if key not in emis:
        raise KeyError(f"Objective key '{key}' was not found in the emissions output. Check CO2EQ_KEY.")
    g = float(emis[key])

    mode = str(cfg.get("OBJ_MODE", "g_per_m")).strip().lower()
    if mode == "abs_g":
        return g

    if mode == "g_per_m":
        k_gpm = key.replace("_g", "_gpm") if key.endswith("_g") else f"{key}_gpm"
        if k_gpm in emis:
            v = float(emis[k_gpm])
            if math.isfinite(v):
                return v
        return float("inf")

    # Compatibility path for the legacy miles-based objective, kept only when explicitly requested.
    dist_mi: Optional[float] = None

    if "distance_mi" in emis:
        try:
            dist_mi = float(emis["distance_mi"])
        except Exception:
            dist_mi = None

    if dist_mi is None or dist_mi <= 1e-12:
        # Fallback: use the effective window distance and convert it to miles.
        dist_m = float(emis.get("__dist_m__", 0.0))
        if dist_m > 1e-6:
            dist_mi = dist_m * MI_PER_M

    if dist_mi is None or dist_mi <= 1e-12:
        return float("inf")

    return g / dist_mi


# ==========================================================
# Candidate emissions
# ==========================================================
def emissions_from_stop(
    si: float,
    geometry: Dict[str, Any],
    template: pd.DataFrame,
    rates_pack,
    cfg: Dict[str, Any],
    *,
    stop_id: Optional[int] = None,
    stop_name: Optional[str] = None,
    cache: Optional[Dict[Tuple[Any, float, float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute emissions for one stop position using the configured cache strategy."""
    s = float(si)

    if not _candidate_allowed(s, geometry, cfg):
        return {"__invalid__": True, "__dist_m__": 0.0}

    before_eff, after_eff = _effective_window(s, geometry, cfg)
    eff_dist_m = float(before_eff + after_eff)

    # Robust key based on the discrete grid index.
    step = float(cfg.get("STEP_PARADAS", 1.0))
    if step <= 0:
        step = 1.0
    k_grid = int(round(s / step))
    ckey = (float(step), k_grid, float(before_eff), float(after_eff))

    # Backward-compatible lookup for older cache key layouts.
    legacy_key = (float(s), float(before_eff), float(after_eff))
    stage_legacy_key = (k_grid, float(before_eff), float(after_eff))

    if cache is not None:
        if ckey in cache:
            return cache[ckey]
        if stage_legacy_key in cache:
            return cache[stage_legacy_key]
        if legacy_key in cache:
            return cache[legacy_key]

    df_perfil_cinematico = generate_kinematic_launch_profile(
        s_parada_2d=float(s),
        geometry=geometry,
        template=template,
        cfg=cfg,
        dist_before_m=float(before_eff),
        dist_after_m=float(after_eff),
        stop_id=stop_id,
        stop_name=stop_name,
    )

    cache_mode = str(cfg.get("EMIS_CACHE_MODE", "lite")).strip().lower()
    return_profile = bool(cfg.get("EMIS_RETURN_PERFIL", False))
    want_profile = return_profile or (cache_mode == "full")

    if df_perfil_cinematico is None or df_perfil_cinematico.empty:
        res = {
            "__invalid__": True,
            "__dist_m__": eff_dist_m,
            "__before_eff__": float(before_eff),
            "__after_eff__": float(after_eff),
        }
        if want_profile:
            res["__df_perfil_cinematico__"] = (
                df_perfil_cinematico if df_perfil_cinematico is not None else pd.DataFrame()
            )
        if cache is not None:
            cache[ckey] = res
        return res

    # Store the effective distance in attrs so the aggregate profile metrics can reuse it.
    df_perfil_cinematico.attrs["effective_window_m"] = eff_dist_m

    res = integrate_kinematic_profile_emissions_with_ghg(df_perfil_cinematico, rates_pack, cfg=cfg, strict=True)

    # Minimal metadata always returned.
    res["__invalid__"] = False
    res["__dist_m__"] = eff_dist_m
    res["__before_eff__"] = float(before_eff)
    res["__after_eff__"] = float(after_eff)

    # Scalar objective consumed by dynamic programming.
    try:
        res["__obj__"] = float(_objective_from_emissions(res, cfg))
    except Exception:
        res["__obj__"] = float("nan")

    if want_profile:
        res["__df_perfil_cinematico__"] = df_perfil_cinematico  

    if cache is not None:
        cache[ckey] = res

    return res


# ==========================================================
# Dynamic programming
# ==========================================================
def _optimize_dp_co2eq_stage(
    stops: List[Dict[str, Any]],
    geometry: Dict[str, Any],
    template: pd.DataFrame,
    rates_pack,
    cfg: Dict[str, Any],
    *,
    step: float,
    centers: Optional[List[float]] = None,
    refine_radius_m: Optional[float] = None,
    emis_cache: Optional[Dict[Tuple[Any, float, float], Dict[str, Any]]] = None,
) -> Tuple[List[float], float]:
    """
    Run globally optimal dynamic programming on the discrete stop grid.



    """
    if step <= 0:
        raise ValueError("The grid step must be > 0.")
    min_dist = float(cfg["MIN_DIST"])
    if min_dist < 0:
        raise ValueError("MIN_DIST must be >= 0.")
    if not stops:
        return [], 0.0

    alpha = float(cfg["ALPHA_LOCAL"])
    lam = float(cfg["LAMBDA_LOCAL"])
    eps = 1e-12
    cfg_stage = {**cfg, "STEP_PARADAS": float(step)}

    n = len(stops)

    # ----------------------------------------------------------
    # 1) Build the candidate grid for each stop and always keep the baseline position.
    
    # ----------------------------------------------------------
    S: List[List[float]] = []
    for i, p in enumerate(stops):
        center = None if centers is None else float(centers[i])
        grid = _build_stop_grid(
            p,
            geometry,
            cfg_stage,
            step,
            center=center,
            radius=refine_radius_m,
        )
        if not grid:
            raise ValueError(f"Stop {p.get('id')} has no feasible candidates in the grid.")
        S.append(grid)

    # ----------------------------------------------------------
    # 2) Compute the baseline objective for each original stop position.
    # ----------------------------------------------------------
    c_base: List[float] = []
    for i, p in enumerate(stops):
        s0 = float(p["s0"])
        e0 = emissions_from_stop(
            s0, geometry, template, rates_pack, cfg_stage,
            stop_id=int(p.get("id", i)),
            stop_name=str(p.get("name", "")),
            cache=emis_cache,
        )
        if e0.get("__invalid__", False):
            c0 = float("inf")
        else:
            c0 = _objective_from_emissions(e0, cfg_stage)
        c_base.append(float(c0))

    # ----------------------------------------------------------
    # 3) Dynamic programming recurrence.
    # ----------------------------------------------------------
    INF = float("inf")
    dp_prev = [INF] * len(S[0])
    pred: List[List[Optional[int]]] = [[None] * len(S[i]) for i in range(n)]

    def _penalized_cost(i: int, s: float) -> float:
        p = stops[i]
        emis = emissions_from_stop(
            s, geometry, template, rates_pack, cfg_stage,
            stop_id=int(p.get("id", i)),
            stop_name=str(p.get("name", "")),
            cache=emis_cache,
        )
        if emis.get("__invalid__", False):
            return INF

        c = _objective_from_emissions(emis, cfg_stage)
        if not math.isfinite(c):
            return INF

        cb = c_base[i]
        if (not math.isfinite(cb)) or cb <= eps:
            return float(c)

        excess_ratio = max(0.0, (float(c) / cb) - (1.0 + alpha))
        penalized_cost = float(c) + lam * excess_ratio * cb
        return float(penalized_cost)

    # Initialize the first stop layer.
    for k, s in enumerate(S[0]):
        dp_prev[k] = _penalized_cost(0, float(s))
        pred[0][k] = None

    # Process the remaining stop layers.
    for i in range(1, n):
        dp_cur = [INF] * len(S[i])

        prefix_min = [INF] * len(dp_prev)
        prefix_arg: List[Optional[int]] = [None] * len(dp_prev)
        best_val = INF
        best_idx: Optional[int] = None
        for j, val in enumerate(dp_prev):
            if val < best_val:
                best_val = val
                best_idx = j
            prefix_min[j] = best_val
            prefix_arg[j] = best_idx

        prev_grid = S[i - 1]
        j = 0

        for k, s in enumerate(S[i]):
            limit = float(s) - min_dist
            while j < len(prev_grid) and float(prev_grid[j]) <= limit + 1e-12:
                j += 1
            j_star = j - 1
            if j_star < 0:
                continue

            base = prefix_min[j_star]
            if not math.isfinite(base):
                continue

            cpen = _penalized_cost(i, float(s))
            if not math.isfinite(cpen):
                continue

            dp_cur[k] = base + cpen
            pred[i][k] = prefix_arg[j_star]

        dp_prev = dp_cur

    best_J = min(dp_prev)
    if not math.isfinite(best_J):
        raise ValueError("There is no feasible solution under the current constraints.")

    k_best = int(min(range(len(dp_prev)), key=lambda k: dp_prev[k]))

    sol = [0.0] * n
    sol[n - 1] = float(S[n - 1][k_best])
    k = k_best
    for i in range(n - 1, 0, -1):
        k_prev = pred[i][k]
        if k_prev is None:
            raise RuntimeError("Dynamic-programming backtracking failed.")
        sol[i - 1] = float(S[i - 1][k_prev])
        k = k_prev

    return sol, float(best_J)


def optimize_dp_co2eq(
    stops: List[Dict[str, Any]],
    geometry: Dict[str, Any],
    template: pd.DataFrame,
    rates_pack,
    cfg: Dict[str, Any],
    *,
    emis_cache: Optional[Dict[Tuple[Any, float, float], Dict[str, Any]]] = None,
) -> Tuple[List[float], float]:
    """Run dynamic-programming stop optimization."""
    coarse_step = float(cfg["STEP_PARADAS"])
    fine_step = float(cfg.get("STEP_PARADAS_FINE", coarse_step))

    # Optional coarse run only for initialization / diagnostics
    sol_coarse, obj_coarse = _optimize_dp_co2eq_stage(
        stops=stops,
        geometry=geometry,
        template=template,
        rates_pack=rates_pack,
        cfg=cfg,
        step=coarse_step,
        emis_cache=emis_cache,
    )

    if not bool(cfg.get("TWO_STAGE_OPT", True)):
        return sol_coarse, obj_coarse

    if fine_step <= 0:
        raise ValueError("STEP_PARADAS_FINE must be > 0.")

    if fine_step >= coarse_step:
        return sol_coarse, obj_coarse

    # Global fine-grid optimization: no local restriction around the coarse solution
    return _optimize_dp_co2eq_stage(
        stops=stops,
        geometry=geometry,
        template=template,
        rates_pack=rates_pack,
        cfg=cfg,
        step=fine_step,
        centers=None,
        refine_radius_m=None,
        emis_cache=emis_cache,
    )


def _solution_respects_min_dist(sol: List[float], cfg: Dict[str, Any]) -> bool:
    min_dist = float(cfg["MIN_DIST"])
    for prev, cur in zip(sol, sol[1:]):
        if float(cur) - float(prev) < min_dist - 1e-9:
            return False
    return True


def compute_solution_global_objective(
    stops: List[Dict[str, Any]],
    sol: List[float],
    geometry: Dict[str, Any],
    template: pd.DataFrame,
    rates_pack,
    cfg: Dict[str, Any],
    *,
    emis_cache: Optional[Dict[Tuple[Any, float, float], Dict[str, Any]]] = None,
) -> float:
    """Compute the raw global objective of a full solution without DP penalties."""
    if len(stops) != len(sol):
        raise ValueError("stops and sol must have the same length.")
    if not _solution_respects_min_dist(sol, cfg):
        return float("inf")

    total = 0.0
    for i, (stop, s) in enumerate(zip(stops, sol)):
        emis = emissions_from_stop(
            float(s),
            geometry,
            template,
            rates_pack,
            cfg,
            stop_id=int(stop.get("id", i)),
            stop_name=str(stop.get("name", "")),
            cache=emis_cache,
        )
        if emis.get("__invalid__", False):
            return float("inf")
        obj = _objective_from_emissions(emis, cfg)
        if not math.isfinite(obj):
            return float("inf")
        total += float(obj)
    return float(total)


def refine_solution_by_global_objective(
    stops: List[Dict[str, Any]],
    sol: List[float],
    geometry: Dict[str, Any],
    template: pd.DataFrame,
    rates_pack,
    cfg: Dict[str, Any],
    *,
    emis_cache: Optional[Dict[Tuple[Any, float, float], Dict[str, Any]]] = None,
) -> Tuple[List[float], float]:
    """Revert moved stops that do not improve the final global objective."""
    refined = [float(s) for s in sol]
    current_obj = compute_solution_global_objective(
        stops, refined, geometry, template, rates_pack, cfg, emis_cache=emis_cache
    )
    if not math.isfinite(current_obj):
        return refined, current_obj

    changed = True
    while changed:
        changed = False
        for i, stop in enumerate(stops):
            s0 = float(stop["s0"])
            if abs(refined[i] - s0) <= 1e-9:
                continue

            candidate = list(refined)
            candidate[i] = s0
            if not _solution_respects_min_dist(candidate, cfg):
                continue

            candidate_obj = compute_solution_global_objective(
                stops, candidate, geometry, template, rates_pack, cfg, emis_cache=emis_cache
            )
            if candidate_obj <= current_obj + 1e-12:
                refined = candidate
                current_obj = candidate_obj
                changed = True

    return refined, float(current_obj)


# optimizer_reporting

# ==========================================================
# Coordinate mapping
# ==========================================================
def build_stop_results_dataframe(
    stops: List[Dict[str, Any]],
    best_sol: List[float],
    geometry: Dict[str, Any],
    template: pd.DataFrame,
    rates_pack,
    cfg: Dict[str, Any],
    *,
    emis_cache: Optional[Dict[Tuple[Any, float, float], Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Build the per-stop comparison table for baseline and optimized solutions."""
    coord_fn = geometry["coord"]
    theta_fn = geometry.get("theta", None)

    def _asin_safe(x: float) -> float:
        if not math.isfinite(x):
            return float("nan")
        x = max(-1.0, min(1.0, float(x)))
        return math.asin(x)

    obj_key = str(cfg.get("CO2EQ_KEY", "CO2eq_g"))
    obj_mode = str(cfg.get("OBJ_MODE", "g_per_m")).strip().lower()

    # Use the same quantity for both baseline and optimized comparisons.
    # If the objective is g_per_m, compare the normalized per-distance metric directly.
    compare_key = obj_key
    if obj_mode == "g_per_m":
        compare_key = obj_key.replace("_g", "_g/m") if obj_key.endswith("_g") else f"{obj_key}_g/m"

    rows = []
    for p, s_opt in zip(stops, best_sol):
        name = str(p.get("name", ""))
        s0 = float(p["s0"])
        s1 = float(s_opt)

        lat0, lon0, alt0 = coord_fn(s0)
        lat1, lon1, alt1 = coord_fn(s1)

        sin0 = float(theta_fn(s0)) if theta_fn is not None else float("nan")
        sin1 = float(theta_fn(s1)) if theta_fn is not None else float("nan")
        th0 = _asin_safe(sin0)
        th1 = _asin_safe(sin1)
        gr0 = float(math.tan(th0) * 100.0) if math.isfinite(th0) else float("nan")
        gr1 = float(math.tan(th1) * 100.0) if math.isfinite(th1) else float("nan")

        e0 = emissions_from_stop(
            s0, geometry, template, rates_pack, cfg,
            stop_id=int(p.get("id", 0)), stop_name=name, cache=emis_cache
        )
        e1 = emissions_from_stop(
            s1, geometry, template, rates_pack, cfg,
            stop_id=int(p.get("id", 0)), stop_name=name, cache=emis_cache
        )

        # Compare the same metric for baseline and optimized scenarios.
        v0 = float(e0.get(compare_key, float("nan"))) if not e0.get("__invalid__", False) else float("nan")
        v1 = float(e1.get(compare_key, float("nan"))) if not e1.get("__invalid__", False) else float("nan")

        # Also keep the raw objective values for transparency.
        obj0 = _objective_from_emissions(e0, cfg) if not e0.get("__invalid__", False) else float("nan")
        obj1 = _objective_from_emissions(e1, cfg) if not e1.get("__invalid__", False) else float("nan")

        rows.append({
            "Name": name,
            **_stop_status_fields(s0, s1),
            "OriginalDistance_m": s0,
            "OptimizedDistance_m": s1,
            "OriginalLatitude": float(lat0),
            "OriginalLongitude": float(lon0),
            "OriginalElevation_m": float(alt0),
            "OptimizedLatitude": float(lat1),
            "OptimizedLongitude": float(lon1),
            "OptimizedElevation_m": float(alt1),
            "OriginalTheta_rad": float(th0),
            "OptimizedTheta_rad": float(th1),
            "OriginalGrade_pct": float(gr0),
            "OptimizedGrade_pct": float(gr1),

            "OBJ_MODE": obj_mode,
            "OBJ_base": obj0,
            "OBJ_opt": obj1,
            "OBJ_delta": (obj1 - obj0) if (math.isfinite(obj0) and math.isfinite(obj1)) else float("nan"),
            "OBJ_pct": (
                0.0 if (math.isfinite(obj0) and abs(obj0) <= 1e-12) else
                (100.0 * ((obj1 - obj0) / obj0) if (math.isfinite(obj0) and math.isfinite(obj1)) else float("nan"))
            ),

            f"{compare_key}_base": v0,
            f"{compare_key}_opt": v1,
            f"{compare_key}_delta": (v1 - v0) if (math.isfinite(v0) and math.isfinite(v1)) else float("nan"),
            f"{compare_key}_pct": (
                0.0 if (math.isfinite(v0) and abs(v0) <= 1e-12) else
                (100.0 * ((v1 - v0) / v0) if (math.isfinite(v0) and math.isfinite(v1)) else float("nan"))
            ),
            "ComparisonMetric": compare_key,
        })

    return pd.DataFrame(rows)


def _safe_pct_change(delta: float, base: float) -> float:
    if not (math.isfinite(base) and math.isfinite(delta)):
        return float("nan")
    if abs(base) <= 1e-12:
        return 0.0
    return 100.0 * (delta / base)


def _stop_remains_original(s0: float, s1: float, *, tol: float = 1e-9) -> bool:
    return abs(float(s1) - float(s0)) <= tol


def _stop_status_fields(s0: float, s1: float) -> Dict[str, Any]:
    kept_original = _stop_remains_original(s0, s1)
    return {
        "KeptOriginal": kept_original,
        "OptimizationStatus": "kept_original" if kept_original else "relocated",
    }


def _extract_gmi_metric_keys(emissions: Dict[str, Any]) -> List[str]:
    """Return only canonical per-distance metrics expressed as g/m and g/mi."""
    metric_keys = []
    for key in emissions:
        if not isinstance(key, str) or key.startswith("__"):
            continue
        if key.endswith("/m"):
            metric_keys.append(key)
        elif key.endswith("/mi"):
            metric_keys.append(key)
    return sorted(metric_keys)


def build_stop_emissions_dataframe(
    stops: List[Dict[str, Any]],
    best_sol: List[float],
    geometry: Dict[str, Any],
    template: pd.DataFrame,
    rates_pack,
    cfg: Dict[str, Any],
    *,
    emis_cache: Optional[Dict[Tuple[Any, float, float], Dict[str, Any]]] = None,
    metrics: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Build a per-stop comparison table with g/m and g/mi metrics."""
    rows = []
    metric_keys = list(metrics) if metrics is not None else None

    for p, s_opt in zip(stops, best_sol):
        name = str(p.get("name", ""))
        s0 = float(p["s0"])
        s1 = float(s_opt)

        e0 = emissions_from_stop(
            s0,
            geometry,
            template,
            rates_pack,
            cfg,
            stop_id=int(p.get("id", 0)),
            stop_name=name,
            cache=emis_cache,
        )
        e1 = emissions_from_stop(
            s1,
            geometry,
            template,
            rates_pack,
            cfg,
            stop_id=int(p.get("id", 0)),
            stop_name=name,
            cache=emis_cache,
        )

        if metric_keys is None:
            metric_keys = _extract_gmi_metric_keys({**e0, **e1})

        row = {
            "StopID": int(p.get("id", -1)),
            "Name": name,
            "OriginalDistance_m": s0,
            "OptimizedDistance_m": s1,

            "BaseWindow_m": float(e0.get("__dist_m__", float("nan"))),
            "OptWindow_m": float(e1.get("__dist_m__", float("nan"))),

            **_stop_status_fields(s0, s1),
        }

        for metric in metric_keys:
            v0 = float(e0.get(metric, float("nan"))) if not e0.get("__invalid__", False) else float("nan")
            v1 = float(e1.get(metric, float("nan"))) if not e1.get("__invalid__", False) else float("nan")

            row[f"{metric}_base"] = v0
            row[f"{metric}_opt"] = v1
            if metric.endswith("/mi"):
                delta = (v1 - v0) if (math.isfinite(v0) and math.isfinite(v1)) else float("nan")
                row[f"{metric}_pct"] = _safe_pct_change(delta, v0)

        rows.append(row)

    return pd.DataFrame(rows)


def export_stop_results_csv(df_resultado: pd.DataFrame, caminho_csv: str) -> None:
    """Export the per-stop results table to CSV."""
    os.makedirs(os.path.dirname(caminho_csv), exist_ok=True)
    df_resultado.to_csv(caminho_csv, index=False)
