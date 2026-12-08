from __future__ import annotations

"""Plotting helpers for route profiles, stop comparisons, and emissions summaries."""

import logging
from typing import Optional, Callable, List, Dict

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import numpy as np
import pandas as pd
from scipy.stats import shapiro, ttest_rel, wilcoxon

from core.track_elevation import CUMULATIVE_DISTANCE_COL, ELEVATION_COL, NAME_COL, SMOOTHED_ELEVATION_COL

STOP_NAME_PATTERN = r"Stop|Parada"


# ==========================================================
# Global plotting settings
# ==========================================================
class PlotConfig:
    """Centralized plotting defaults used across report figures."""
    FIGURE_SIZE = (15, 3.5)
    FIGURE_SIZE_LARGE = (12, 6)
    DPI = 300
    FONT_FAMILY = "DejaVu Sans"
    FONT_SIZE = 10
    STYLE = "seaborn-v0_8-whitegrid"
    COLORS = {
        "profile_original": "#388E3C",
        "profile_smooth": "#2C6B2F",
        "stops_original": "#000000",
        "stops_opt": "#1E88E5",
        "cost_line": "#2E7D32",
    }
    MARKER_SIZE = 35
    LINE_WIDTH = 2
    PROFILE_POINTS = 2000
    FILL_ALPHA = 0.1
    GRID_ALPHA = 0.4


# ==========================================================
# Human-readable metric labels
# ==========================================================
METRIC_LABELS: Dict[str, str] = {
    "CO2eq_g": "CO2eq emissions (g)",
    "CO2eq_g/m": "CO2eq emissions (g/m)",
    "CO2eq_g/mi": "CO2eq emissions (g/mi)",
    "CO2_g": "CO$_2$ emissions (g)",
    "CO2_g/m": "CO$_2$ emissions (g/m)",
    "CO2_g/mi": "CO$_2$ emissions (g/mi)",
    "CO_g": "CO emissions (g)",
    "CO_g/m": "CO emissions (g/m)",
    "CO_g/mi": "CO emissions (g/mi)",
    "NOx_g": "NOx emissions (g)",
    "NOx_g/m": "NOx emissions (g/m)",
    "NOx_g/mi": "NOx emissions (g/mi)",
    "THC_g": "THC emissions (g)",
    "THC_g/m": "THC emissions (g/m)",
    "THC_g/mi": "THC emissions (g/mi)",
    "CH4_g": "CH$_4$ emissions (g)",
    "CH4_g/m": "CH$_4$ emissions (g/m)",
    "CH4_g/mi": "CH$_4$ emissions (g/mi)",
    "N2O_g": "N$_2$O emissions (g)",
    "N2O_g/m": "N$_2$O emissions (g/m)",
    "N2O_g/mi": "N$_2$O emissions (g/mi)",
    "NO2_g": "NO$_2$ emissions (g)",
    "NO2_g/m": "NO$_2$ emissions (g/m)",
    "NO2_g/mi": "NO$_2$ emissions (g/mi)",
    "EC_g": "Carbono elementar (EC) (g)",
    "EC_g/m": "Carbono elementar (EC) (g/m)",
    "EC_g/mi": "Carbono elementar (EC) (g/mi)",
    "NonECPM_g": "Carbono não elementar (NonEC PM) (g)",
    "NonECPM_g/m": "Carbono não elementar (NonEC PM) (g/m)",
    "NonECPM_g/mi": "Carbono não elementar (NonEC PM) (g/mi)",
    "PM2.5_g": "PM2.5 emissions (g)",
    "PM2.5_g/m": "PM2.5 emissions (g/m)",
    "PM2.5_g/mi": "PM2.5 emissions (g/mi)",
    "PM_EC_g": "Particulate matter (EC) (g)",
    "PM_OC_g": "Particulate matter (OC) (g)",
}


def metric_label(metric: str) -> str:
    """Return a human-readable label for a metric key."""
    return METRIC_LABELS.get(str(metric), f"Emissions ({metric})")


# ==========================================================
# Helpers
# ==========================================================
def setup_plot_style(figsize=None):
    """Create a Matplotlib figure and axes using the shared plotting style."""
    # [1] Keep SVG text editable in external vector editors.
    plt.style.use(PlotConfig.STYLE)
    figsize = figsize or PlotConfig.FIGURE_SIZE
    return plt.subplots(figsize=figsize)


def validate_dataframe(df, required_columns, func_name="function"):
    """Validate that a DataFrame exists and contains the required columns."""
    if df is None:
        raise ValueError(f"DataFrame is None in {func_name}.")
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise KeyError(
            f"Required columns not found in {func_name}: {missing_cols}\n"
            f"Available columns: {df.columns.tolist()}"
        )


def safe_save_plot(fig, output_path, close_after=True):
    """Persist a figure and optionally close it afterward."""
    try:
        fig.savefig(output_path, dpi=PlotConfig.DPI, bbox_inches="tight")
        logging.info(f"Plot saved to: {output_path}")
    finally:
        if close_after:
            plt.close(fig)


def find_stops(df: pd.DataFrame, stop_text: str = STOP_NAME_PATTERN) -> pd.DataFrame:
    """Filter rows that represent stops based on the name column."""
    if NAME_COL not in df.columns:
        return pd.DataFrame()
    return df[df[NAME_COL].astype(str).str.contains(stop_text, case=False, na=False, regex=True)]


def _safe_pct(delta: float, base: float) -> float:
    if abs(base) <= 1e-12:
        return 0.0 if abs(delta) <= 1e-12 else float("inf")
    return 100.0 * (delta / base)


def _format_pct_label(pct: float) -> str:
    if not np.isfinite(pct):
        return "n/a"
    return f"{pct:+.1f}%"


def _build_bus_stop_labels(count: int) -> List[str]:
    return [f"Bus stop {idx}" for idx in range(1, int(count) + 1)]


def _uses_portuguese_stop_labels(values: pd.Series | List[str] | np.ndarray) -> bool:
    series = pd.Series(values, copy=False)
    return series.astype(str).str.contains("Parada", case=False, na=False).any()

def bootstrap_ci(data: np.ndarray, n_boot: int = 1000, ci: float = 0.95) -> tuple[float, float]:
    """
    Calcula o Intervalo de Confiança (IC) para a média dos dados usando Bootstrap.
    
    Remove valores NaN automaticamente antes do cálculo.
    """
    # Remove NaNs para evitar que o bootstrap propague blocos vazios
    clean_data = data[~np.isnan(data)]
    
    if len(clean_data) <= 1:
        return np.nan, np.nan
        
    # Gera as reamostragens (com reposição) e calcula a média de cada uma
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        boot_sample = np.random.choice(clean_data, size=len(clean_data), replace=True)
        boot_means[i] = np.mean(boot_sample)
        
    # Calcula os percentis baseados no nível de confiança (ex: 95% -> 2.5% e 97.5%)
    low_percentile = (1 - ci) / 2 * 100
    high_percentile = (1 + ci) / 2 * 100
    
    ci_low = float(np.percentile(boot_means, low_percentile))
    ci_high = float(np.percentile(boot_means, high_percentile))
    
    return ci_low, ci_high


# ==========================================================
# Baseline elevation profiles using the official spline
# ==========================================================
def plot_elevation_profiles(
    df_calculado: pd.DataFrame,
    output_mde: str,
    *,
    altitude_fn: Callable[[np.ndarray], np.ndarray],
    stop_text: str = STOP_NAME_PATTERN,
    col_s: str = CUMULATIVE_DISTANCE_COL,
    col_alt_orig: str = ELEVATION_COL,
    col_alt_suav: str = SMOOTHED_ELEVATION_COL,
):
    """Plot raw, smoothed, and official elevation profiles for the route."""
    validate_dataframe(df_calculado, [col_s, col_alt_orig], "plot_elevation_profiles")

    fig, ax = setup_plot_style()

    x = df_calculado[col_s].values.astype(float)
    y_orig = df_calculado[col_alt_orig].values.astype(float)

    ax.plot(
        x, y_orig, "--",
        color=PlotConfig.COLORS["profile_original"],
        alpha=0.7,
        label="Raw DEM elevations"
    )

    if col_alt_suav in df_calculado.columns:
        y_suav = df_calculado[col_alt_suav].values.astype(float)
        ax.plot(
            x, y_suav, "-",
            alpha=0.85,
            linewidth=2.0,
            label="Smoothed altitude (sampled points)"
        )

    x_dense = np.linspace(float(np.min(x)), float(np.max(x)), PlotConfig.PROFILE_POINTS)
    y_official = altitude_fn(x_dense).astype(float)
    ax.plot(
        x_dense, y_official,
        color=PlotConfig.COLORS["profile_smooth"],
        linewidth=PlotConfig.LINE_WIDTH,
        alpha=0.9,
        label="Official profile (interpolated)"
    )

    stops = find_stops(df_calculado, stop_text)
    if not stops.empty:
        xs = stops[col_s].values.astype(float)
        ys = altitude_fn(xs).astype(float)
        ax.scatter(xs, ys, s=60, edgecolors="k", label="Stops", zorder=5)

    ax.set_xlabel("Cumulative distance (m)")
    ax.set_ylabel("Altitude (m)")
    ax.set_title("Elevation profile: raw vs smoothed vs official")
    ax.grid(True, linestyle="--", alpha=PlotConfig.GRID_ALPHA)
    ax.legend()
    plt.tight_layout()
    safe_save_plot(fig, output_mde)


# ==========================================================
# Elevation profile with optimized stops
# ==========================================================
def plot_elevation_profile_with_optimization(
    df_perfil: pd.DataFrame,
    df_optimized_stops: Optional[pd.DataFrame],
    output_image: str,
    title: Optional[str] = None,
    *,
    col_s: str = CUMULATIVE_DISTANCE_COL,
    col_nome: str = NAME_COL,
    col_s_opt: str = "StopDistance_m",
    col_alt_opt: str = ELEVATION_COL,
    altitude_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    stop_text: str = STOP_NAME_PATTERN,
    profile_points: int = PlotConfig.PROFILE_POINTS,
):
    """Plot the official route profile together with original and optimized stops."""
    validate_dataframe(df_perfil, [col_s, col_nome], "plot_elevation_profile_with_optimization")
    if altitude_fn is None:
        raise ValueError("altitude_fn is required. Use the official spline from elevation_data.")

    uses_portuguese_labels = _uses_portuguese_stop_labels(df_perfil[col_nome])
    language_labels = {
        "profile": "Perfil oficial" if uses_portuguese_labels else "Official profile",
        "original_stops": "Paradas originais" if uses_portuguese_labels else "Original stops",
        "optimized_stops": "Paradas otimizadas (DP)" if uses_portuguese_labels else "Optimized stops (DP)",
        "xlabel": "Distancia acumulada (m)" if uses_portuguese_labels else "Cumulative distance (m)",
        "ylabel": "Altitude (m)",
    }

    fig, ax = setup_plot_style((10.5, 4.6))

    s_min = float(df_perfil[col_s].min())
    s_max = float(df_perfil[col_s].max())
    s_plot = np.linspace(s_min, s_max, int(profile_points))
    alt_plot = altitude_fn(s_plot).astype(float)

    ax.plot(
        s_plot, alt_plot,
        color=PlotConfig.COLORS["profile_smooth"],
        linewidth=2.2,
        alpha=0.9,
        label=language_labels["profile"]
    )
    ax.fill_between(
        s_plot, alt_plot, float(np.min(alt_plot)),
        color=PlotConfig.COLORS["profile_smooth"],
        alpha=PlotConfig.FILL_ALPHA
    )

    stops = find_stops(df_perfil, stop_text=stop_text)
    if not stops.empty:
        xs = stops[col_s].values.astype(float)
        ys = altitude_fn(xs).astype(float)
        ax.scatter(
            xs, ys,
            s=68,
            color="#1565C0",
            marker="o",
            edgecolors="k",
            linewidths=0.8,
            label=language_labels["original_stops"],
            zorder=6,
        )

    if df_optimized_stops is not None and not df_optimized_stops.empty:
        validate_dataframe(df_optimized_stops, [col_s_opt], "plot_elevation_profile_with_optimization")
        xs2 = df_optimized_stops[col_s_opt].values.astype(float)
        if col_alt_opt in df_optimized_stops.columns:
            ys2 = df_optimized_stops[col_alt_opt].values.astype(float)
        else:
            ys2 = altitude_fn(xs2).astype(float)

        ax.scatter(
            xs2, ys2,
            s=78,
            color="#D32F2F",
            marker="^",
            edgecolors="k",
            linewidths=0.8,
            label=language_labels["optimized_stops"],
            zorder=7,
        )

    ax.set_xlim(0, s_max)
    ax.set_xlabel(language_labels["xlabel"], fontsize=12)
    ax.set_ylabel(language_labels["ylabel"], fontsize=12)
    ax.tick_params(axis="both", labelsize=10)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.grid(True, linestyle="--", alpha=PlotConfig.GRID_ALPHA)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3 if df_optimized_stops is not None and not df_optimized_stops.empty else 2,
        frameon=False,
        fontsize=10.5,
        borderaxespad=0.0,
    )
    if title:
        fig.suptitle(title, fontsize=14, y=0.98)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.18)
    else:
        fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.18)
    safe_save_plot(fig, output_image)


def plot_elevation_reference_comparison(
    df_profile: pd.DataFrame,
    output_image: str,
    *,
    altitude_fn: Callable[[np.ndarray], np.ndarray],
    df_gps: Optional[pd.DataFrame] = None,
    df_curvas_nivel: Optional[pd.DataFrame] = None,
    stop_text: str = STOP_NAME_PATTERN,
    col_s: str = CUMULATIVE_DISTANCE_COL,
    col_alt_orig: str = ELEVATION_COL,
    col_alt_suav: str = SMOOTHED_ELEVATION_COL,
) -> None:
    """Plot the processed profile together with optional GPS and contour references."""
    validate_dataframe(df_profile, [col_s, col_alt_orig], "plot_elevation_reference_comparison")

    fig, ax = setup_plot_style()

    x_proc = df_profile[col_s].to_numpy(dtype=float)
    y_orig = df_profile[col_alt_orig].to_numpy(dtype=float)
    ax.plot(
        x_proc,
        y_orig,
        color=PlotConfig.COLORS["profile_original"],
        linewidth=1.5,
        linestyle="-.",
        alpha=0.9,
        label="Track elevation original",
    )

    if col_alt_suav in df_profile.columns:
        y_smooth = df_profile[col_alt_suav].to_numpy(dtype=float)
        ax.plot(
            x_proc,
            y_smooth,
            color=PlotConfig.COLORS["profile_smooth"],
            linewidth=2.0,
            alpha=0.9,
            label="Track elevation smoothed",
        )

    stops_proc = find_stops(df_profile, stop_text=stop_text)
    if not stops_proc.empty:
        xs = stops_proc[col_s].to_numpy(dtype=float)
        ys = altitude_fn(xs).astype(float)
        ax.scatter(xs, ys, color="#2E7D32", s=60, marker="o", edgecolors="k", zorder=5)

    x_min = float(np.min(x_proc))
    x_max = float(np.max(x_proc))
    y_min = float(np.min(y_orig)) - 20.0
    y_max = float(np.max(y_orig)) + 15.0

    if df_gps is not None and not df_gps.empty:
        validate_dataframe(df_gps, [CUMULATIVE_DISTANCE_COL, ELEVATION_COL], "plot_elevation_reference_comparison[gps]")
        x_gps = df_gps[CUMULATIVE_DISTANCE_COL].to_numpy(dtype=float)
        y_gps = df_gps[ELEVATION_COL].to_numpy(dtype=float)
        ax.plot(
            x_gps,
            y_gps,
            color="#D32F2F",
            linewidth=2.0,
            alpha=0.9,
            label="GPS",
        )
        stops_gps = find_stops(df_gps, stop_text=stop_text)
        if not stops_gps.empty:
            ax.scatter(
                stops_gps[CUMULATIVE_DISTANCE_COL].to_numpy(dtype=float),
                stops_gps[ELEVATION_COL].to_numpy(dtype=float),
                color="#D32F2F",
                s=60,
                marker="o",
                edgecolors="k",
                zorder=5,
            )
        x_min = min(x_min, float(np.min(x_gps)))
        x_max = max(x_max, float(np.max(x_gps)))
        y_min = min(y_min, float(np.min(y_gps)) - 20.0)
        y_max = max(y_max, float(np.max(y_gps)) + 15.0)

    if df_curvas_nivel is not None and not df_curvas_nivel.empty:
        validate_dataframe(
            df_curvas_nivel,
            [CUMULATIVE_DISTANCE_COL, ELEVATION_COL],
            "plot_elevation_reference_comparison[curvas]",
        )
        x_curvas = df_curvas_nivel[CUMULATIVE_DISTANCE_COL].to_numpy(dtype=float)
        y_curvas = df_curvas_nivel[ELEVATION_COL].to_numpy(dtype=float)
        ax.plot(
            x_curvas,
            y_curvas,
            color="#F57C00",
            linewidth=1.8,
            linestyle="-.",
            alpha=0.9,
            label="Contour lines",
        )
        stops_curvas = find_stops(df_curvas_nivel, stop_text=stop_text)
        if not stops_curvas.empty:
            ax.scatter(
                stops_curvas[CUMULATIVE_DISTANCE_COL].to_numpy(dtype=float),
                stops_curvas[ELEVATION_COL].to_numpy(dtype=float),
                color="#EF6C00",
                s=60,
                marker="o",
                edgecolors="k",
                zorder=5,
            )
        x_min = min(x_min, float(np.min(x_curvas)))
        x_max = max(x_max, float(np.max(x_curvas)))
        y_min = min(y_min, float(np.min(y_curvas)) - 20.0)
        y_max = max(y_max, float(np.max(y_curvas)) + 15.0)

    y_margin = (y_max - y_min) * 0.1 if y_max > y_min else 10.0
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(max(y_min - y_margin, 0.0), y_max + y_margin)
    ax.set_xlabel("Cumulative distance (m)")
    ax.set_ylabel("Altitude (m)")
    ax.set_title("Reference profile comparison")
    ax.grid(True, linestyle="--", alpha=PlotConfig.GRID_ALPHA)
    ax.legend()
    plt.tight_layout(pad=1.5)
    safe_save_plot(fig, output_image)


def _prepare_reference_series(
    df: pd.DataFrame,
    *,
    distance_col: str,
    altitude_col: str,
) -> pd.DataFrame:
    series = df[[distance_col, altitude_col]].copy()
    series[distance_col] = pd.to_numeric(series[distance_col], errors="coerce")
    series[altitude_col] = pd.to_numeric(series[altitude_col], errors="coerce")
    series = series.dropna().sort_values(distance_col).drop_duplicates(subset=[distance_col], keep="last")
    return series.reset_index(drop=True)


def _build_common_distance_grid(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    distance_col: str,
    samples: int = 300,
) -> np.ndarray | None:
    lo = max(float(left[distance_col].min()), float(right[distance_col].min()))
    hi = min(float(left[distance_col].max()), float(right[distance_col].max()))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return None
    return np.linspace(lo, hi, int(samples))


def _compute_error_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    """Calcula métricas de erro tradicionais e estatísticas avançadas entre dois perfis."""
    n = len(a)
    diff = a - b
    abs_diff = np.abs(diff)
    
    # Métricas tradicionais
    rmse = np.sqrt(np.mean(diff**2))
    mae = np.mean(abs_diff)
    maxae = np.max(abs_diff)
    std_abs = np.std(abs_diff, ddof=1) if n > 1 else np.nan

    # Coeficiente de Variação (CV) e Homogeneidade
    if pd.notna(std_abs) and mae > 0:
        cv_abs = (std_abs / mae) * 100
        homogeneity = "Homogeneo (CV < 30%)" if cv_abs < 30 else "Heterogeneo (CV >= 30%)"
    else:
        cv_abs = np.nan
        homogeneity = "N/A"

    # Teste de Normalidade (Shapiro-Wilk)
    if n >= 3 and not np.all(diff == diff[0]):
        shapiro_stat, shapiro_p = shapiro(diff)
    else:
        shapiro_stat = np.nan
        shapiro_p = np.nan

    # Testes Hipotéticos (Pareado ou Wilcoxon)
    stat = np.nan
    p_value = np.nan
    test_name = "N/A"

    if n >= 3:
        if pd.notna(shapiro_p) and shapiro_p >= 0.05:
            test_name = "Paired t-test"
            try:
                # Usando nan_policy se houver nans
                ttest_res = ttest_rel(a, b, nan_policy="omit")
                stat, p_value = ttest_res.statistic, ttest_res.pvalue
            except:
                pass
        else:
            if not np.all(diff == 0):
                test_name = "Wilcoxon"
                try:
                    wilc_res = wilcoxon(a, b)
                    stat, p_value = wilc_res.statistic, wilc_res.pvalue
                except:
                    test_name = "Wilcoxon (Failed)"
            else:
                test_name = "No variance (All diffs are 0)"

    # Intervalo de Confiança Bootstrap
    if n > 1:
        try:
            # Substitua pela sua implementação real do bootstrap_ci
            ci_low, ci_high = bootstrap_ci(diff) 
        except:
            ci_low, ci_high = np.nan, np.nan
    else:
        ci_low, ci_high = np.nan, np.nan

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MaxAE": maxae,
        "STD": std_abs,
        "CV_Abs_Error_Pct": cv_abs,
        "Homogeneity": homogeneity,
        "Shapiro_W": shapiro_stat,
        "Shapiro_p": shapiro_p,
        "Test": test_name,
        "Statistic": stat,
        "p_value": p_value,
        "CI95_Low": ci_low,
        "CI95_High": ci_high
    }


def _compute_theta_deg_from_profile(distance_m: np.ndarray, altitude_m: np.ndarray) -> np.ndarray:
    ds = np.gradient(np.asarray(distance_m, dtype=float))
    dz = np.gradient(np.asarray(altitude_m, dtype=float))
    slope = np.divide(dz, ds, out=np.zeros_like(dz, dtype=float), where=np.abs(ds) > 1e-12)
    return np.degrees(np.arctan(slope))


def build_reference_profile_comparison_metrics(
    df_profile: pd.DataFrame,
    *,
    df_gps: Optional[pd.DataFrame] = None,
    df_curvas_nivel: Optional[pd.DataFrame] = None,
    col_s: str = CUMULATIVE_DISTANCE_COL,
    col_alt_orig: str = ELEVATION_COL,
    col_alt_suav: str = SMOOTHED_ELEVATION_COL,
) -> pd.DataFrame:
    """Build pairwise comparison metrics for optional reference profiles."""
    base_original = _prepare_reference_series(df_profile, distance_col=col_s, altitude_col=col_alt_orig)
    base_smoothed = _prepare_reference_series(df_profile, distance_col=col_s, altitude_col=col_alt_suav)

    gps_series = None
    if df_gps is not None and not df_gps.empty:
        gps_series = _prepare_reference_series(df_gps, distance_col=CUMULATIVE_DISTANCE_COL, altitude_col=ELEVATION_COL)

    curvas_series = None
    if df_curvas_nivel is not None and not df_curvas_nivel.empty:
        curvas_series = _prepare_reference_series(
            df_curvas_nivel,
            distance_col=CUMULATIVE_DISTANCE_COL,
            altitude_col=ELEVATION_COL,
        )

    comparisons: List[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("DEM Original x Smoothed", base_original, base_smoothed),
    ]
    if gps_series is not None:
        comparisons.extend(
            [
                ("DEM Smoothed x GPS", base_smoothed, gps_series),
                ("DEM Original x GPS", base_original, gps_series),
            ]
        )
    if curvas_series is not None:
        comparisons.extend(
            [
                ("DEM Smoothed x Contour Lines", base_smoothed, curvas_series),
                ("DEM Original x Contour Lines", base_original, curvas_series),
            ]
        )
    if gps_series is not None and curvas_series is not None:
        comparisons.append(("Contour Lines x GPS", curvas_series, gps_series))

    rows: List[Dict[str, float | str]] = []
    for label, left, right in comparisons:
        grid = _build_common_distance_grid(left, right, distance_col=col_s)
        if grid is None:
            logging.warning("Skipping comparison '%s' because the profiles do not overlap.", label)
            continue

        left_alt = np.interp(grid, left[col_s].to_numpy(dtype=float), left.iloc[:, 1].to_numpy(dtype=float))
        right_alt = np.interp(grid, right[col_s].to_numpy(dtype=float), right.iloc[:, 1].to_numpy(dtype=float))

        # Calcula métricas estendidas para Altitude e Angulo
        alt_metrics = _compute_error_metrics(left_alt, right_alt)
        left_theta = _compute_theta_deg_from_profile(grid, left_alt)
        right_theta = _compute_theta_deg_from_profile(grid, right_alt)
        theta_metrics = _compute_error_metrics(left_theta, right_theta)

        # Monta a linha com o sufixo da unidade (m para altitude, deg para ângulo)
        row = {"Comparison": label}
        
        # Lista de todas as chaves geradas pela nova função auxiliar
        metric_keys = [
            "RMSE", "MAE", "MaxAE", "STD", "CV_Abs_Error_Pct", "Homogeneity",
            "Shapiro_W", "Shapiro_p", "Test", "Statistic", "p_value", "CI95_Low", "CI95_High"
        ]
        
        for key in metric_keys:
            row[f"{key} (m)"] = alt_metrics[key]
            row[f"{key} (deg)"] = theta_metrics[key]

        rows.append(row)

    return pd.DataFrame(rows)


def build_global_dataframe(
    df_stop: pd.DataFrame,
    *,
    metrics: List[str],
) -> pd.DataFrame:
    """
    Build the global summary from the per-stop table.
    """
    out = []
    for m in metrics:
        total_base = float(df_stop[f"{m}_base"].sum())
        total_opt = float(df_stop[f"{m}_opt"].sum())
        delta = total_opt - total_base
        pct = _safe_pct(delta, total_base)

        out.append({
            "metric": m,
            "label": metric_label(m),
            "total_base": total_base,
            "total_opt": total_opt,
            "delta": delta,
            "pct": pct,
        })
    return pd.DataFrame(out)


# ==========================================================
# Absolute comparison charts
# ==========================================================
def plot_global_comparison(
    df_global,
    *,
    metric=None,
    output_png=None
):

    validate_dataframe(
        df_global,
        ["metric", "total_base", "total_opt", "label"],
        "plot_global_comparison"
    )

    if metric is None:
        rows = df_global.copy()
    else:
        rows = df_global[df_global["metric"] == metric].copy()

    if rows.empty:
        raise ValueError("No metrics were found.")

    microgram_metrics = {
        "PM2.5_g/m",
    }
    microgram_rows = rows["metric"].isin(microgram_metrics)
    if microgram_rows.any():
        scale_columns = ["total_base", "total_opt"]
        if "delta" in rows.columns:
            scale_columns.append("delta")
        rows.loc[microgram_rows, scale_columns] *= 1_000_000
        rows.loc[microgram_rows, "label"] = rows.loc[
            microgram_rows, "label"
        ].str.replace("(g/m)", "(µg/m)", regex=False)

    n = len(rows)

    ncols = 1 if n == 1 else 2
    nrows = int(np.ceil(n / ncols))

    with plt.rc_context({
        "font.family": PlotConfig.FONT_FAMILY,
        "font.size": PlotConfig.FONT_SIZE,
        "font.weight": "normal",

        "axes.titlesize": PlotConfig.FONT_SIZE,
        "axes.titleweight": "normal",
        "axes.labelsize": PlotConfig.FONT_SIZE,
        "axes.labelweight": "normal",

        "xtick.labelsize": PlotConfig.FONT_SIZE,
        "ytick.labelsize": PlotConfig.FONT_SIZE,

        "legend.fontsize": PlotConfig.FONT_SIZE,
        "legend.title_fontsize": PlotConfig.FONT_SIZE,

        "figure.titlesize": PlotConfig.FONT_SIZE,
        "figure.labelsize": PlotConfig.FONT_SIZE,

        "mathtext.fontset": "dejavusans",

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):

        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(6 * ncols, 4.5 * nrows),
            squeeze=False,
            sharey=False,
        )

        for idx, (_, row) in enumerate(rows.iterrows()):

            ax = axes.flat[idx]

            b = float(row["total_base"])
            o = float(row["total_opt"])
            rot = str(row["label"])

            delta = (
                float(row["delta"])
                if "delta" in row else o - b
            )

            pct = (
                float(row["pct"])
                if "pct" in row else _safe_pct(delta, b)
            )
            value_precision = 6 if max(abs(b), abs(o)) < 1 else 2
            value_format = f",.{value_precision}f"

            bars = ax.bar(
                ["Original", "Otimizado"],
                [b, o],
                color=[
                    "#9E9E9E",
                    PlotConfig.COLORS["stops_opt"],
                ],
                width=0.8,
            )

            # Metric identification
            if n == 1:
                ax.set_ylabel(rot)
            else:
                ax.set_title(rot, pad=12)

            ax.set_axisbelow(True)
            ax.grid(
                axis="y",
                alpha=PlotConfig.GRID_ALPHA,
            )

            y_max = max(b, o)

            ax.set_ylim(
                0.0,
                y_max * 1.35 if y_max > 0 else 1.0
            )

            # Values inside the bars
            for bar, value in zip(bars, [b, o]):

                inside = y_max > 0 and value >= 0.15 * y_max

                ax.annotate(
                    format(value, value_format),
                    xy=(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                    ),
                    xytext=(0, -6 if inside else 6),
                    textcoords="offset points",
                    ha="center",
                    va="top" if inside else "bottom",
                )

            # Global difference
            ax.text(
                0.5,
                0.98,
                f"{format(delta, value_format)} ({_format_pct_label(pct)})",
                transform=ax.transAxes,
                ha="center",
                va="top",
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "edgecolor": "#CCCCCC",
                },
            )

        # Hide unused subplots
        for ax in axes.flat[n:]:
            ax.set_visible(False)

        fig.tight_layout(
            pad=1.0,
            h_pad=1.5,
            w_pad=1.5,
        )

        try:
            if output_png:
                safe_save_plot(fig, output_png)
            else:
                plt.show()
        finally:
            plt.close(fig)

def plot_absolute_by_stop_in_blocks(
    df_stop: pd.DataFrame,
    *,
    metric: str,
    col_nome: str = NAME_COL,
    group_size: int = 3,
    order: str = "original",  # "original", "base_desc", "opt_desc"
    output_png: Optional[str] = None,
    title: Optional[str] = None,
):
    """
    Plot absolute values by stop (Original vs Optimized)
    using horizontal bars with all stops in the same file.
    """

    col_b = f"{metric}_base"
    col_o = f"{metric}_opt"

    validate_dataframe(df_stop, [col_nome, col_b, col_o], "plot_absolute_by_stop_in_blocks")

    dfp = df_stop[[col_nome, col_b, col_o]].copy()

    dfp[col_b] = pd.to_numeric(dfp[col_b], errors="coerce").fillna(0.0)
    dfp[col_o] = pd.to_numeric(dfp[col_o], errors="coerce").fillna(0.0)
    pct_values = [
        _safe_pct(float(opt) - float(base), float(base))
        for base, opt in zip(dfp[col_b].values, dfp[col_o].values)
    ]

    if order == "base_desc":
        dfp = dfp.sort_values(col_b, ascending=False, kind="mergesort")
    elif order == "opt_desc":
        dfp = dfp.sort_values(col_o, ascending=False, kind="mergesort")
    else:
        dfp = dfp.reset_index(drop=True)

    dfp["__pct__"] = pct_values

    n = len(dfp)

    if n == 0:
        raise ValueError("df_stop is empty.")

    # Keep the figure compact enough for A4 placement while preserving readability.
    height = max(3.6, min(0.78 * n + 0.8, 10.5))
    fig, ax = setup_plot_style((9.2, height))

    y = np.arange(n)
    h = 0.38

    uses_portuguese_labels = dfp[col_nome].astype(str).str.contains("Parada", case=False, na=False).any()
    stop_prefix = "Parada" if uses_portuguese_labels else "Stop"
    optimized_label = "Otimizado" if uses_portuguese_labels else "Optimized"

    ax.barh(y - h/2, dfp[col_b].values, height=h, label="Original")
    ax.barh(y + h/2, dfp[col_o].values, height=h, label=optimized_label)

    # [2] Label stops by displayed order instead of source naming.
    ax.set_yticks(y)
    ax.set_yticklabels([f"{stop_prefix} {idx}" for idx in range(1, n + 1)], fontsize=15)
    ax.invert_yaxis()

    plot_title = None

    ax.set_xlabel(metric_label(metric), fontsize=13)
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", labelsize=12, length=0)
    fig.suptitle(plot_title, fontsize=14, y=0.97)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))

    # [3] Show per-stop relative change without changing the absolute bar scale.
    x_max = float(max(np.max(dfp[col_b].values), np.max(dfp[col_o].values)))
    x_pad = 0.02 * x_max if x_max > 0 else 1.0
    for yi, base_val, opt_val, pct_val in zip(y, dfp[col_b].values, dfp[col_o].values, dfp["__pct__"].values):
        anchor = max(float(base_val), float(opt_val))
        ax.text(
            anchor + x_pad,
            yi,
            _format_pct_label(float(pct_val)),
            va="center",
            ha="left",
            fontsize=11,
        )

    ax.set_xlim(0.0, x_max + 3.2 * x_pad)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=11,
        borderaxespad=0.0,
    )

    # Visual separators between groups.
    if group_size and group_size > 0:
        for k in range(group_size, n, group_size):
            ax.axhline(k - 0.5, linewidth=1.0, alpha=0.35)

    fig.subplots_adjust(left=0.18, right=0.97, top=0.79, bottom=0.14)

    if output_png:
        safe_save_plot(fig, output_png)
    else:
        plt.show()

