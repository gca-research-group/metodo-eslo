# MODEL (ESLO subset: route geometry + elevation processing):
# - KML parsing and sequential point ordering.
# - Route densification using fixed spatial intervals.
# - DEM resolution from local GeoTIFF or OpenTopography download.
# - Bilinear elevation extraction from raster DEMs.
# - Continuous geometry representation parameterized by cumulative distance s.
#
# Implemented processing:
# - KML -> CSV conversion.
# - Geodesic cumulative distance computation (WGS84).
# - Savitzky-Golay altitude smoothing on a uniform grid.
# - Global slope limiting.
# - PCHIP interpolation for geometry continuity.
#
# Generated functions:
# - lat(s)
# - lon(s)
# - altitude(s)
# - dz/ds
# - theta(s)
# - grade_percent(s)
#
# Outputs:
# - Processed CSV elevation profiles.
# - Smoothed DXF elevation profiles.
# - Optional GPS and contour profile processing.
#
# Main pipeline:
#   KML -> densified route -> DEM -> elevation extraction
#        -> smoothing -> geometry construction -> outputs
# ==========================================================


from __future__ import annotations

"""Unified route conversion, DEM resolution, and elevation processing pipeline."""
import csv
import glob
import logging
import os
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, Optional, Tuple

import geopy.distance
import numpy as np
import pandas as pd
import rasterio
import requests
from dotenv import load_dotenv
from geopy import distance
from geopy.exc import GeocoderServiceError, GeocoderTimedOut
from geopy.geocoders import Nominatim
from pyproj import Transformer
from rasterio.warp import transform
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.signal import savgol_filter

try:
    import ezdxf
except ImportError:  # pragma: no cover - optional dependency at runtime
    ezdxf = None


load_dotenv()

KML_NS = "{http://www.opengis.net/kml/2.2}"
MAX_SIZE_DEGREES = 0.2  # Roughly 22 km x 22 km.
API_KEY_OPEN_TOPOGRAPHY = os.getenv("API_KEY_OPEN_TOPOGRAPHY")
DEM_SOURCES = [
    ("AW3D30", "ALOS_World_3D_30m"),
    ("AW3D30_E", "ALOS_World_3D_30m_Elipsoidal"),
    ("SRTMGL1", "SRTM_30m"),
    ("SRTMGL1_E", "SRTM_30m_Elipsoidal"),
]

NAME_COL = "Name"
LAT_COL = "Latitude"
LON_COL = "Longitude"
ELEVATION_COL = "Elevation"
GPS_ELEVATION_COL = "GpsElevation_m"
CUMULATIVE_DISTANCE_COL = "CumulativeDistance_m"
SMOOTHED_ELEVATION_COL = "SmoothedAltitude_m"


def sanitize_location_name(name: Optional[str]) -> str:
    """Normalize a location label so it can be used safely in filenames."""
    if not name:
        return "unknown_location"
    normalized = re.sub(r"[^\w\s]", "", name)
    return normalized.replace(" ", "_").lower()


def kml_to_point_list(kml_path: str) -> list[tuple[str, float, float]]:
    """Parse a KML file into a list of named latitude/longitude points."""
    tree = ET.parse(kml_path)
    root = tree.getroot()
    placemarks = root.findall(f".//{KML_NS}Placemark")
    points: list[tuple[str, float, float]] = []

    for placemark in placemarks:
        name = placemark.find(f".//{KML_NS}name")
        point = placemark.find(f".//{KML_NS}Point")
        if name is None:
            name = placemark.find(f".//{KML_NS}SimpleData[@name='Name']")
        if name is None:
            name = placemark.find(f".//{KML_NS}SimpleData[@name='Nome']")
        if point is None:
            continue

        coordinates = point.find(f".//{KML_NS}coordinates")
        if coordinates is None or coordinates.text is None:
            continue

        longitude, latitude, *_ = map(float, coordinates.text.strip().split(","))
        point_name = name.text if name is not None and name.text else "Unnamed"
        points.append((point_name, latitude, longitude))

    return points


def sort_points(points: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    """Sort points using only the leading number in each name."""

    def extract_order(name: str) -> int | float:
        match = re.match(r"^\s*(\d+)", str(name))
        if match:
            return int(match.group(1))
        try:
            return int(str(name).split()[0])
        except (IndexError, ValueError, TypeError):
            return float("inf")

    return sorted(points, key=lambda point: extract_order(point[0]))


def save_points_csv(points: list[tuple[str, float, float]], csv_path: str) -> None:
    """Write a list of route points to a CSV file."""
    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([NAME_COL, LAT_COL, LON_COL])
        for point in points:
            writer.writerow(point)


def generate_intermediate_points(input_csv_path: str, output_csv_path: str, step_m: float = 20.0) -> None:
    """Insert evenly spaced intermediate points along the route."""
    df = pd.read_csv(input_csv_path)
    if df.empty:
        raise ValueError("The ordered route CSV is empty.")

    cum_distances = [0.0] + list(
        np.cumsum(
            [
                geopy.distance.geodesic(
                    (df[LAT_COL][i], df[LON_COL][i]),
                    (df[LAT_COL][i + 1], df[LON_COL][i + 1]),
                ).meters
                for i in range(len(df) - 1)
            ]
        )
    )
    route_length = float(cum_distances[-1])

    if route_length <= 0:
        df.to_csv(output_csv_path, index=False)
        return

    new_distances = np.arange(float(step_m), route_length, float(step_m)).tolist()
    interp_lat = interp1d(cum_distances, df[LAT_COL], kind="linear")
    interp_lon = interp1d(cum_distances, df[LON_COL], kind="linear")

    interpolated_lons = interp_lon(new_distances)
    interpolated_lats = interp_lat(new_distances)

    merged_lons: list[float] = []
    merged_lats: list[float] = []
    merged_names: list[str] = []

    sorted_indices = np.argsort(new_distances)
    sorted_lons = interpolated_lons[sorted_indices]
    sorted_lats = interpolated_lats[sorted_indices]
    sorted_distances = [new_distances[i] for i in sorted_indices]

    current_distance_index = 0
    for i in range(len(df) - 1):
        merged_lons.append(float(df[LON_COL][i]))
        merged_lats.append(float(df[LAT_COL][i]))
        merged_names.append(str(df[NAME_COL][i]))

        while current_distance_index < len(sorted_distances) and (
            sorted_distances[current_distance_index] <= cum_distances[i + 1]
        ):
            merged_lons.append(float(sorted_lons[current_distance_index]))
            merged_lats.append(float(sorted_lats[current_distance_index]))
            merged_names.append("intermediate")
            current_distance_index += 1

    merged_lons.append(float(df[LON_COL].iloc[-1]))
    merged_lats.append(float(df[LAT_COL].iloc[-1]))
    merged_names.append(str(df[NAME_COL].iloc[-1]))

    pd.DataFrame(
        {
            NAME_COL: merged_names,
            LAT_COL: merged_lats,
            LON_COL: merged_lons,
        }
    ).to_csv(output_csv_path, index=False)


def convert_file(
    kml_path: str,
    ordered_csv_path: str,
    route_csv_path: str,
    step_m: float = 20.0,
) -> None:
    """Run the full KML-to-CSV conversion and route densification workflow."""
    os.makedirs(os.path.dirname(ordered_csv_path), exist_ok=True)

    points = kml_to_point_list(kml_path)
    sorted_points = sort_points(points)
    save_points_csv(sorted_points, ordered_csv_path)
    generate_intermediate_points(ordered_csv_path, route_csv_path, step_m=step_m)

    logging.info("Track conversion completed. Route CSV: %s", route_csv_path)


def create_max_bbox(
    lat: float,
    lon: float,
    size_degrees: float = MAX_SIZE_DEGREES,
) -> Tuple[float, float, float, float]:
    """Create a square bounding box centered on a point and clipped to valid bounds."""
    half = size_degrees / 2
    return (
        max(lat - half, -90),
        min(lat + half, 90),
        max(lon - half, -180),
        min(lon + half, 180),
    )


def is_file_downloaded(path: str) -> bool:
    """Return whether the target file already exists locally."""
    return os.path.exists(path)


def load_coordinates(csv_path: str) -> list[tuple[float, float]]:
    """Load route coordinates from a CSV as a list of ``(lat, lon)`` tuples."""
    coords: list[tuple[float, float]] = []
    with open(csv_path, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            try:
                coords.append((float(row[LAT_COL]), float(row[LON_COL])))
            except (ValueError, KeyError):
                continue
    return coords


def get_city_name(lat: float, lon: float) -> Optional[str]:
    """Resolve a city-like location name for a coordinate using Nominatim."""
    try:
        geolocator = Nominatim(user_agent="geoapi")
        location = geolocator.reverse((lat, lon), language="en")
        if location and location.raw:
            address = location.raw.get("address", {})
            return (
                address.get("city")
                or address.get("town")
                or address.get("village")
                or address.get("hamlet")
            )
    except (GeocoderTimedOut, GeocoderServiceError) as exc:
        logging.warning("Geocoding error: %s", exc)
    return None


def load_local_tiff(folder: str, coords: list[tuple[float, float]]) -> Optional[str]:
    """Return a local GeoTIFF path if one covers every provided coordinate."""
    for file in glob.glob(os.path.join(folder, "*.tif")):
        with rasterio.open(file) as src:
            bounds = src.bounds
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            projected_points = [transformer.transform(lon, lat) for lat, lon in coords]
            if all(
                bounds.left <= x <= bounds.right and bounds.bottom <= y <= bounds.top
                for x, y in projected_points
            ):
                return file
    return None


def download_dem(
    south: float,
    north: float,
    west: float,
    east: float,
    folder: str,
    location_name: str,
) -> Optional[str]:
    """Download the best available DEM from OpenTopography for the requested extent."""
    os.makedirs(folder, exist_ok=True)

    for dem_type, label in DEM_SOURCES:
        filename = os.path.join(folder, f"mde_{label}_{location_name.replace(' ', '_')}.tif")
        if is_file_downloaded(filename):
            logging.info("DEM already available: %s", filename)
            return filename

        url = (
            "https://portal.opentopography.org/API/globaldem?"
            f"demtype={dem_type}&south={south}&north={north}&west={west}&east={east}"
            f"&outputFormat=GTiff&API_Key={API_KEY_OPEN_TOPOGRAPHY}"
        )

        try:
            logging.info("Downloading DEM source: %s", label)
            response = requests.get(url, stream=True, timeout=30)
            if response.status_code == 200:
                with open(filename, "wb") as file_handle:
                    for chunk in response.iter_content(8192):
                        file_handle.write(chunk)
                logging.info("DEM download completed: %s", filename)
                return filename
            logging.warning("HTTP error %s while downloading %s", response.status_code, label)
        except Exception as exc:
            logging.warning("Error downloading %s: %s", label, exc)
    return None


download_mde = download_dem


def resolve_geotiff(route_csv_path: str, geotiff_dir: str) -> str:
    """Resolve a local DEM or download one that covers the route extent."""
    coordinates = load_coordinates(route_csv_path)
    if not coordinates:
        raise RuntimeError("Could not load coordinates from the CSV.")

    geotiff_path = load_local_tiff(geotiff_dir, coordinates)
    if geotiff_path:
        return geotiff_path

    lat, lon = coordinates[0]
    city_name = sanitize_location_name(get_city_name(lat, lon))
    south, north, west, east = create_max_bbox(lat, lon)
    geotiff_path = download_dem(south, north, west, east, geotiff_dir, city_name)
    if not geotiff_path:
        raise RuntimeError("Failed to obtain a DEM.")
    return geotiff_path


class GeoProcessor:
    """Read elevations from a GeoTIFF using bilinear interpolation."""

    def __init__(self, geotiff_path: str):
        if not os.path.exists(geotiff_path):
            raise FileNotFoundError(f"File not found: {geotiff_path}")
        self.dataset = rasterio.open(geotiff_path)
        logging.info("GeoTIFF loaded. Resolution: %.2f m", self.dataset.res[0])

    def __enter__(self) -> "GeoProcessor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def get_elevation(self, lat: float, lon: float, method: str = "bilinear") -> Optional[float]:
        """Return the interpolated elevation for a latitude and longitude pair."""
        if method != "bilinear":
            raise ValueError("Only bilinear interpolation is currently supported.")

        try:
            lon_t, lat_t = transform("EPSG:4326", self.dataset.crs, [lon], [lat])
            x, y = lon_t[0], lat_t[0]

            col_f, row_f = self.dataset.index(x, y)
            px, py = self.dataset.xy(row_f, col_f)
            row_f += (py - y) / self.dataset.res[1]
            col_f += (x - px) / self.dataset.res[0]

            row0, col0 = int(np.floor(row_f)), int(np.floor(col_f))
            row1, col1 = row0 + 1, col0 + 1

            if not (0 <= row0 < self.dataset.height - 1 and 0 <= col0 < self.dataset.width - 1):
                return None

            window = ((row0, row1 + 1), (col0, col1 + 1))
            values = self.dataset.read(1, window=window, boundless=True)

            if np.any(values == self.dataset.nodata):
                return None

            dx = col_f - col0
            dy = row_f - row0
            top = (1 - dx) * values[0, 0] + dx * values[0, 1]
            bottom = (1 - dx) * values[1, 0] + dx * values[1, 1]
            interpolated = (1 - dy) * top + dy * bottom
            return float(interpolated)
        except Exception as exc:
            logging.error("Error retrieving elevation: %s", exc)
            return None

    def close(self) -> None:
        """Close the dataset if it is still open."""
        if hasattr(self, "dataset") and not self.dataset.closed:
            self.dataset.close()


def compute_cumulative_distance_2d(
    df: pd.DataFrame,
    col_output: str = CUMULATIVE_DISTANCE_COL,
) -> pd.DataFrame:
    """Compute cumulative 2D route distance in meters using geodesic segments."""
    df = df.copy()
    if not all(col in df.columns for col in [LAT_COL, LON_COL]):
        raise KeyError("DataFrame must contain Latitude and Longitude columns.")

    distances = np.zeros(len(df), dtype=float)
    for i in range(len(df) - 1):
        lat1 = float(df[LAT_COL].iloc[i])
        lon1 = float(df[LON_COL].iloc[i])
        lat2 = float(df[LAT_COL].iloc[i + 1])
        lon2 = float(df[LON_COL].iloc[i + 1])
        flat_dist = distance.distance((lat1, lon1), (lat2, lon2)).m
        distances[i + 1] = distances[i] + float(flat_dist)

    df[col_output] = distances
    return df


def _deduplicate_by_distance(df: pd.DataFrame, col_s: str) -> pd.DataFrame:
    """Ensure the distance axis is strictly increasing before interpolation."""
    s = pd.to_numeric(df[col_s], errors="coerce")
    if s.isna().any():
        raise ValueError(f"{col_s} contains NaN after numeric conversion.")

    df2 = df.copy()
    df2[col_s] = s.astype(float)

    dup = df2.duplicated(subset=[col_s], keep="last")
    if dup.any():
        logging.warning(
            "Removing %d points with duplicated %s values (ds=0).",
            int(dup.sum()),
            col_s,
        )
        df2 = df2.loc[~dup].copy()

    df2 = df2.sort_values(col_s).reset_index(drop=True)

    ds = np.diff(df2[col_s].values.astype(float))
    if np.any(ds <= 0):
        raise ValueError(f"{CUMULATIVE_DISTANCE_COL} is not strictly increasing after deduplication.")
    return df2


def _apply_global_grade_limit(
    s: np.ndarray,
    z: np.ndarray,
    max_grade_pct: float,
    *,
    passes: int = 2,
) -> np.ndarray:
    """Clamp segment slopes so the absolute grade stays below the global limit."""
    s = np.asarray(s, dtype=float)
    z = np.asarray(z, dtype=float).copy()
    if len(z) < 2:
        return z

    max_slope = float(max_grade_pct) / 100.0

    for _ in range(int(passes)):
        for i in range(len(z) - 1):
            ds = s[i + 1] - s[i]
            if ds <= 0:
                continue
            dz = z[i + 1] - z[i]
            limit = max_slope * ds
            if dz > limit:
                z[i + 1] = z[i] + limit
            elif dz < -limit:
                z[i + 1] = z[i] - limit

        for i in range(len(z) - 2, -1, -1):
            ds = s[i + 1] - s[i]
            if ds <= 0:
                continue
            dz = z[i] - z[i + 1]
            limit = max_slope * ds
            if dz > limit:
                z[i] = z[i + 1] + limit
            elif dz < -limit:
                z[i] = z[i + 1] - limit

    return z


def smooth_altitudes(
    df: pd.DataFrame,
    distance_col: str = CUMULATIVE_DISTANCE_COL,
    altitude_col: str = ELEVATION_COL,
    col_output: str = SMOOTHED_ELEVATION_COL,
    max_grade: float = 8.0,
    window_size_percent: float = 0.15,
    polyorder: int = 3,
    *,
    uniform_step_m: Optional[float] = None,
) -> pd.DataFrame:
    """Smooth route elevations on the physical distance axis using a uniform grid."""
    if uniform_step_m is None:
        env_val = os.getenv("UNIFORM_STEP_M")
        if env_val is not None and str(env_val).strip() != "":
            try:
                uniform_step_m = float(env_val)
            except ValueError:
                raise ValueError("UNIFORM_STEP_M must be a valid float")
        else:
            uniform_step_m = 5.0

    for col in (distance_col, altitude_col):
        if col not in df.columns:
            raise KeyError(f"Missing column: {col}")

    df2 = _deduplicate_by_distance(df, distance_col)
    s = df2[distance_col].values.astype(float)
    z = df2[altitude_col].values.astype(float)

    if len(z) < 3:
        df2[col_output] = z
        return df2

    s_min, s_max = float(s[0]), float(s[-1])

    if uniform_step_m is None or uniform_step_m <= 0:
        median_ds = float(np.median(np.diff(s)))
        step = max(median_ds, 1.0)
    else:
        step = float(uniform_step_m)

    n = int(np.floor((s_max - s_min) / step)) + 1
    n = max(n, 3)
    s_uniform = np.linspace(s_min, s_max, n)

    z_uniform = PchipInterpolator(s, z, extrapolate=False)(s_uniform)
    if np.isnan(z_uniform).any():
        raise RuntimeError(
            "Interpolation on the uniform grid produced NaN. "
            "Check the distance domain and monotonicity."
        )

    min_window, max_window = 5, 101
    window_length = max(
        min(int(len(z_uniform) * window_size_percent), max_window),
        min_window,
    )
    window_length = window_length if window_length % 2 == 1 else window_length - 1
    if window_length < polyorder + 2:
        window_length = polyorder + 2
        window_length = window_length if window_length % 2 == 1 else window_length + 1
    window_length = min(
        window_length,
        len(z_uniform) if len(z_uniform) % 2 == 1 else len(z_uniform) - 1,
    )

    z_limited = _apply_global_grade_limit(
        s_uniform,
        z_uniform,
        float(max_grade),
        passes=2,
    )
    if window_length < 3:
        z_smoothed = z_limited.copy()
    else:
        z_smoothed = savgol_filter(
            z_limited,
            window_length,
            polyorder,
            mode="interp",
        )

    z_back = PchipInterpolator(s_uniform, z_smoothed, extrapolate=False)(s)

    df2[col_output] = z_back.astype(float)
    return df2


def processed_data(
    route_csv_path: str,
    geotiff_path: str,
    output_csv_path: str,
    max_grade: float = 12.0,
    uniform_step_m: Optional[float] = None,
    dxf_output_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, None]:
    """Run the 2D elevation processing pipeline and persist the processed CSV."""
    df = pd.read_csv(route_csv_path)
    if not all(col in df.columns for col in [LAT_COL, LON_COL]):
        raise ValueError("CSV must contain 'Latitude' and 'Longitude' columns.")

    with GeoProcessor(geotiff_path) as processor:
        df[ELEVATION_COL] = df.apply(
            lambda row: processor.get_elevation(
                float(row[LAT_COL]),
                float(row[LON_COL]),
                method="bilinear",
            ),
            axis=1,
        )

    num_before = len(df)
    df = df[df[ELEVATION_COL].notna()].copy()
    num_removed = num_before - len(df)
    if num_removed > 0:
        logging.warning(
            "%d points were removed because the DEM does not cover them.",
            num_removed,
        )
    if df.empty:
        raise RuntimeError("All points were removed. Check DEM coverage.")

    df = compute_cumulative_distance_2d(df, CUMULATIVE_DISTANCE_COL)
    df = smooth_altitudes(
        df,
        distance_col=CUMULATIVE_DISTANCE_COL,
        altitude_col=ELEVATION_COL,
        col_output=SMOOTHED_ELEVATION_COL,
        max_grade=float(max_grade),
        uniform_step_m=uniform_step_m,
    )

    if GPS_ELEVATION_COL not in df.columns:
        df[GPS_ELEVATION_COL] = np.nan

    final_columns = [
        NAME_COL,
        LAT_COL,
        LON_COL,
        ELEVATION_COL,
        CUMULATIVE_DISTANCE_COL,
        SMOOTHED_ELEVATION_COL,
        GPS_ELEVATION_COL,
    ]
    final_columns = [col for col in final_columns if col in df.columns]
    df.to_csv(output_csv_path, index=False, columns=final_columns)

    # Generate DXF output next to the route artifacts unless an explicit path is provided.
    if ezdxf is None:
        logging.warning("DXF export skipped because the optional dependency 'ezdxf' is not installed.")
    else:
        if dxf_output_path is None:
            dxf_output_path = os.path.join("outputs", "elevation_profile.dxf")
        os.makedirs(os.path.dirname(dxf_output_path), exist_ok=True)
        doc = ezdxf.new()
        msp = doc.modelspace()
        points = list(zip(df[CUMULATIVE_DISTANCE_COL], df[SMOOTHED_ELEVATION_COL]))
        msp.add_lwpolyline(points)
        doc.saveas(dxf_output_path)

    return df, None


def build_2d_geometry(df: pd.DataFrame) -> Dict[str, Any]:
    """Build interpolation functions and derived geometry from the processed route."""
    df = df.copy()
    required = [CUMULATIVE_DISTANCE_COL, LAT_COL, LON_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"DataFrame is missing required columns for 2D geometry: {missing}")

    # [1] Prefer the smoothed altitude field, but fall back to observed altitude for reference profiles.
    altitude_col = SMOOTHED_ELEVATION_COL if SMOOTHED_ELEVATION_COL in df.columns else ELEVATION_COL
    if altitude_col not in df.columns:
        raise KeyError(f"DataFrame is missing required altitude column for 2D geometry: {altitude_col}")

    df2 = _deduplicate_by_distance(df, CUMULATIVE_DISTANCE_COL)
    s = df2[CUMULATIVE_DISTANCE_COL].values.astype(float)
    lat = df2[LAT_COL].values.astype(float)
    lon = df2[LON_COL].values.astype(float)
    alt = df2[altitude_col].values.astype(float)

    alt_fn = PchipInterpolator(s, alt, extrapolate=False)
    lat_fn = PchipInterpolator(s, lat, extrapolate=False)
    lon_fn = PchipInterpolator(s, lon, extrapolate=False)
    dzds_fn = alt_fn.derivative(1)

    s_min = float(np.min(s))
    s_max = float(np.max(s))

    def theta(s_query):
        x = np.asarray(s_query, dtype=float)
        return np.arctan(dzds_fn(x))

    def grade_percent(s_query):
        x = np.asarray(s_query, dtype=float)
        return 100.0 * dzds_fn(x)

    def theta_deg(s_query):
        return np.degrees(theta(s_query))

    def coord(s_query: float):
        sq = float(s_query)
        return float(lat_fn(sq)), float(lon_fn(sq)), float(alt_fn(sq))

    def altitude_fn(x):
        return np.asarray(alt_fn(np.asarray(x, dtype=float)), dtype=float)

    return {
        "s_min": s_min,
        "s_max": s_max,
        "theta": theta,
        "theta_deg": theta_deg,
        "grade_percent": grade_percent,
        "coord": coord,
        "altitude_fn": altitude_fn,
    }


def prepare_track_elevation(
    kml_path: str,
    ordered_csv_path: str,
    route_csv_path: str,
    geotiff_dir: str,
    processed_csv_path: str,
    densify_step_m: float = 20.0,
    max_grade: float = 12.0,
    uniform_step_m: Optional[float] = None,
    dxf_output_path: Optional[str] = None,
    gps_csv_path: Optional[str] = None,
    gps_output_dir: Optional[str] = None,
    contour_csv_path: Optional[str] = None,
    contour_output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full route conversion and elevation pipeline from KML to processed CSV."""
    convert_file(
        kml_path=kml_path,
        ordered_csv_path=ordered_csv_path,
        route_csv_path=route_csv_path,
        step_m=densify_step_m,
    )
    geotiff_path = resolve_geotiff(route_csv_path, geotiff_dir)
    df_processed, _ = processed_data(
        route_csv_path=route_csv_path,
        geotiff_path=geotiff_path,
        output_csv_path=processed_csv_path,
        max_grade=max_grade,
        uniform_step_m=uniform_step_m,
        dxf_output_path=dxf_output_path,
    )
    geometry = build_2d_geometry(df_processed)
    result = {
        "route_csv_path": route_csv_path,
        "geotiff_path": geotiff_path,
        "processed_csv_path": processed_csv_path,
        "df_processed": df_processed,
        "geometry": geometry,
    }

    if gps_csv_path and os.path.exists(gps_csv_path):
        output_dir = gps_output_dir or os.path.join(os.path.dirname(processed_csv_path), "gps")
        df_gps, geometry_gps, gps_processed_csv_path = process_gps_profile(
            gps_csv_path=gps_csv_path,
            output_dir=output_dir,
        )
        result.update(
            {
                "gps_csv_path": gps_csv_path,
                "gps_processed_csv_path": gps_processed_csv_path,
                "df_gps": df_gps,
                "geometry_gps": geometry_gps,
            }
        )

    if contour_csv_path and os.path.exists(contour_csv_path):
        output_dir = contour_output_dir or os.path.join(os.path.dirname(processed_csv_path), "contours")
        df_contours, geometry_contours, contour_processed_csv_path = process_contour_profile(
            contour_csv_path=contour_csv_path,
            output_dir=output_dir,
        )
        result.update(
            {
                "contour_csv_path": contour_csv_path,
                "contour_processed_csv_path": contour_processed_csv_path,
                "df_contours": df_contours,
                "geometry_contours": geometry_contours,
            }
        )

    return result


def process_contour_profile(
    contour_csv_path: str,
    output_dir: str,
) -> Tuple[pd.DataFrame, Dict[str, Any], str]:
    """Process contour-line points to compute distance and derived geometry."""
    df = pd.read_csv(contour_csv_path)
    required_cols = [NAME_COL, LAT_COL, LON_COL, ELEVATION_COL]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"CSV must contain columns: {missing}")

    # [2] Preserve source elevations so contour references remain unchanged.
    df = compute_cumulative_distance_2d(df, CUMULATIVE_DISTANCE_COL)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "processed_contours.csv")
    df.to_csv(
        output_path,
        index=False,
        columns=[NAME_COL, LAT_COL, LON_COL, ELEVATION_COL, CUMULATIVE_DISTANCE_COL],
    )

    geometry = build_2d_geometry(df)
    return df, geometry, output_path


def process_gps_profile(
    gps_csv_path: str,
    output_dir: str,
) -> Tuple[pd.DataFrame, Dict[str, Any], str]:
    """Process GPS profile points to compute distance and derived geometry."""
    df = pd.read_csv(gps_csv_path)

    if NAME_COL not in df.columns:
        df[NAME_COL] = "GPS"
    if ELEVATION_COL not in df.columns and GPS_ELEVATION_COL in df.columns:
        df[ELEVATION_COL] = df[GPS_ELEVATION_COL]
    if GPS_ELEVATION_COL not in df.columns and ELEVATION_COL in df.columns:
        df[GPS_ELEVATION_COL] = df[ELEVATION_COL]

    required_cols = [NAME_COL, LAT_COL, LON_COL, ELEVATION_COL]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"CSV must contain columns: {missing}")

    # [3] Keep observed GPS elevations unsmoothed for direct profile comparison.
    df = compute_cumulative_distance_2d(df, CUMULATIVE_DISTANCE_COL)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "processed_gps.csv")
    df.to_csv(
        output_path,
        index=False,
        columns=[NAME_COL, LAT_COL, LON_COL, ELEVATION_COL, CUMULATIVE_DISTANCE_COL, GPS_ELEVATION_COL],
    )

    geometry = build_2d_geometry(df)
    return df, geometry, output_path
