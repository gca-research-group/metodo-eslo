# Route Elevation and Bus Stop Optimization

This project reads a route KML, builds an elevation profile, optionally compares it with contour and GPS references, estimates MOVES-based emissions, and optimizes bus stop positions.

## Workflow

For each route, the pipeline:

1. reads the KML route points;
2. sorts points by the leading number in `Name` and ignores any numbers that appear later in the label;
3. generates intermediate points along the route;
4. resolves elevations from a local GeoTIFF or OpenTopography;
5. computes `CumulativeDistance_m`;
6. smooths the elevation profile into `SmoothedAltitude_m`;
7. detects stops when `Name` contains `Stop` or `Parada`;
8. treats stops containing `FixedStop`, `Fixed Stop`, or `Fixa` as immovable;
9. builds kinematic launch profiles;
10. estimates emissions from the MOVES reference tables;
11. optimizes stop positions with dynamic programming;
12. exports processed CSVs, plots, KML, DXF, and MOVES artifacts.

## Input Structure

The preferred layout is:

```text
assets/input_data/
  banks/
    bank1_nox_thc_co.csv
    bank2_energy_n2o.csv
    bank3_adjustment_rate.csv
  line_1/
    line_1.kml
    contours_1.csv      # optional
    gps_1.csv           # optional
  line_2/
    line_2.kml
```

If there are no `line_*` folders, the pipeline also accepts KML files placed directly under `assets/input_data/`.

## Stop Naming Rules

- Stops may contain `Stop` or `Parada` in the `Name` field.
- Fixed stops may contain `FixedStop`, `Fixed Stop`, or any Portuguese stop name containing `Fixa`.
- In Portuguese, any stop name that contains `Fixa` is treated as a fixed stop.
- Point ordering depends on the leading number in `Name`.
- Any number that appears after the text label is ignored for ordering.

Examples:

- `1 Stop`
- `1 Parada`
- `1 Ref`
- `2 Ref`
- `3 Parada`
- `4 Parada`
- `5 Parada`
- `6 Ref`
- `2 Reference`
- `3 FixedStop`
- `3 Parada Fixa`
- `4 Reference`

## Required Manual Inputs

You only need to provide:

- a route KML;
- an optional contour CSV;
- an optional GPS CSV;
- the three MOVES bank CSVs.

The remaining route/profile CSVs are generated automatically by the algorithm.

## Contour CSV Input

Accepted file names:

- `contours_<line_id>.csv`
- `contours.csv`

Required columns:

| Header | Required |
| --- | --- |
| `Name` | yes |
| `Latitude` | yes |
| `Longitude` | yes |
| `Elevation` | yes |

Example:

```csv
Name,Latitude,Longitude,Elevation
1 Reference,-28.386100,-53.914500,312.4
2 Reference,-28.386250,-53.914200,313.1
3 Stop,-28.386500,-53.913900,314.0
```

Generated file:

- `processed_contours.csv`

Generated columns:

- `Name`
- `Latitude`
- `Longitude`
- `Elevation`
- `CumulativeDistance_m`

## GPS CSV Input

Accepted file names:

- `gps_<line_id>.csv`
- `gps.csv`
- `track_gps.csv`

Recommended columns:

| Header | Required |
| --- | --- |
| `Name` | optional |
| `Latitude` | yes |
| `Longitude` | yes |
| `GpsElevation_m` | yes |

Notes:

- If `Name` is missing, the code fills it with `GPS`.
- The code also accepts `Elevation`, but the canonical GPS elevation header is `GpsElevation_m`.

Example:

```csv
Name,Latitude,Longitude,GpsElevation_m
GPS,-28.386100,-53.914500,311.8
GPS,-28.386250,-53.914200,312.0
GPS,-28.386500,-53.913900,313.4
```

Generated file:

- `processed_gps.csv`

Generated columns:

- `Name`
- `Latitude`
- `Longitude`
- `Elevation`
- `CumulativeDistance_m`
- `GpsElevation_m`

## Generated Route CSVs

### `ordered_route.csv`

Columns:

- `Name`
- `Latitude`
- `Longitude`

### `route_with_intermediate_points.csv`

Columns:

- `Name`
- `Latitude`
- `Longitude`

### `processed_route.csv`

Columns:

- `Name`
- `Latitude`
- `Longitude`
- `Elevation`
- `CumulativeDistance_m`
- `SmoothedAltitude_m`
- `GpsElevation_m`

`GpsElevation_m` is always present as a header. When no GPS input is merged into that route profile, its values remain empty.

## MOVES Bank Inputs

The code searches under `assets/input_data/` and `assets/input_data/banks/` for:

- `bank1_nox_thc_co.csv`
- `bank2_energy_n2o.csv`
- `bank3_adjustment_rate.csv`

Environment variables may also point to these files:

- `MOVES_BANK_I`
- `MOVES_BANK_II`
- `MOVES_BANK_III`

Legacy `MOVES_BANCO_*` environment variables are still read if they already exist in your setup.

## Main Outputs

For each route, the pipeline creates output folders under `assets/output/<route>/`:

- `kml_emission/track_elevation/`
- `kml_emission/optimization_results/`
- `kml_emission/moves_files/`
- `kml_emission/emission_original/`
- `kml_emission/emission_opt/`

If a contour profile is provided, a second profile branch is also created under:

- `contour_emission/`

## Environment

Minimum runtime:

- Python `3.11+`
- Poetry

Install:

```bash
poetry install
poetry shell
```

Or run directly with:

```bash
poetry run python main.py
```

## Required `.env` Variables

```env
BUS_MASS_KG=18000
BUS_FABRICATION_YEAR=2014
REF_YEAR=2024

STOP_STEP_M=5
STOP_FINE_STEP_M=1
MIN_STOP_SPACING_M=200
MAX_STOP_SHIFT_M=100
TWO_STAGE_OPT=true
ALPHA_LOCAL=0.1
LAMBDA_LOCAL=500
CO2EQ_KEY=CO2eq_g

DIST_BEFORE_M=0
DIST_AFTER_M=100
ALLOW_PARTIAL_WINDOW=true
OBJ_MODE=g_per_m
MIN_WINDOW_M=1
EMIS_CACHE_MODE=lite
UNIFORM_STEP_M=5.0
```


## How to Get an OpenTopography API Key
1. Access the OpenTopography Portal:  
   [OpenTopography Portal](https://portal.opentopography.org)
2. Click **“Sign Up”** or **“Create Account”**.
3. Fill in the required information:
   - name;
   - email;
   - institution, if applicable;
   - purpose of use.
4. Confirm your email address.
5. After logging in, go to your profile/dashboard. 
6. Look for an option such as:
   - **“Request API Key”**; or
   - **“Generate API Key”**.
7. Copy the generated API key and use it in the project configuration.

## Commands

Run the full pipeline:

```bash
python main.py
```

Run only route elevation preparation:

```bash
python run_track_elevation.py --kml assets/input_data/line_1/line_1.kml --geotiff-dir assets/urban_geotiffs --ordered-csv assets/output/ordered_route.csv --final-csv assets/output/route_with_intermediate_points.csv --processed-csv assets/output/processed_route.csv
```

Run optimization sensitivity:

```bash
python run_sensitivity.py
```

Run elevation smoothing step sensitivity:

```bash
python run_sensitivity_step.py
```

## Summary of the Input Columns You Need

Contour CSV:

- `Name`
- `Latitude`
- `Longitude`
- `Elevation`

GPS CSV:

- `Name` optional
- `Latitude`
- `Longitude`
- `GpsElevation_m`

Everything else is generated automatically by the algorithm with English headers.
