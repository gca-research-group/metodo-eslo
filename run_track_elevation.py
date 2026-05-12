from __future__ import annotations

"""Command-line entry point for the route elevation preparation workflow."""

import argparse
import logging

from core.track_elevation import prepare_track_elevation


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run route KML conversion, DEM resolution, and elevation processing."
    )
    parser.add_argument("--kml", required=True, help="Path to the input KML file.")
    parser.add_argument("--geotiff-dir", required=True, help="Directory with local or downloaded DEM files.")
    parser.add_argument("--ordered-csv", required=True, help="Output path for the ordered route CSV.")
    parser.add_argument("--final-csv", required=True, help="Output path for the densified route CSV.")
    parser.add_argument("--processed-csv", required=True, help="Output path for the processed route CSV.")
    parser.add_argument("--densify-step-m", type=float, default=20.0, help="Spacing in meters for route densification.")
    parser.add_argument("--max-grade", type=float, default=12.0, help="Maximum grade percentage used by the smoother.")
    return parser


def main() -> None:
    """CLI entry point for the unified track elevation preparation workflow."""
    parser = _build_cli_parser()
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    result = prepare_track_elevation(
        kml_path=args.kml,
        ordered_csv_path=args.ordered_csv,
        route_csv_path=args.final_csv,
        geotiff_dir=args.geotiff_dir,
        processed_csv_path=args.processed_csv,
        densify_step_m=float(args.densify_step_m),
        max_grade=float(args.max_grade),
    )

    logging.info("Unified track elevation pipeline completed.")
    logging.info("Route CSV: %s", result["route_csv_path"])
    logging.info("GeoTIFF: %s", result["geotiff_path"])
    logging.info("Processed CSV: %s", result["processed_csv_path"])


if __name__ == "__main__":
    main()
