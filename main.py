"""CLI entrypoint for the 3D Diamond-Art Blooming Tulip Bouquet."""

import argparse

from geometry import generate_bouquet
from renderer import export_mp4, run_interactive


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D procedural diamond-art blooming tulip bouquet animation."
    )
    parser.add_argument(
        "--export-mp4",
        action="store_true",
        help="Render a 15-second 1080x1920 vertical MP4 instead of opening the live window.",
    )
    parser.add_argument(
        "--output",
        default="tulip_bouquet.mp4",
        help="Output MP4 file path (used with --export-mp4).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Frames per second for MP4 export (default: 60).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=15.0,
        help="Duration in seconds for MP4 export (default: 15.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for procedural bouquet details (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cloud = generate_bouquet(seed=args.seed)
    print(f"Generated {cloud.count:,} diamond-voxel particles.")

    if args.export_mp4:
        export_mp4(
            cloud,
            output_path=args.output,
            width=1080,
            height=1920,
            duration=args.duration,
            fps=args.fps,
        )
    else:
        run_interactive(cloud)


if __name__ == "__main__":
    main()
