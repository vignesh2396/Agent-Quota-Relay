"""Generate a deterministic multi-size Windows .ico for Agent Quota Relay."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw

ICON_SIZES: list[tuple[int, int]] = [
    (16, 16),
    (32, 32),
    (48, 48),
    (64, 64),
    (128, 128),
    (256, 256),
]

BG_COLOR = (15, 18, 24, 255)  # #0f1218
BORDER_COLOR = (36, 46, 66, 255)
BLUE_ACCENT = (94, 161, 255, 255)  # #5ea1ff
GREEN_ACCENT = (58, 210, 159, 255)  # #3ad29f
CORE_COLOR = (232, 241, 255, 255)


def render_icon(size: int = 512) -> Image.Image:
    """Render a crisp geometric relay-ring emblem at ``size`` pixels."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = round(size * 0.04)
    radius = round(size * 0.22)
    border_width = max(1, round(size * 0.025))
    draw.rounded_rectangle(
        [pad, pad, size - pad - 1, size - pad - 1],
        radius=radius,
        fill=BG_COLOR,
        outline=BORDER_COLOR,
        width=border_width,
    )

    cx = size / 2.0
    cy = size / 2.0
    ring_r = size * 0.28
    ring_w = max(2, round(size * 0.055))

    # Outer relay ring in blue accent
    bbox = [cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r]
    draw.arc(bbox, start=0, end=360, fill=BLUE_ACCENT, width=ring_w)

    # Active failover arc segment in green accent
    draw.arc(bbox, start=210, end=330, fill=GREEN_ACCENT, width=ring_w)

    # Three relay nodes placed around the ring (top, bottom-right, bottom-left)
    node_angles_deg = [-90.0, 30.0, 150.0]
    node_coords: list[tuple[float, float]] = []
    for angle in node_angles_deg:
        rad = math.radians(angle)
        node_coords.append((cx + ring_r * math.cos(rad), cy + ring_r * math.sin(rad)))

    # Spokes from center hub to each node
    spoke_w = max(1, round(size * 0.036))
    for nx, ny in node_coords:
        draw.line([(cx, cy), (nx, ny)], fill=BLUE_ACCENT, width=spoke_w)

    # Draw nodes (top node highlighted green as active/healthy)
    node_r = size * 0.082
    node_outline_w = max(1, round(size * 0.022))
    for idx, (nx, ny) in enumerate(node_coords):
        fill = GREEN_ACCENT if idx == 0 else BLUE_ACCENT
        draw.ellipse(
            [nx - node_r, ny - node_r, nx + node_r, ny + node_r],
            fill=fill,
            outline=BG_COLOR,
            width=node_outline_w,
        )

    # Center relay hub
    hub_r = size * 0.072
    draw.ellipse(
        [cx - hub_r, cy - hub_r, cx + hub_r, cy + hub_r],
        fill=CORE_COLOR,
        outline=BG_COLOR,
        width=node_outline_w,
    )

    return img


def generate_ico(output_path: Path) -> Path:
    """Generate the multi-resolution ICO file deterministically."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    master = render_icon(512)
    master.save(output_path, format="ICO", sizes=ICON_SIZES)
    return output_path


def main(argv: list[str] | None = None) -> int:
    default_out = Path(__file__).resolve().parent.parent / "assets" / "slim_mesh.ico"
    parser = argparse.ArgumentParser(description="Generate Agent Quota Relay icon.")
    parser.add_argument(
        "--output",
        type=Path,
        default=default_out,
        help="Output .ico file path",
    )
    args = parser.parse_args(argv)
    out = generate_ico(args.output)
    print(f"Generated icon: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
