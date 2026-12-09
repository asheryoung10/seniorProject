"""Draw the recorder's quaternion as a 3D axis indicator."""

from functools import lru_cache
from math import cos, hypot, isfinite, radians, sin, tanh

from PIL import Image, ImageDraw, ImageFont

from .imu_pose import rotate

AXES = (
    ("X", (1, 0, 0), "#ff9c76", "#9f624f"),
    ("Y", (0, 1, 0), "#79e1bf", "#488b7e"),
    ("Z", (0, 0, 1), "#95baff", "#536d9c"),
)
RIM = "#3a5568"
GRID = "#2b4354"
HUB = "#c5d8e4"
INK = "#14202a"

# From behind the neutral rig, +Y is screen right, +Z is up, and -X is camera forward.
AZIMUTH = radians(200)
ELEVATION = radians(14)
SIN_AZ, COS_AZ = sin(AZIMUTH), cos(AZIMUTH)
SIN_EL, COS_EL = sin(ELEVATION), cos(ELEVATION)


def view_coordinates(x, y, z):
    depth = COS_AZ * x + SIN_AZ * y
    return (SIN_AZ * x - COS_AZ * y, SIN_EL * depth + COS_EL * z, COS_EL * depth - SIN_EL * z)


def projected_axes(quaternion):
    length = hypot(*quaternion)
    if not length or not isfinite(length):
        return ()
    unit = tuple(value / length for value in quaternion)
    return tuple(view_coordinates(*rotate(unit, vector)) for _, vector, _, _ in AXES)


@lru_cache(maxsize=8)
def axis_font(size):
    return ImageFont.load_default(size=size)


def draw_orientation(image, quaternion, center, diameter, *, background, position=None):
    axes = projected_axes(quaternion)
    if not axes:
        return

    # Supersample only the badge to keep the rings and axis labels crisp at LCD size.
    tile = Image.new("RGBA", (diameter * 2, diameter * 2))
    pen = ImageDraw.Draw(tile)
    middle = diameter - 0.5
    rim = (2, 2, diameter * 2 - 3, diameter * 2 - 3)
    pen.ellipse(rim, fill=background, outline=RIM, width=2)
    inset = diameter * 0.18
    pen.ellipse((inset, inset, diameter * 2 - inset, diameter * 2 - inset), outline=GRID, width=1)
    tick_start, tick_end = diameter * 0.80, diameter * 0.91
    for x, y in ((0, -1), (1, 0), (0, 1), (-1, 0)):
        pen.line((middle + tick_start * x, middle + tick_start * y,
                  middle + tick_end * x, middle + tick_end * y), fill=RIM, width=2)

    origin_x = origin_y = middle
    reach = diameter * 0.61
    if position is not None:
        right, up, depth = view_coordinates(*position)
        origin_x += diameter * 0.13 * tanh(2 * right)
        origin_y -= diameter * 0.13 * tanh(2 * up)
        reach *= 1 - 0.12 * tanh(2 * depth)

    endpoints = []
    for (name, _, bright, muted), (right, up, depth) in zip(AXES, axes):
        endpoints.append((depth, right, up, name, bright, muted))
        endpoints.append((-depth, -right, -up, "", bright, muted))
    cap = max(8, round(diameter * 0.15))
    font = axis_font(max(12, round(cap * 1.45)))
    stroke = max(3, round(diameter * 0.07))
    for depth, right, up, label, bright, muted in sorted(endpoints, key=lambda endpoint: endpoint[0], reverse=True):
        if label:
            distance = reach / (1 + 0.13 * depth)
            x, y = origin_x + right * distance, origin_y - up * distance
            pen.line((origin_x, origin_y, x, y), fill=muted if depth > 0 else bright, width=stroke)
            pen.ellipse((x - cap, y - cap, x + cap, y + cap), fill=bright, outline=INK, width=2)
            pen.text((x, y), label, font=font, fill=INK, anchor="mm")
        else:
            dx, dy = right * reach * 0.86, -up * reach * 0.86
            for start, stop in ((0.16, 0.40), (0.52, 0.76)):
                pen.line((origin_x + dx * start, origin_y + dy * start,
                          origin_x + dx * stop, origin_y + dy * stop), fill=muted, width=2)
            x, y = origin_x + dx, origin_y + dy
            radius = cap * 0.42
            pen.ellipse((x - radius, y - radius, x + radius, y + radius), fill=background, outline=muted, width=2)

    hub = max(3, round(diameter * 0.06))
    pen.ellipse((origin_x - hub, origin_y - hub, origin_x + hub, origin_y + hub), fill=HUB, outline=INK, width=1)
    output = tile.resize((diameter, diameter), Image.Resampling.LANCZOS)
    image.paste(output, (center[0] - diameter // 2, center[1] - diameter // 2), output)
