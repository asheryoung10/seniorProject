"""Frames and rough regions used by the depth diagnosis and matcher comparison."""
FRAMES = {112: 'sofa', 133: 'plain wall + door', 205: 'floor + chair', 261: 'box + blinds + floor'}
REGIONS = {  # rough rectangles x0, y0, x1, y1 in the rectified left image
    112: {'sofa': (40, 120, 520, 330)}, 133: {'plain wall': (60, 20, 520, 230)},
    205: {'floor': (60, 150, 420, 330)}, 261: {'floor': (60, 240, 520, 330), 'blinds': (160, 40, 520, 200)}}
