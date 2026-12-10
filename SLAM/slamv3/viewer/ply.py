"""Binary PLY point clouds (x, y, z float32 + red, green, blue uint8), readable by Open3D, MeshLab and CloudCompare."""
from __future__ import annotations

from pathlib import Path

import numpy as np

_TYPES = {'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8', 'uchar': 'u1', 'uint8': 'u1', 'char': 'i1',
          'int8': 'i1', 'ushort': 'u2', 'uint16': 'u2', 'short': 'i2', 'int16': 'i2', 'uint': 'u4', 'uint32': 'u4',
          'int': 'i4', 'int32': 'i4'}


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray | None = None) -> Path:
    """rgb: (N, 3) or (N,) uint8 (grey); None = mid grey."""
    xyz = np.asarray(xyz, np.float32).reshape(-1, 3)
    if rgb is None:
        rgb = np.full((len(xyz), 3), 180, np.uint8)
    rgb = np.asarray(rgb, np.uint8)
    if rgb.ndim == 1:
        rgb = np.repeat(rgb[:, None], 3, 1)
    data = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    data['x'], data['y'], data['z'] = xyz.T
    data['red'], data['green'], data['blue'] = rgb.T
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {len(xyz)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as stream:
        stream.write(header.encode('ascii'))
        stream.write(data.tobytes())
    return path


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(xyz float32 (N,3), rgb uint8 (N,3)) from a binary little-endian PLY's vertex element."""
    with open(path, 'rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError(f'{path} is not a PLY file')
        props, count, fmt, in_vertex = [], 0, '', False
        while True:
            line = stream.readline().decode('ascii', 'replace').strip()
            if line == 'end_header':
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == 'format':
                fmt = parts[1]
            elif parts[0] == 'element':
                in_vertex = parts[1] == 'vertex'
                if in_vertex:
                    count = int(parts[2])
            elif parts[0] == 'property' and in_vertex:
                if parts[1] == 'list':
                    raise ValueError('list properties in the vertex element are not supported')
                props.append((parts[2], '<' + _TYPES[parts[1]]))
        if fmt != 'binary_little_endian':
            raise ValueError(f'only binary_little_endian PLY is supported (got {fmt})')
        data = np.frombuffer(stream.read(count * np.dtype(props).itemsize), dtype=props, count=count)
    xyz = np.c_[data['x'], data['y'], data['z']].astype(np.float32)
    names = data.dtype.names
    if 'red' in names:
        rgb = np.c_[data['red'], data['green'], data['blue']]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * (255 if rgb.max() <= 1 else 1), 0, 255)
        rgb = rgb.astype(np.uint8)
    else:
        rgb = np.full((count, 3), 180, np.uint8)
    return xyz, rgb
