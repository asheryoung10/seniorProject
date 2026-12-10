"""Native Qt 3D view of VO poses and sparse reconstructed landmarks."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QStyle, QVBoxLayout, QWidget

from sparse_map import SparsePointMap, camera_frustum


def view_points(points):
    # Camera coordinates: X right, Y down, Z forward. Put -Y on the screen's up axis.
    return np.asarray(points)[..., [0, 2, 1]] * np.array([1., 1., -1.])


class Trajectory3DWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.point_map = SparsePointMap()
        # Display-only cap for SGBM points; finer voxels than the sparse map.
        self.dense_map = SparsePointMap(voxel_size=.06, max_points=40000)
        self.poses, self.truths = [], []
        self.intrinsic = None
        self.image_size = None
        self.pose_available = True
        self.center = np.zeros(3)
        self.radius = 2.
        self.last_geometry = None
        self.figure = Figure(figsize=(6, 5), facecolor='#f9faf9')
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setToolTip('Drag to rotate; middle-drag to pan; scroll to zoom')
        self.ax = self.figure.add_subplot(111, projection='3d')
        self.figure.subplots_adjust(left=0, right=.90, bottom=.06, top=.99)
        self.ax.set_facecolor('#f9faf9')
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Z (m)')
        self.ax.set_zlabel('-Y (m)')
        self.ax.set_box_aspect((1, 1, 1))
        self.ax.view_init(elev=24, azim=-63)
        self.ax.mouse_init(rotate_btn=1, zoom_btn=3)
        self.path, = self.ax.plot([], [], [], color='#cf3b38', linewidth=1.7, label='Python stereo VO')
        self.truth, = self.ax.plot([], [], [], color='#383e3c', linewidth=1.4, label='Ground truth')
        self.current, = self.ax.plot([], [], [], marker='o', color='#087e68', markersize=5, linestyle='none')
        self.cloud = self.ax.scatter([], [], [], s=2, c=[], cmap='gray', vmin=0, vmax=1, depthshade=False, alpha=.7)
        self.dense_cloud = self.ax.scatter([], [], [], s=1, c=[], cmap='gray', vmin=0, vmax=1, depthshade=False,
                                           alpha=.5)
        self.cameras = Line3DCollection(np.zeros((1, 2, 3)), colors='#8c9fbe', linewidths=.55)
        self.current_camera = Line3DCollection(np.zeros((1, 2, 3)), colors='#ba8c13', linewidths=1.4)
        self.ax.add_collection3d(self.cameras)
        self.ax.add_collection3d(self.current_camera)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        toolbar = QHBoxLayout()
        self.points_toggle = QCheckBox('Sparse points')
        self.points_toggle.setChecked(True)
        self.dense_toggle = QCheckBox('Dense points')
        self.dense_toggle.setChecked(True)
        self.dense_toggle.setToolTip('SGBM depth-map points (when the session computes dense depth)')
        self.camera_toggle = QCheckBox('Camera poses')
        self.camera_toggle.setChecked(True)
        self.auto_fit = QCheckBox('Auto fit')
        self.auto_fit.setChecked(True)
        self.fit_button = QPushButton()
        self.fit_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        self.fit_button.setToolTip('Fit visible map and restore viewing angle')
        self.fit_button.clicked.connect(self.fit_view)
        self.points_toggle.toggled.connect(self.redraw)
        self.camera_toggle.toggled.connect(self.redraw)
        self.dense_toggle.toggled.connect(self.redraw)
        self.count = QLabel('0 sparse points')
        for widget in [self.points_toggle, self.dense_toggle, self.camera_toggle, self.auto_fit, self.fit_button]:
            toolbar.addWidget(widget)
        toolbar.addStretch()
        toolbar.addWidget(self.count)
        layout.addLayout(toolbar)
        layout.addWidget(self.canvas, 1)
        self.canvas.mpl_connect('scroll_event', self.scroll_zoom)
        self.set_limits()

    def reset(self):
        self.point_map.clear()
        self.dense_map.clear()
        self.poses, self.truths = [], []
        self.intrinsic = self.image_size = None
        self.pose_available = True
        self.last_geometry = None
        self.center, self.radius = np.zeros(3), 2.
        self.set_limits()
        self.redraw()

    def ingest(self, packet):
        self.pose_available = packet['pose'] is not None
        points = packet.get('map_points_world', np.empty((0, 3)))
        colors = packet.get('map_intensities', np.empty(0, np.uint8))
        self.point_map.add(points, colors)
        self.dense_map.add(packet.get('dense_points_world', np.empty((0, 3))),
                           packet.get('dense_intensities', np.empty(0, np.uint8)))
        self.intrinsic = packet.get('intrinsic')
        self.image_size = (packet['left'].shape[1], packet['left'].shape[0])

    def update_poses(self, poses, truths, show_truth):
        self.poses = poses
        self.truths = truths if show_truth else []
        self.redraw()

    def set_limits(self):
        for setter, center in zip([self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim], self.center):
            setter(center - self.radius, center + self.radius)

    def geometry_bounds(self):
        blocks = []
        if len(self.poses):
            blocks.append(view_points(np.asarray(self.poses)[:, :3, 3]))
        if len(self.truths):
            blocks.append(view_points(np.asarray(self.truths)[:, :3, 3]))
        points, _ = self.point_map.arrays()
        if self.points_toggle.isChecked() and len(points):
            blocks.append(view_points(points))
        dense, _ = self.dense_map.arrays()
        if self.dense_toggle.isChecked() and len(dense):
            blocks.append(view_points(dense))
        if not blocks:
            return np.zeros(3), 2.
        geometry = np.concatenate(blocks)
        low, high = geometry.min(axis=0), geometry.max(axis=0)
        return (low + high) / 2, max(1., float(np.max(high - low)) * .6)

    def fit_view(self):
        self.center, self.radius = self.geometry_bounds()
        self.ax.view_init(elev=24, azim=-63)
        self.set_limits()
        self.redraw()

    def scroll_zoom(self, event):
        if event.inaxes != self.ax:
            return
        self.auto_fit.setChecked(False)
        limits = np.array([self.ax.get_xlim(), self.ax.get_ylim(), self.ax.get_zlim()])
        self.center = limits.mean(axis=1)
        self.radius = max(.02, float(np.max(limits[:, 1] - limits[:, 0])) / 2 * (.85 if event.button == 'up' else 1.18))
        self.set_limits()
        self.canvas.draw_idle()

    def redraw(self, *_):
        positions = view_points(np.asarray(self.poses)[:, :3, 3]) if len(self.poses) else np.empty((0, 3))
        self.path.set_data_3d(positions.T)
        self.current.set_data_3d(positions[-1:].T)
        self.current.set_visible(self.pose_available)
        truth = view_points(np.asarray(self.truths)[:, :3, 3]) if len(self.truths) else np.empty((0, 3))
        self.truth.set_data_3d(truth.T)
        self.truth.set_visible(bool(len(truth)))
        points, colors = self.point_map.arrays()
        visible_points = view_points(points)
        self.cloud.set_offsets(visible_points[:, :2])
        self.cloud.set_3d_properties(visible_points[:, 2], zdir='z')
        self.cloud.set_array(colors.astype(float) / 255.)
        self.cloud.set_visible(self.points_toggle.isChecked())
        dense, dense_colors = self.dense_map.arrays()
        visible_dense = view_points(dense)
        self.dense_cloud.set_offsets(visible_dense[:, :2])
        self.dense_cloud.set_3d_properties(visible_dense[:, 2], zdir='z')
        self.dense_cloud.set_array(dense_colors.astype(float) / 255.)
        self.dense_cloud.set_visible(self.dense_toggle.isChecked())
        self.count.setText(f'{len(points):,} sparse points' + (f' | {len(dense):,} dense' if len(dense) else ''))
        geometry_key = (len(self.poses), len(points), self.points_toggle.isChecked(), len(self.truths),
                        len(dense), self.dense_toggle.isChecked())
        if self.auto_fit.isChecked() and geometry_key != self.last_geometry:
            self.center, self.radius = self.geometry_bounds()
            self.set_limits()
        self.last_geometry = geometry_key
        if len(self.poses) and self.camera_toggle.isChecked() and self.intrinsic is not None:
            stride = max(1, len(self.poses) // 35)
            depth = max(.12, min(10., self.radius * .035))
            frusta = [camera_frustum(pose, self.intrinsic, self.image_size, depth)
                      for pose in self.poses[:-1:stride]]
            segments = np.concatenate(frusta) if frusta else np.empty((0, 2, 3))
            self.cameras.set_segments(view_points(segments))
            self.current_camera.set_segments(
                view_points(camera_frustum(self.poses[-1], self.intrinsic, self.image_size, depth))
                if self.pose_available else [])
        else:
            self.cameras.set_segments([])
            self.current_camera.set_segments([])
        self.canvas.draw_idle()
