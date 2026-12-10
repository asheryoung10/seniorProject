"""OpenGL view of a point cloud with the camera trajectory (PySide6 QOpenGLWidget, GLSL 330 core; no PyOpenGL needed).

Mouse: left-drag orbit, right-drag (or shift+left) pan, wheel zoom. Keys: W/A/S/D/Q/E fly, Shift = faster.
`camera_view = True` renders from the selected trajectory pose with the camera's own intrinsics, letterboxed to the
image aspect, so the view lines up pixel for pixel with the rectified photo of that frame.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QMatrix4x4, QSurfaceFormat, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram, QOpenGLVertexArrayObject
from PySide6.QtOpenGLWidgets import QOpenGLWidget

GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST, GL_PROGRAM_POINT_SIZE = 0x4000, 0x0100, 0x0B71, 0x8642
GL_POINTS, GL_LINES, GL_LINE_STRIP, GL_FLOAT = 0, 1, 3, 0x1406

POINT_VS = """#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 rgb;
uniform mat4 mvp; uniform mat4 mv; uniform float psize; uniform float pscale; uniform int mode; uniform vec3 up;
uniform float hmin; uniform float hmax;
out vec3 col;
vec3 ramp(float t) { return clamp(vec3(1.5 - abs(4.0 * t - 3.0), 1.5 - abs(4.0 * t - 2.0), 1.5 - abs(4.0 * t - 1.0)), 0.0, 1.0); }
void main() {
    gl_Position = mvp * vec4(pos, 1.0);
    float z = max(-(mv * vec4(pos, 1.0)).z, 0.01);
    gl_PointSize = clamp(psize * 0.002 * pscale / z, 1.0, 12.0);
    if (mode == 0) col = rgb;
    else col = mix(ramp(clamp((dot(pos, up) - hmin) / (hmax - hmin), 0.0, 1.0)), rgb, 0.3);
}"""
POINT_FS = """#version 330 core
in vec3 col; out vec4 frag;
void main() {
    vec2 d = gl_PointCoord * 2.0 - 1.0; float r = dot(d, d);
    if (r > 1.0) discard;
    frag = vec4(col * (1.0 - 0.25 * r), 1.0);
}"""
LINE_VS = """#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 colour;
uniform mat4 mvp; uniform float psize;
out vec3 col;
void main() { gl_Position = mvp * vec4(pos, 1.0); gl_PointSize = psize; col = colour; }"""
LINE_FS = """#version 330 core
in vec3 col; out vec4 frag;
void main() { frag = vec4(col, 1.0); }"""


def default_format() -> QSurfaceFormat:
    """Call QSurfaceFormat.setDefaultFormat(default_format()) before creating the QApplication."""
    f = QSurfaceFormat()
    f.setVersion(4, 1)
    f.setProfile(QSurfaceFormat.CoreProfile)
    f.setDepthBufferSize(24)
    f.setSamples(4)
    return f


def projection_from_intrinsics(K: np.ndarray, size: tuple[int, int], near: float, far: float) -> QMatrix4x4:
    """OpenGL projection that reproduces pinhole intrinsics (pixel v down, camera looking along +Z)."""
    w, h = size
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return QMatrix4x4(2 * fx / w, 0, 1 - 2 * cx / w, 0,
                      0, 2 * fy / h, 2 * cy / h - 1, 0,
                      0, 0, -(far + near) / (far - near), -2 * far * near / (far - near),
                      0, 0, -1, 0)


class CloudView(QOpenGLWidget):
    viewChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 240)
        self._pending_cloud = self._pending_lines = None
        self.n_points, self.line_spans = 0, []
        self.point_size, self.colour_mode, self.show_path = 3.0, 0, True
        self.up = np.array([0, -1.0, 0])
        self.target, self.dist, self.yaw, self.pitch = np.zeros(3), 5.0, 0.6, 0.5
        self.hrange = (-1.0, 3.0)
        self.poses: np.ndarray | None = None
        self.breaks = np.zeros(2, int)
        self.loops: list[tuple[np.ndarray, np.ndarray]] = []
        self.current, self.camera_view = 0, False
        self.K, self.image_size = None, (640, 400)
        self.keys, self.last, self.fast = set(), None, False
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._fly)

    # ---------------------------------------------------------------- data
    def set_cloud(self, xyz: np.ndarray, rgb: np.ndarray, frame: bool = True):
        """rgb: (N, 3) or (N,) uint8."""
        rgb = np.asarray(rgb)
        if rgb.ndim == 1:
            rgb = np.repeat(rgb[:, None], 3, 1)
        self._pending_cloud = (np.ascontiguousarray(xyz, np.float32), np.ascontiguousarray(rgb, np.float32) / 255.0)
        if len(xyz):
            hgt = xyz @ self.up.astype(np.float32)
            self.hrange = (float(np.percentile(hgt, 1)), float(np.percentile(hgt, 99)))
            if frame:
                lo, hi = np.percentile(xyz, 2, 0), np.percentile(xyz, 98, 0)
                self.target, self.dist = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) * .8
        self.update()

    def clear(self):
        self.set_cloud(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), frame=False)
        self.poses, self.loops = None, []
        self._rebuild_lines()

    def set_camera(self, K: np.ndarray, image_size: tuple[int, int]):
        self.K, self.image_size = np.asarray(K, float), tuple(image_size)

    def set_trajectory(self, poses: np.ndarray, frames: np.ndarray | None = None, loops: list | None = None):
        """poses: (N, 4, 4) T_world_camera. loops: [(index_a, index_b)] into poses."""
        self.poses = np.asarray(poses, float)
        c = self.poses[:, :3, 3]
        step = np.linalg.norm(np.diff(c, axis=0), axis=1) if len(c) > 1 else np.zeros(0)
        jump = step > max(0.5, 20 * np.median(step)) if len(step) else step.astype(bool)
        if frames is not None and len(frames) > 1:
            jump |= np.diff(np.asarray(frames)) > 30
        self.breaks = np.r_[0, np.nonzero(jump)[0] + 1, len(c)]
        if len(self.poses):
            u = -self.poses[:, :3, 1].mean(0)            # cameras are held roughly level: image -y is up
            self.up = u / np.linalg.norm(u)
        self.loops = [(c[a], c[b]) for a, b in (loops or [])]
        self.current = min(self.current, max(len(c) - 1, 0))
        self._rebuild_lines()
        self.update()

    def set_current(self, i: int):
        if self.poses is None or not len(self.poses):
            return
        self.current = int(np.clip(i, 0, len(self.poses) - 1))
        self._rebuild_lines()
        self.update()

    @staticmethod
    def _frustum(T, s, colour):
        C, R = T[:3, 3], T[:3, :3]
        corners = [C + R @ np.array([x * .8, y * .5, 1.0]) * s for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        seg = []
        for c in corners:
            seg += [C, c]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            seg += [a, b]
        seg += [C, C - R[:, 1] * s * .9]
        return np.array(seg), np.tile(colour, (len(seg), 1))

    def _rebuild_lines(self):
        if self.poses is None or not len(self.poses):
            self._pending_lines = (np.zeros((0, 3)), np.zeros((0, 3)), [])
            self.update()
            return
        c = self.poses[:, :3, 3]
        n = len(c)
        t = np.linspace(0, 1, n)[:, None]
        pos, col = [c], [(1 - t) * np.array([.25, .55, 1.0]) + t * np.array([1.0, .75, .2])]   # blue start -> amber end
        span = float(np.ptp(c, 0).max()) or 1.0
        spans = [('strip', int(a), int(b - a)) for a, b in zip(self.breaks[:-1], self.breaks[1:]) if b - a > 1] + [('points', 0, n)]
        k = n
        if self.loops:
            segs = np.array([p for ab in self.loops for p in ab])
            pos.append(segs); col.append(np.tile((.95, .35, .55), (len(segs), 1)))
            spans.append(('lines', k, len(segs))); k += len(segs)
        start = k
        for j in range(0, n, max(1, n // 25)):
            p, cc = self._frustum(self.poses[j], span * .015, (.35, .4, .5))
            pos.append(p); col.append(cc); k += len(p)
        spans.append(('lines', start, k - start))
        p, cc = self._frustum(self.poses[self.current], span * .04, (1, .9, .2))
        pos.append(p); col.append(cc)
        spans.append(('current', k, len(p)))
        self._pending_lines = (np.vstack(pos), np.vstack(col), spans)

    # ---------------------------------------------------------------- camera
    def _basis(self):
        u = self.up
        a = np.array([1., 0, 0]) if abs(u[0]) < .9 else np.array([0, 0, 1.])
        e1 = np.cross(u, a); e1 /= np.linalg.norm(e1)
        return e1, np.cross(u, e1), u

    def eye_target_up(self):
        if self.camera_view and self.poses is not None and len(self.poses):
            T = self.poses[self.current]
            return T[:3, 3], T[:3, 3] + T[:3, 2], -T[:3, 1]
        e1, e2, u = self._basis()
        d = math.cos(self.pitch) * (math.cos(self.yaw) * e1 + math.sin(self.yaw) * e2) + math.sin(self.pitch) * u
        return self.target + self.dist * d, self.target, u

    def view_top(self):
        self.camera_view, self.pitch = False, 1.5
        self.update()

    def reset_view(self):
        self.yaw, self.pitch, self.camera_view = 0.6, 0.5, False
        self.update()

    def follow(self, i: int, back: float = 1.5):
        """Third-person view behind and above pose i (for flying along the path)."""
        if self.poses is None:
            return
        T = self.poses[int(np.clip(i, 0, len(self.poses) - 1))]
        self.target = T[:3, 3] + T[:3, 2] * 1.0
        f = T[:3, 2]
        e1, e2, u = self._basis()
        self.yaw = math.atan2(-(f @ e2), -(f @ e1))
        self.pitch, self.dist = 0.35, back
        self.update()

    # ---------------------------------------------------------------- GL
    def initializeGL(self):
        self.gl = self.context().functions()
        self.gl.glClearColor(.07, .08, .10, 1)
        self.gl.glEnable(GL_DEPTH_TEST)
        self.gl.glEnable(GL_PROGRAM_POINT_SIZE)
        self.pprog, self.lprog = QOpenGLShaderProgram(self), QOpenGLShaderProgram(self)
        for prog, vs, fs in ((self.pprog, POINT_VS, POINT_FS), (self.lprog, LINE_VS, LINE_FS)):
            prog.addShaderFromSourceCode(QOpenGLShader.Vertex, vs)
            prog.addShaderFromSourceCode(QOpenGLShader.Fragment, fs)
            if not prog.link():
                raise RuntimeError(prog.log())
        self.pvao, self.lvao = QOpenGLVertexArrayObject(self), QOpenGLVertexArrayObject(self)
        self.pvao.create(); self.lvao.create()
        self.pbuf = [QOpenGLBuffer(QOpenGLBuffer.VertexBuffer) for _ in range(2)]
        self.lbuf = [QOpenGLBuffer(QOpenGLBuffer.VertexBuffer) for _ in range(2)]
        for b in self.pbuf + self.lbuf:
            b.create()

    def _upload(self, vao, prog, bufs, arrays):
        vao.bind(); prog.bind()
        for loc, (b, arr) in enumerate(zip(bufs, arrays)):
            data = np.ascontiguousarray(arr, np.float32)
            b.bind(); b.allocate(data.tobytes(), data.nbytes)
            prog.enableAttributeArray(loc); prog.setAttributeBuffer(loc, GL_FLOAT, 0, 3, 0)
        vao.release()

    def paintGL(self):
        gl = self.gl
        if self._pending_cloud is not None:
            xyz, rgb = self._pending_cloud
            self._pending_cloud = None
            self._upload(self.pvao, self.pprog, self.pbuf, (xyz, rgb))
            self.n_points = len(xyz)
        if self._pending_lines is not None:
            pos, col, self.line_spans = self._pending_lines
            self._pending_lines = None
            self._upload(self.lvao, self.lprog, self.lbuf, (pos, col))
        dpr = self.devicePixelRatioF()
        W, H = int(self.width() * dpr), int(self.height() * dpr)
        gl.glViewport(0, 0, W, H)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        eye, target, up = self.eye_target_up()
        view = QMatrix4x4()
        view.lookAt(QVector3D(*eye), QVector3D(*target), QVector3D(*up))
        far = max(self.dist, 1) * 20 + 50
        if self.camera_view and self.K is not None:
            iw, ih = self.image_size
            scale = min(W / iw, H / ih)
            vw, vh = int(iw * scale), int(ih * scale)
            gl.glViewport((W - vw) // 2, (H - vh) // 2, vw, vh)
            proj = projection_from_intrinsics(self.K, self.image_size, 0.3, far)
            pscale = self.K[1, 1] * scale
        else:
            fov = 60.0
            proj = QMatrix4x4()
            proj.perspective(fov, W / max(H, 1), 0.05, far)
            pscale = H / (2 * math.tan(math.radians(fov) / 2))
        mvp = proj * view
        if self.n_points:
            self.pprog.bind(); self.pvao.bind()
            self.pprog.setUniformValue('mvp', mvp); self.pprog.setUniformValue('mv', view)
            self.pprog.setUniformValue1f('psize', float(self.point_size)); self.pprog.setUniformValue1f('pscale', float(pscale))
            self.pprog.setUniformValue1i('mode', int(self.colour_mode)); self.pprog.setUniformValue('up', QVector3D(*self.up))
            self.pprog.setUniformValue1f('hmin', float(self.hrange[0])); self.pprog.setUniformValue1f('hmax', float(self.hrange[1]))
            gl.glDrawArrays(GL_POINTS, 0, self.n_points)
            self.pvao.release()
        if self.show_path and self.line_spans:
            gl.glDisable(GL_DEPTH_TEST)
            self.lprog.bind(); self.lvao.bind(); self.lprog.setUniformValue('mvp', mvp)
            for kind, start, count in self.line_spans:
                if self.camera_view and kind == 'current':
                    continue
                self.lprog.setUniformValue1f('psize', float((4 if kind == 'points' else 1) * dpr))
                mode = {'strip': GL_LINE_STRIP, 'points': GL_POINTS}.get(kind, GL_LINES)
                gl.glDrawArrays(mode, start, count)
            self.lvao.release()
            gl.glEnable(GL_DEPTH_TEST)

    # ---------------------------------------------------------------- input
    def mousePressEvent(self, e):
        self.last = e.position()
        self.setFocus()

    def mouseMoveEvent(self, e):
        if self.last is None:
            return
        d = e.position() - self.last
        self.last = e.position()
        if self.camera_view:
            self._leave_camera_view()
        if e.buttons() & Qt.RightButton or (e.buttons() & Qt.LeftButton and e.modifiers() & Qt.ShiftModifier):
            eye, target, up = self.eye_target_up()
            f = target - eye; f /= np.linalg.norm(f)
            r = np.cross(f, up); r /= np.linalg.norm(r)
            u = np.cross(r, f)
            s = self.dist * .0015
            self.target = self.target - r * d.x() * s + u * d.y() * s
        elif e.buttons() & Qt.LeftButton:
            self.yaw -= d.x() * .008
            self.pitch = float(np.clip(self.pitch + d.y() * .008, -1.55, 1.55))
        self.viewChanged.emit()
        self.update()

    def mouseReleaseEvent(self, e):
        self.last = None

    def wheelEvent(self, e):
        if self.camera_view:
            self._leave_camera_view()
        self.dist = max(self.dist * .9 ** (e.angleDelta().y() / 120), .05)
        self.viewChanged.emit()
        self.update()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_W, Qt.Key_A, Qt.Key_S, Qt.Key_D, Qt.Key_Q, Qt.Key_E):
            self.keys.add(e.key())
            self.fast = bool(e.modifiers() & Qt.ShiftModifier)
            if not self.timer.isActive():
                self.timer.start()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        self.keys.discard(e.key())
        if not self.keys:
            self.timer.stop()

    def _leave_camera_view(self):
        eye, target, _ = self.eye_target_up()
        self.camera_view = False
        self.target, self.dist = target.copy(), 1.0
        f = target - eye
        e1, e2, u = self._basis()
        self.pitch = -math.asin(float(np.clip(f @ u, -1, 1)))
        self.yaw = math.atan2(-(f @ e2), -(f @ e1))
        self.viewChanged.emit()

    def _fly(self):
        if self.camera_view:
            self._leave_camera_view()
        eye, target, up = self.eye_target_up()
        f = target - eye; f /= np.linalg.norm(f)
        r = np.cross(f, up); r /= np.linalg.norm(r)
        k = self.keys
        v = f * ((Qt.Key_W in k) - (Qt.Key_S in k)) + r * ((Qt.Key_D in k) - (Qt.Key_A in k)) + self.up * ((Qt.Key_E in k) - (Qt.Key_Q in k))
        self.target = self.target + v * .05 * (4 if self.fast else 1)
        self.update()
