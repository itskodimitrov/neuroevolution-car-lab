import math
import random
from typing import Dict, List, Optional, Tuple
import numpy as np


def chaikin_smooth(points: List[Tuple[float, float]], iterations: int = 2) -> List[Tuple[float, float]]:
    pts = list(points)
    for _ in range(iterations):
        new_pts = []
        n = len(pts)
        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            q = (0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1])
            r = (0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1])
            new_pts.extend([q, r])
        pts = new_pts
    return pts


def resample_closed_polyline(points: List[Tuple[float, float]], target_count: int = 44) -> List[Tuple[float, float]]:
    if len(points) < 3:
        return points
    n = len(points)
    segs = []
    total = 0.0
    for i in range(n):
        p0 = points[i]
        p1 = points[(i + 1) % n]
        d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        segs.append((p0, p1, d))
        total += d
    if total < 1e-6:
        return points

    step = total / target_count
    result = []
    acc = 0.0
    seg_idx = 0
    for k in range(target_count):
        target_d = k * step
        while seg_idx < n - 1 and acc + segs[seg_idx][2] < target_d:
            acc += segs[seg_idx][2]
            seg_idx += 1
        p0, p1, d = segs[seg_idx]
        t = (target_d - acc) / d if d > 1e-6 else 0.0
        t = max(0.0, min(1.0, t))
        result.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t))
    return result


PRESET_TRACKS: Dict[str, Dict] = {
    "classic": {
        "name": "Класическа Гран При",
        "half_width": 44.0,
        "points": [
            (220, 105), (380, 100), (540, 108), (650, 145),
            (705, 225), (710, 315), (675, 415), (595, 465),
            (500, 420), (415, 485), (300, 505), (185, 475),
            (115, 400), (98, 295), (118, 190), (160, 130),
        ],
    },
    "technical": {
        "name": "Технична с шикани",
        "half_width": 38.0,
        "points": [
            (180, 95), (340, 95), (460, 145), (550, 100),
            (675, 115), (715, 200), (650, 275), (705, 360),
            (670, 475), (550, 505), (455, 425), (370, 495),
            (240, 505), (125, 465), (95, 365), (170, 295),
            (105, 215), (120, 130),
        ],
    },
    "monza": {
        "name": "Високоскоростна (Монца)",
        "half_width": 42.0,
        "points": [
            (190, 95), (350, 92), (520, 92), (665, 105),
            (715, 170), (705, 255), (605, 285), (575, 345),
            (685, 405), (680, 490), (560, 515), (380, 512),
            (210, 512), (110, 480), (95, 395), (165, 330),
            (105, 250), (105, 145),
        ],
    },
    "serpent": {
        "name": "Серпентина (S-завои)",
        "half_width": 39.0,
        "points": [
            (210, 95), (370, 95), (500, 155), (620, 105),
            (710, 165), (695, 280), (565, 315), (470, 265),
            (370, 325), (465, 400), (605, 435), (580, 515),
            (405, 515), (245, 495), (125, 445), (100, 335),
            (185, 255), (110, 175),
        ],
    },
}


def generate_procedural_points(seed: Optional[int] = None) -> List[Tuple[float, float]]:
    """Generates a guaranteed simple (non-self-intersecting) closed racing circuit via radial harmonics."""
    rng = random.Random(seed)
    n = 18
    cx, cy = 400.0, 300.0
    rx_base = 275.0
    ry_base = 190.0

    # Random Fourier harmonics (low frequencies keep corners smooth & drivable)
    a2 = rng.uniform(-0.18, 0.18)
    p2 = rng.uniform(0, math.tau)
    a3 = rng.uniform(-0.16, 0.16)
    p3 = rng.uniform(0, math.tau)
    a4 = rng.uniform(-0.11, 0.11)
    p4 = rng.uniform(0, math.tau)
    a5 = rng.uniform(-0.07, 0.07)
    p5 = rng.uniform(0, math.tau)

    pts = []
    for i in range(n):
        theta = (i / n) * math.tau
        mod = (
            1.0
            + a2 * math.cos(2 * theta + p2)
            + a3 * math.cos(3 * theta + p3)
            + a4 * math.cos(4 * theta + p4)
            + a5 * math.cos(5 * theta + p5)
        )
        mod = max(0.56, min(1.22, mod))
        x = cx + rx_base * mod * math.cos(theta)
        y = cy + ry_base * mod * math.sin(theta)
        x = max(75.0, min(725.0, x))
        y = max(75.0, min(525.0, y))
        pts.append((x, y))
    return pts


class TrafficCar:
    """Slow-moving obstacle car cruising along the track for overtaking challenges."""

    def __init__(self, track_pos: float, lateral_offset: float, speed: float):
        self.track_pos = track_pos  # float index in [0, len(centerline))
        self.lateral_offset = lateral_offset
        self.speed = speed
        self.radius = 11.5
        self.x = 0.0
        self.y = 0.0
        self.angle = 0.0

    def update(self, track: "Track"):
        n = len(track.centerline)
        self.track_pos = (self.track_pos + self.speed) % n
        idx = int(self.track_pos) % n
        frac = self.track_pos - int(self.track_pos)
        p0 = track.centerline[idx]
        p1 = track.centerline[(idx + 1) % n]

        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = math.hypot(dx, dy) or 1.0
        nx = -dy / length
        ny = dx / length

        self.x = p0[0] + dx * frac + nx * self.lateral_offset
        self.y = p0[1] + dy * frac + ny * self.lateral_offset
        self.angle = math.atan2(dy, dx)

    def to_dict(self) -> Dict:
        return {
            "x": round(self.x, 1),
            "y": round(self.y, 1),
            "angle": round(self.angle, 3),
            "radius": self.radius,
        }


class Track:
    def __init__(
        self,
        preset: str = "classic",
        half_width: Optional[float] = None,
        custom_points: Optional[List[Tuple[float, float]]] = None,
        seed: Optional[int] = None,
    ):
        self.preset = preset
        self.seed = seed
        self.obstacles: List[Dict] = []
        self.ice_zones: List[Dict] = []
        self.traffic_enabled = False
        self.traffic: List[TrafficCar] = []
        self._next_item_id = 1

        if custom_points and len(custom_points) >= 5:
            self.name = "Потребителска писта"
            self.half_width = float(half_width or 40.0)
            smoothed = chaikin_smooth(custom_points, iterations=2)
            self.centerline = resample_closed_polyline(smoothed, target_count=48)
        elif preset == "random":
            self.name = f"Случайна писта #{seed if seed is not None else 'R'}"
            self.half_width = float(half_width or 42.0)
            base = generate_procedural_points(seed)
            smoothed = chaikin_smooth(base, iterations=2)
            self.centerline = resample_closed_polyline(smoothed, target_count=48)
        else:
            cfg = PRESET_TRACKS.get(preset, PRESET_TRACKS["classic"])
            self.name = cfg["name"]
            self.half_width = float(half_width if half_width is not None else cfg["half_width"])
            smoothed = chaikin_smooth(cfg["points"], iterations=2)
            self.centerline = resample_closed_polyline(smoothed, target_count=48)

        # Ensure clockwise orientation (consistent inner/outer walls)
        area = 0.0
        n = len(self.centerline)
        for i in range(n):
            x1, y1 = self.centerline[i]
            x2, y2 = self.centerline[(i + 1) % n]
            area += (x2 - x1) * (y2 + y1)
        if area > 0:
            self.centerline.reverse()

        self.outer_points: List[Tuple[float, float]] = []
        self.inner_points: List[Tuple[float, float]] = []
        self.walls: List[Tuple[float, float, float, float]] = []
        self.curb_segments: List[Dict] = []
        self._build_geometry()

    def _build_geometry(self):
        n = len(self.centerline)
        self.outer_points = []
        self.inner_points = []
        self.walls = []
        self.curb_segments = []

        for i in range(n):
            p_prev = self.centerline[(i - 1) % n]
            p_curr = self.centerline[i]
            p_next = self.centerline[(i + 1) % n]

            dx = p_next[0] - p_prev[0]
            dy = p_next[1] - p_prev[1]
            length = math.hypot(dx, dy) or 1.0
            nx = -dy / length
            ny = dx / length

            self.outer_points.append((round(p_curr[0] - nx * self.half_width, 1), round(p_curr[1] - ny * self.half_width, 1)))
            self.inner_points.append((round(p_curr[0] + nx * self.half_width, 1), round(p_curr[1] + ny * self.half_width, 1)))

            # Detect sharp curvature for visual F1 apex kerbs
            v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            l1 = math.hypot(v1x, v1y) or 1.0
            l2 = math.hypot(v2x, v2y) or 1.0
            cross = (v1x * v2y - v1y * v2x) / (l1 * l2)
            if abs(cross) > 0.16:
                side = "inner" if cross > 0 else "outer"
                self.curb_segments.append({"idx": i, "side": side})

        for i in range(n):
            o1 = self.outer_points[i]
            o2 = self.outer_points[(i + 1) % n]
            i1 = self.inner_points[i]
            i2 = self.inner_points[(i + 1) % n]
            self.walls.append((o1[0], o1[1], o2[0], o2[1]))
            self.walls.append((i1[0], i1[1], i2[0], i2[1]))

        # Precompute NumPy arrays for vectorized raycasting & distance checks
        w = np.array(self.walls, dtype=np.float64)
        self.wall_x1 = w[:, 0]
        self.wall_y1 = w[:, 1]
        self.wall_sx = w[:, 2] - w[:, 0]
        self.wall_sy = w[:, 3] - w[:, 1]

        c = np.array(self.centerline, dtype=np.float64)
        c_next = np.roll(c, -1, axis=0)
        self.c_x1 = c[:, 0]
        self.c_y1 = c[:, 1]
        self.c_dx = c_next[:, 0] - c[:, 0]
        self.c_dy = c_next[:, 1] - c[:, 1]
        self.c_len_sq = np.maximum(1e-8, self.c_dx ** 2 + self.c_dy ** 2)
        self.center_np = c

    def add_obstacle(self, x: float, y: float, radius: float = 11.0):
        # Prevent placing right on top of start line
        sx, sy, _ = self.get_start_pose()
        if math.hypot(x - sx, y - sy) < 42.0:
            return
        self.obstacles.append({
            "id": self._next_item_id,
            "x": round(float(x), 1),
            "y": round(float(y), 1),
            "radius": float(radius),
        })
        self._next_item_id += 1

    def add_ice_zone(self, x: float, y: float, radius: float = 34.0, grip: float = 0.22):
        self.ice_zones.append({
            "id": self._next_item_id,
            "x": round(float(x), 1),
            "y": round(float(y), 1),
            "radius": float(radius),
            "grip": float(grip),
        })
        self._next_item_id += 1

    def clear_hazards(self):
        self.obstacles.clear()
        self.ice_zones.clear()

    def set_traffic(self, enabled: bool):
        self.traffic_enabled = bool(enabled)
        if self.traffic_enabled:
            n = len(self.centerline)
            self.traffic = [
                TrafficCar(n * 0.22, lateral_offset=-12.0, speed=0.055),
                TrafficCar(n * 0.52, lateral_offset=13.0, speed=0.065),
                TrafficCar(n * 0.78, lateral_offset=-10.0, speed=0.050),
            ]
            for tc in self.traffic:
                tc.update(self)
        else:
            self.traffic = []

    def step_traffic(self):
        if self.traffic_enabled:
            for tc in self.traffic:
                tc.update(self)

    def get_dynamic_circles(self) -> np.ndarray:
        """Returns (K, 3) array of [x, y, radius] for all obstacles + active traffic."""
        items = [(o["x"], o["y"], o["radius"]) for o in self.obstacles]
        if self.traffic_enabled:
            for tc in self.traffic:
                items.append((tc.x, tc.y, tc.radius))
        if not items:
            return np.empty((0, 3), dtype=np.float64)
        return np.array(items, dtype=np.float64)

    def distance_to_centerline_batch(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorized minimum distance from M points (xs, ys) to centerline polyline."""
        # Shapes: (M, 1) vs (1, N)
        px = xs[:, None] - self.c_x1[None, :]
        py = ys[:, None] - self.c_y1[None, :]
        t = np.clip((px * self.c_dx[None, :] + py * self.c_dy[None, :]) / self.c_len_sq[None, :], 0.0, 1.0)
        proj_x = self.c_x1[None, :] + t * self.c_dx[None, :]
        proj_y = self.c_y1[None, :] + t * self.c_dy[None, :]
        dists = np.hypot(xs[:, None] - proj_x, ys[:, None] - proj_y)
        return np.min(dists, axis=1)

    def raycast_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        angles: np.ndarray,
        ray_rel_angles: np.ndarray,
        max_len: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Fully vectorized NumPy raycasting for M cars x R rays against W walls and K circular hazards.
        Returns:
          closest_dist: (M, R)
          hit_type:     (M, R) 0=none, 1=wall, 2=obstacle/traffic
          end_x:        (M, R)
          end_y:        (M, R)
        """
        m = len(xs)
        r = len(ray_rel_angles)
        ray_angles = angles[:, None] + ray_rel_angles[None, :]  # (M, R)
        rdx = np.cos(ray_angles)
        rdy = np.sin(ray_angles)

        # Ray vectors scaled by max_len: (M, R, 1)
        rex = (rdx * max_len)[:, :, None]
        rey = (rdy * max_len)[:, :, None]

        sx = self.wall_sx[None, None, :]  # (1, 1, W)
        sy = self.wall_sy[None, None, :]

        denom = rex * sy - rey * sx  # (M, R, W)
        valid_denom = np.abs(denom) > 1e-8
        safe_denom = np.where(valid_denom, denom, 1.0)

        qpx = self.wall_x1[None, None, :] - xs[:, None, None]
        qpy = self.wall_y1[None, None, :] - ys[:, None, None]

        t = (qpx * sy - qpy * sx) / safe_denom
        u = (qpx * rey - qpy * rex) / safe_denom

        hit = valid_denom & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)
        dists = np.where(hit, t * max_len, max_len)
        closest = np.min(dists, axis=2)  # (M, R)
        hit_type = np.where(closest < max_len - 1e-3, 1, 0)

        # Ray-circle intersections against obstacles & moving traffic
        circles = self.get_dynamic_circles()
        if circles.shape[0] > 0:
            # Vector from circle center to ray origin: oc = origin - center
            ocx = xs[:, None, None] - circles[None, None, :, 0]  # (M, 1, K)
            ocy = ys[:, None, None] - circles[None, None, :, 1]
            rad = circles[None, None, :, 2]  # (1, 1, K)

            # b = dot(oc, d), c = dot(oc, oc) - r^2
            b = ocx * rdx[:, :, None] + ocy * rdy[:, :, None]  # (M, R, K)
            c = (ocx * ocx + ocy * ocy) - (rad * rad)
            disc = b * b - c
            valid_c = disc >= 0.0
            sqrt_disc = np.sqrt(np.where(valid_c, disc, 0.0))
            t_hit = -b - sqrt_disc
            hit_c = valid_c & (t_hit >= 0.0) & (t_hit <= max_len)
            c_dists = np.where(hit_c, t_hit, max_len)
            min_c = np.min(c_dists, axis=2)  # (M, R)
            obs_closer = min_c < closest
            closest = np.where(obs_closer, min_c, closest)
            hit_type = np.where(obs_closer, 2, hit_type)

        end_x = xs[:, None] + rdx * closest
        end_y = ys[:, None] + rdy * closest
        return closest, hit_type, end_x, end_y

    def get_start_pose(self) -> Tuple[float, float, float]:
        p0 = self.centerline[0]
        p1 = self.centerline[1]
        angle = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        return float(p0[0]), float(p0[1]), float(angle)

    def to_dict(self) -> Dict:
        return {
            "preset": self.preset,
            "name": self.name,
            "half_width": self.half_width,
            "outer": [[round(p[0], 1), round(p[1], 1)] for p in self.outer_points],
            "inner": [[round(p[0], 1), round(p[1], 1)] for p in self.inner_points],
            "center": [[round(p[0], 1), round(p[1], 1)] for p in self.centerline],
            "curbs": self.curb_segments,
            "obstacles": self.obstacles,
            "ice_zones": self.ice_zones,
            "traffic_enabled": self.traffic_enabled,
        }
