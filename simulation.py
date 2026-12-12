import math
import random
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import numpy as np

from brains import (
    MLPBrain,
    NEATEvolver,
    NEATGenome,
    brain_from_dict,
    parse_architecture_preset,
)
from tracks import Track


def get_ray_angles(ray_count: int) -> np.ndarray:
    if ray_count == 5:
        degs = [-65, -32, 0, 32, 65]
    elif ray_count == 9:
        degs = [-90, -60, -35, -15, 0, 15, 35, 60, 90]
    else:  # default 7
        degs = [-75, -45, -20, 0, 20, 45, 75]
    return np.radians(np.array(degs, dtype=np.float64))


def get_ray_labels(ray_count: int) -> List[str]:
    if ray_count == 5:
        base = ["L65°", "L32°", "0°", "R32°", "R65°"]
    elif ray_count == 9:
        base = ["L90°", "L60°", "L35°", "L15°", "0°", "R15°", "R35°", "R60°", "R90°"]
    else:
        base = ["L75°", "L45°", "L20°", "0°", "R20°", "R45°", "R75°"]
    return base + ["Скорост", "Дрифт"]


class Car:
    MAX_RAY_LENGTH = 175.0
    MAX_SPEED = 6.4

    def __init__(
        self,
        car_id: str,
        pop_tag: str,
        start_x: float,
        start_y: float,
        start_angle: float,
        brain=None,
        is_human: bool = False,
    ):
        self.id = car_id
        self.pop_tag = pop_tag  # "A", "B", or "H" (human)
        self.is_human = is_human
        self.brain = brain
        if self.brain is not None:
            self.brain.reset_state()

        self.x = float(start_x)
        self.y = float(start_y)
        self.angle = float(start_angle)
        self.vx = math.cos(start_angle) * 1.4
        self.vy = math.sin(start_angle) * 1.4
        self.speed = 1.4
        self.angular_vel = 0.0
        self.slip = 0.0
        self.drift_intensity = 0.0
        self.on_ice = False

        self.steering = 0.0
        self.prev_steering = 0.0
        self.throttle = 0.0
        self.brake = 0.0
        self.steer_jitter_acc = 0.0

        self.alive = True
        self.completed_lap = False
        self.lap_ticks: Optional[int] = None
        self.ticks_alive = 0
        self.speed_sum = 0.0
        self.checkpoint_idx = 0
        self.checkpoints_passed = 0
        self.frames_since_checkpoint = 0
        self.fitness = 0.0

        self.rays: List[Tuple[float, float, int]] = []
        self.trail: List[Tuple[float, float, float, float, float]] = []  # (x, y, angle, speed, brake)
        self.skids: List[Tuple[float, float, float, float]] = []  # recent skid segments

    def apply_physics(
        self,
        steering: float,
        throttle: float,
        brake: float,
        track: Track,
        physics_mode: str = "drift",
        handbrake: bool = False,
    ):
        self.prev_steering = self.steering
        self.steering = max(-1.0, min(1.0, float(steering)))
        self.throttle = max(0.0, min(1.0, float(throttle)))
        self.brake = max(0.0, min(1.0, float(brake)))
        self.steer_jitter_acc += abs(self.steering - self.prev_steering)

        # Check if inside any slippery ice zone
        grip = 0.86
        self.on_ice = False
        for iz in track.ice_zones:
            if math.hypot(self.x - iz["x"], self.y - iz["y"]) <= iz["radius"]:
                grip = min(grip, iz.get("grip", 0.22))
                self.on_ice = True

        if handbrake:
            grip *= 0.35

        prev_x, prev_y = self.x, self.y

        if physics_mode == "arcade":
            target_speed = 2.0 + self.throttle * 4.2 - self.brake * 1.8
            target_speed = max(1.0, min(self.MAX_SPEED, target_speed))
            self.speed = self.speed * 0.86 + target_speed * 0.14
            self.angle += self.steering * 0.082 * (0.6 + 0.4 * grip)
            self.vx = math.cos(self.angle) * self.speed
            self.vy = math.sin(self.angle) * self.speed
            self.slip = 0.0
            self.drift_intensity = 0.0
        else:
            # 2D Drift / Bicycle-inspired physics
            fwd_x = math.cos(self.angle)
            fwd_y = math.sin(self.angle)
            right_x = -fwd_y
            right_y = fwd_x

            fwd_vel = self.vx * fwd_x + self.vy * fwd_y
            lat_vel = self.vx * right_x + self.vy * right_y

            # Engine thrust, braking & rolling/aero drag
            accel = 0.24 * self.throttle
            decel = 0.30 * self.brake
            if not self.is_human:
                # Slight minimum creep for AI so initial generations actually move
                accel = max(accel, 0.06)

            fwd_vel += accel
            if fwd_vel > 0:
                fwd_vel = max(0.0 if self.is_human else 0.7, fwd_vel - decel)
            else:
                fwd_vel = min(0.0, fwd_vel + decel)

            # Quadratic + linear drag
            fwd_vel *= 0.985 - 0.004 * abs(fwd_vel)
            fwd_vel = max(-1.5 if self.is_human else 0.6, min(self.MAX_SPEED, fwd_vel))

            # Speed-dependent steering authority
            speed_factor = min(1.0, abs(fwd_vel) / 2.2)
            turn_rate = self.steering * 0.088 * speed_factor * (0.55 + 0.45 * grip)
            self.angular_vel = self.angular_vel * 0.45 + turn_rate * 0.55
            self.angle += self.angular_vel

            # Re-project velocity onto new heading and apply lateral tire friction (grip)
            new_fwd_x = math.cos(self.angle)
            new_fwd_y = math.sin(self.angle)
            new_right_x = -new_fwd_y
            new_right_y = new_fwd_x

            # Recompute world vel before lateral damping
            wx = fwd_x * fwd_vel + right_x * lat_vel
            wy = fwd_y * fwd_vel + right_y * lat_vel

            # Project onto updated basis
            nfwd = wx * new_fwd_x + wy * new_fwd_y
            nlat = wx * new_right_x + wy * new_right_y

            # Lateral damping: high grip kills lateral slide quickly; low grip (ice/fast corner) lets car drift!
            lateral_retain = max(0.18, 1.0 - grip * 0.55)
            nlat *= lateral_retain

            self.vx = new_fwd_x * nfwd + new_right_x * nlat
            self.vy = new_fwd_y * nfwd + new_right_y * nlat
            self.speed = math.hypot(self.vx, self.vy)
            self.slip = max(-1.0, min(1.0, nlat / 2.6))
            self.drift_intensity = min(1.0, abs(nlat) / 1.4)

        self.x += self.vx
        self.y += self.vy
        self.ticks_alive += 1
        self.speed_sum += self.speed

        if self.drift_intensity > 0.32 or (self.brake > 0.65 and self.speed > 3.2):
            self.skids.append((round(prev_x, 1), round(prev_y, 1), round(self.x, 1), round(self.y, 1)))
            if len(self.skids) > 22:
                self.skids.pop(0)

        # Record trail every 2 ticks for Racing Line / Ghost Replay
        if self.ticks_alive % 2 == 0 and len(self.trail) < 900:
            self.trail.append((
                round(self.x, 1),
                round(self.y, 1),
                round(self.angle, 3),
                round(self.speed, 2),
                round(self.brake, 2),
            ))


class Population:
    """Manages one independent evolving population (MLP, Deep MLP, RNN, or NEAT)."""

    def __init__(
        self,
        tag: str,
        arch_preset: str = "mlp_4",
        population_size: int = 50,
        ray_count: int = 7,
        activation: str = "tanh",
        selection_method: str = "tournament",
        adaptive_mutation: bool = True,
        base_mutation_rate: float = 0.16,
        base_mutation_strength: float = 0.35,
        seed: Optional[int] = None,
    ):
        self.tag = tag
        self.arch_preset = arch_preset
        self.population_size = max(10, min(200, int(population_size)))
        self.ray_count = ray_count
        self.input_size = ray_count + 2  # rays + speed + slip/drift
        self.output_size = 3  # steering, throttle, brake
        self.activation = activation
        self.selection_method = selection_method
        self.adaptive_mutation = bool(adaptive_mutation)
        self.base_mutation_rate = float(base_mutation_rate)
        self.base_mutation_strength = float(base_mutation_strength)
        self.seed = seed

        self.py_rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.generation = 1
        self.stagnation_gens = 0
        self.best_ever_fitness = -1e9
        self.best_lap_ticks: Optional[int] = None
        self.convergence_gen: Optional[int] = None
        self.species_count = 1
        self.current_mut_scale = 1.0

        self.neat_evolver: Optional[NEATEvolver] = None
        self.hall_of_fame_brain = None
        self.ghost_trail: List[Tuple[float, float, float, float, float]] = []
        self.best_racing_line: List[Tuple[float, float, float, float, float]] = []
        self.history: List[Dict] = []
        self.cars: List[Car] = []

    def spawn_initial(self, track: Track):
        self.generation = 1
        self.stagnation_gens = 0
        self.best_ever_fitness = -1e9
        self.best_lap_ticks = None
        self.convergence_gen = None
        self.species_count = 1
        self.current_mut_scale = 1.0
        self.history = []
        self.ghost_trail = []
        self.best_racing_line = []
        self.hall_of_fame_brain = None

        sx, sy, sa = track.get_start_pose()
        if self.arch_preset == "neat":
            self.neat_evolver = NEATEvolver(self.input_size, self.output_size, self.activation, seed=self.seed)
            brains = self.neat_evolver.create_initial_population(self.population_size)
        else:
            self.neat_evolver = None
            brains = [
                parse_architecture_preset(
                    self.arch_preset,
                    self.input_size,
                    self.output_size,
                    self.activation,
                    seed=self.py_rng.randrange(1, 10_000_000),
                )
                for _ in range(self.population_size)
            ]

        self.cars = [
            Car(f"{self.tag}-{i}", self.tag, sx, sy, sa, brain=b)
            for i, b in enumerate(brains)
        ]

    def inject_champion_brain(self, brain, track: Track):
        """Replaces the population with clones/mutations of an imported or saved brain."""
        self.hall_of_fame_brain = brain.clone()
        sx, sy, sa = track.get_start_pose()
        new_cars = []
        for i in range(self.population_size):
            b = brain.clone()
            if i >= 3:
                if isinstance(b, NEATGenome):
                    if self.neat_evolver is None:
                        self.neat_evolver = NEATEvolver(b.input_size, b.output_size, b.activation)
                    b.mutate(self.neat_evolver.tracker, weight_rate=0.5, weight_strength=0.25, rng=self.py_rng)
                else:
                    b.mutate(rate=0.12, strength=0.22, rng=self.np_rng)
            new_cars.append(Car(f"{self.tag}-{i}", self.tag, sx, sy, sa, brain=b))
        self.cars = new_cars
        self.arch_preset = "neat" if isinstance(brain, NEATGenome) else ("rnn_8" if getattr(brain, "recurrent", False) else "custom")

    def compute_diversity(self) -> float:
        if not self.cars:
            return 0.0
        sample = self.cars[: min(16, len(self.cars))]
        if isinstance(sample[0].brain, NEATGenome):
            dists = []
            for i in range(len(sample)):
                for j in range(i + 1, len(sample)):
                    dists.append(NEATGenome.compatibility_distance(sample[i].brain, sample[j].brain))
            return round(float(np.mean(dists)) if dists else 0.0, 3)
        else:
            vecs = np.array([c.brain.flat_params() for c in sample], dtype=np.float64)
            mean_v = np.mean(vecs, axis=0)
            dists = np.linalg.norm(vecs - mean_v, axis=1) / math.sqrt(max(1, vecs.shape[1]))
            return round(float(np.mean(dists)), 3)

    def _select_parent(self, sorted_cars: List[Car]):
        n = len(sorted_cars)
        if self.selection_method == "rank":
            # Linear rank probabilities
            weights = [n - i for i in range(n)]
            return self.py_rng.choices(sorted_cars, weights=weights, k=1)[0].brain
        elif self.selection_method == "top_pool":
            pool_size = max(4, n // 5)
            return self.py_rng.choice(sorted_cars[:pool_size]).brain
        else:
            # Tournament selection (k=4)
            k = min(4, n)
            contestants = self.py_rng.sample(sorted_cars, k)
            return max(contestants, key=lambda c: c.fitness).brain

    def evolve(self, track: Track) -> Dict:
        sorted_cars = sorted(self.cars, key=lambda c: c.fitness, reverse=True)
        best_car = sorted_cars[0]
        fitnesses = np.array([c.fitness for c in sorted_cars], dtype=np.float64)

        best_fit = float(np.max(fitnesses))
        mean_fit = float(np.mean(fitnesses))
        std_fit = float(np.std(fitnesses))
        survivors = sum(1 for c in sorted_cars if c.completed_lap)
        survival_rate = round((survivors / self.population_size) * 100.0, 1)

        total_cps = len(track.centerline)
        max_lap_pct = min(100.0, round((best_car.checkpoints_passed / total_cps) * 100.0, 1))

        if max_lap_pct >= 100.0 and self.convergence_gen is None:
            self.convergence_gen = self.generation

        # Track Hall of Fame, Ghost Replay, Best Lap Time
        if best_fit > self.best_ever_fitness + 2.0:
            self.best_ever_fitness = best_fit
            self.hall_of_fame_brain = best_car.brain.clone()
            self.best_racing_line = list(best_car.trail)
            self.stagnation_gens = 0
        else:
            self.stagnation_gens += 1
            if self.hall_of_fame_brain is None:
                self.hall_of_fame_brain = best_car.brain.clone()

        lap_finishers = [c for c in sorted_cars if c.lap_ticks is not None]
        gen_best_lap_sec = None
        if lap_finishers:
            fastest = min(lap_finishers, key=lambda c: c.lap_ticks)
            gen_best_lap_sec = round(fastest.lap_ticks / 60.0, 2)
            if self.best_lap_ticks is None or fastest.lap_ticks < self.best_lap_ticks:
                self.best_lap_ticks = fastest.lap_ticks
                self.ghost_trail = list(fastest.trail)
                self.best_racing_line = list(fastest.trail)

        diversity = self.compute_diversity()

        # Adaptive mutation scale
        if self.adaptive_mutation:
            if self.stagnation_gens >= 5:
                # Evolutionary shock to break out of local minima
                self.current_mut_scale = min(2.4, 1.0 + (self.stagnation_gens - 3) * 0.25)
            elif max_lap_pct >= 100.0:
                # Fine-tune racing line once lapping
                self.current_mut_scale = 0.65
            else:
                self.current_mut_scale = 1.0
        else:
            self.current_mut_scale = 1.0

        avg_params = round(float(np.mean([c.brain.get_param_count() for c in sorted_cars])), 1)
        avg_speed = round(float(np.mean([c.speed_sum / max(1, c.ticks_alive) for c in sorted_cars[:10]])), 2)

        record = {
            "generation": self.generation,
            "pop": self.tag,
            "arch": self.arch_preset,
            "param_count": best_car.brain.get_param_count(),
            "avg_params": avg_params,
            "best_fitness": round(best_fit, 2),
            "mean_fitness": round(mean_fit, 2),
            "std_fitness": round(std_fit, 2),
            "survival_rate": survival_rate,
            "max_lap_pct": max_lap_pct,
            "diversity": diversity,
            "species_count": self.species_count,
            "best_lap_sec": gen_best_lap_sec,
            "avg_top_speed": avg_speed,
            "mut_scale": round(self.current_mut_scale, 2),
        }
        self.history.append(record)

        # Build next generation
        sx, sy, sa = track.get_start_pose()
        if isinstance(best_car.brain, NEATGenome) and self.neat_evolver is not None:
            pairs = [(c.brain, c.fitness) for c in sorted_cars]
            next_brains, sp_count = self.neat_evolver.evolve(
                pairs, self.population_size, mutation_scale=self.current_mut_scale
            )
            self.species_count = sp_count
        else:
            next_brains = []
            # Elitism: preserve top 3 + Hall of Fame champion
            elites = min(3, self.population_size)
            for i in range(elites):
                next_brains.append(sorted_cars[i].brain.clone())
            if self.hall_of_fame_brain is not None and len(next_brains) < self.population_size:
                next_brains.append(self.hall_of_fame_brain.clone())

            # On strong stagnation, inject 15% fresh random explorers (extinction event)
            fresh_count = int(self.population_size * 0.15) if (self.adaptive_mutation and self.stagnation_gens >= 7) else 0
            for _ in range(fresh_count):
                if len(next_brains) >= self.population_size:
                    break
                next_brains.append(
                    parse_architecture_preset(
                        self.arch_preset,
                        self.input_size,
                        self.output_size,
                        self.activation,
                        seed=self.py_rng.randrange(1, 10_000_000),
                    )
                )

            mut_rate = min(0.55, self.base_mutation_rate * self.current_mut_scale)
            mut_str = min(0.95, self.base_mutation_strength * self.current_mut_scale)

            while len(next_brains) < self.population_size:
                p1 = self._select_parent(sorted_cars)
                p2 = self._select_parent(sorted_cars)
                child = MLPBrain.crossover(p1, p2, rng=self.np_rng)
                child.mutate(rate=mut_rate, strength=mut_str, rng=self.np_rng)
                next_brains.append(child)

        self.cars = [
            Car(f"{self.tag}-{i}", self.tag, sx, sy, sa, brain=b)
            for i, b in enumerate(next_brains)
        ]
        self.generation += 1
        return record


class Simulation:
    """
    NeuroEvolution Pro Lab engine:
    - Modes: 'single', 'dual' (A vs B live arena), 'human' (Player vs AI Champion)
    - Vectorized NumPy raycasting & collision detection
    - Drift/Arcade physics, LiDAR sensor noise, crash heatmap, ghost replay, generalization testing
    """

    def __init__(self):
        self.mode = "single"  # "single" | "dual" | "human"
        self.physics_mode = "drift"  # "drift" | "arcade"
        self.ray_count = 7
        self.ray_angles = get_ray_angles(self.ray_count)
        self.sensor_noise = 0.0  # Gaussian sigma (0.0 .. 0.30)

        self.track = Track(preset="classic")
        self.pop_a = Population("A", arch_preset="mlp_4", population_size=50, ray_count=self.ray_count)
        self.pop_b = Population("B", arch_preset="mlp_24", population_size=50, ray_count=self.ray_count)

        self.human_car: Optional[Car] = None
        self.human_controls = {"up": False, "down": False, "left": False, "right": False, "brake": False}
        self.human_best_lap_sec: Optional[float] = None
        self.human_ai_rivals: List[Car] = []

        self.crash_points: List[Tuple[float, float]] = []
        self.global_skids: List[Tuple[float, float, float, float]] = []
        self.event_log: List[Dict] = []
        self.tick_in_gen = 0
        self.selected_car_id: Optional[str] = None
        self.last_generalization_result: Optional[Dict] = None
        self.rng = np.random.default_rng()

        self.reset_populations()
        self.log_event("SYSTEM", f"Стартирана сесия: {self.track.name} | A={self.pop_a.arch_preset}")

    def log_event(self, category: str, message: str, meta: Optional[Dict] = None):
        entry = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "iso": datetime.now().isoformat(timespec="seconds"),
            "category": category,
            "message": message,
        }
        if meta:
            entry["meta"] = meta
        self.event_log.append(entry)
        if len(self.event_log) > 1000:
            self.event_log.pop(0)

    def reset_populations(self, clear_heatmap: bool = True):
        self.tick_in_gen = 0
        self.global_skids.clear()
        self.selected_car_id = None
        if clear_heatmap:
            self.crash_points.clear()
        self.pop_a.ray_count = self.ray_count
        self.pop_a.input_size = self.ray_count + 2
        self.pop_b.ray_count = self.ray_count
        self.pop_b.input_size = self.ray_count + 2

        self.pop_a.spawn_initial(self.track)
        if self.mode == "dual":
            self.pop_b.spawn_initial(self.track)
        elif self.mode == "human":
            self._setup_human_race()

    def _setup_human_race(self):
        sx, sy, sa = self.track.get_start_pose()
        self.tick_in_gen = 0
        self.global_skids.clear()
        self.human_car = Car("HUMAN", "H", sx, sy, sa, brain=None, is_human=True)
        self.human_ai_rivals = []
        if self.pop_a.hall_of_fame_brain is not None:
            self.human_ai_rivals.append(Car("AI-A", "A", sx, sy, sa, brain=self.pop_a.hall_of_fame_brain.clone()))
        elif self.pop_a.cars:
            self.human_ai_rivals.append(Car("AI-A", "A", sx, sy, sa, brain=self.pop_a.cars[0].brain.clone()))

        if self.pop_b.hall_of_fame_brain is not None:
            self.human_ai_rivals.append(Car("AI-B", "B", sx, sy, sa, brain=self.pop_b.hall_of_fame_brain.clone()))

    def set_mode(self, mode: str):
        if mode not in ("single", "dual", "human"):
            return
        prev = self.mode
        self.mode = mode
        self.log_event("MODE", f"Смяна на режим: {prev} → {mode} (A={self.pop_a.arch_preset}, B={self.pop_b.arch_preset})")
        if mode == "human":
            self._setup_human_race()
        elif prev == "human":
            # Resume evolution smoothly without losing history if possible
            self.tick_in_gen = 0
            if not self.pop_a.cars:
                self.pop_a.spawn_initial(self.track)
            if mode == "dual" and (not self.pop_b.cars or len(self.pop_b.history) == 0):
                self.pop_b.spawn_initial(self.track)
        elif mode == "dual":
            self.reset_populations()
        else:
            self.reset_populations()

    def set_track(self, preset: str, custom_points=None, seed: Optional[int] = None, keep_brains: bool = False):
        if preset == "random" and seed is None:
            seed = random.randint(100, 9999)
        self.track = Track(preset=preset, custom_points=custom_points, seed=seed)
        self.log_event("TRACK", f"Нова писта: {self.track.name} (keep_brains={keep_brains})")
        self.crash_points.clear()
        self.global_skids.clear()
        self.tick_in_gen = 0
        if keep_brains:
            sx, sy, sa = self.track.get_start_pose()
            for pop in (self.pop_a, self.pop_b):
                if pop.hall_of_fame_brain is not None:
                    pop.inject_champion_brain(pop.hall_of_fame_brain, self.track)
                elif pop.cars:
                    for c in pop.cars:
                        c.x, c.y, c.angle = sx, sy, sa
                        c.alive = True
                        c.checkpoints_passed = 0
                        c.checkpoint_idx = 0
                        c.fitness = 0.0
                        c.trail.clear()
            if self.mode == "human":
                self._setup_human_race()
        else:
            self.reset_populations(clear_heatmap=True)

    def configure(self, cfg: Dict):
        needs_reset = False
        if "physics_mode" in cfg and cfg["physics_mode"] in ("drift", "arcade"):
            self.physics_mode = cfg["physics_mode"]
        if "sensor_noise" in cfg:
            self.sensor_noise = max(0.0, min(0.35, float(cfg["sensor_noise"])))
        if "ray_count" in cfg:
            rc = int(cfg["ray_count"])
            if rc in (5, 7, 9) and rc != self.ray_count:
                self.ray_count = rc
                self.ray_angles = get_ray_angles(rc)
                needs_reset = True

        for pop_key, pop in (("pop_a", self.pop_a), ("pop_b", self.pop_b)):
            if pop_key in cfg and isinstance(cfg[pop_key], dict):
                pc = cfg[pop_key]
                if "arch" in pc and pc["arch"] != pop.arch_preset:
                    pop.arch_preset = pc["arch"]
                    needs_reset = True
                if "activation" in pc and pc["activation"] != pop.activation:
                    pop.activation = pc["activation"]
                    needs_reset = True
                if "population_size" in pc:
                    ps = max(12, min(160, int(pc["population_size"])))
                    if ps != pop.population_size:
                        pop.population_size = ps
                        needs_reset = True
                if "selection" in pc:
                    pop.selection_method = pc["selection"]
                if "adaptive_mutation" in pc:
                    pop.adaptive_mutation = bool(pc["adaptive_mutation"])
                if "mutation_rate" in pc:
                    pop.base_mutation_rate = max(0.01, min(0.6, float(pc["mutation_rate"])))
                if "mutation_strength" in pc:
                    pop.base_mutation_strength = max(0.05, min(1.2, float(pc["mutation_strength"])))

        if needs_reset:
            self.reset_populations()
        self.log_event(
            "CONFIG",
            f"Конфигурация: A={self.pop_a.arch_preset} ({self.pop_a.population_size}), "
            f"B={self.pop_b.arch_preset} ({self.pop_b.population_size}), "
            f"физика={self.physics_mode}, лъчи={self.ray_count}, шум={round(self.sensor_noise * 100)}%",
        )

    def _active_cars(self) -> List[Car]:
        if self.mode == "human":
            res = []
            if self.human_car is not None:
                res.append(self.human_car)
            res.extend(self.human_ai_rivals)
            return res
        if self.mode == "dual":
            return self.pop_a.cars + self.pop_b.cars
        return self.pop_a.cars

    def step(self):
        self.track.step_traffic()
        all_cars = self._active_cars()
        alive_cars = [c for c in all_cars if c.alive]

        if not alive_cars:
            if self.mode == "human":
                self._setup_human_race()
                return
            self._evolve_all()
            return

        # 1. Vectorized LiDAR raycast for all alive cars simultaneously
        xs = np.array([c.x for c in alive_cars], dtype=np.float64)
        ys = np.array([c.y for c in alive_cars], dtype=np.float64)
        angles = np.array([c.angle for c in alive_cars], dtype=np.float64)

        closest, hit_type, end_x, end_y = self.track.raycast_batch(
            xs, ys, angles, self.ray_angles, Car.MAX_RAY_LENGTH
        )
        norm_rays = 1.0 - (closest / Car.MAX_RAY_LENGTH)
        if self.sensor_noise > 0.0:
            noise = self.rng.normal(0.0, self.sensor_noise, size=norm_rays.shape)
            norm_rays = np.clip(norm_rays + noise, 0.0, 1.0)

        # 2. Brain decision + physics update per alive car
        for idx, car in enumerate(alive_cars):
            car.rays = [
                (round(float(end_x[idx, r]), 1), round(float(end_y[idx, r]), 1), int(hit_type[idx, r]))
                for r in range(self.ray_count)
            ]

            if car.is_human:
                steer = (1.0 if self.human_controls["right"] else 0.0) - (1.0 if self.human_controls["left"] else 0.0)
                throt = 1.0 if self.human_controls["up"] else 0.0
                brk = 1.0 if self.human_controls["down"] else 0.0
                hb = bool(self.human_controls["brake"])
                car.apply_physics(steer, throt, brk, self.track, self.physics_mode, handbrake=hb)
            else:
                inputs = np.empty(self.ray_count + 2, dtype=np.float64)
                inputs[: self.ray_count] = norm_rays[idx]
                inputs[self.ray_count] = car.speed / Car.MAX_SPEED
                inputs[self.ray_count + 1] = car.slip
                steer, throt, brk = car.brain.forward(inputs)
                car.apply_physics(steer, throt, brk, self.track, self.physics_mode)

            if car.skids:
                self.global_skids.append(car.skids[-1])
                if len(self.global_skids) > 260:
                    self.global_skids.pop(0)

        # 3. Vectorized wall & hazard collision check
        new_xs = np.array([c.x for c in alive_cars], dtype=np.float64)
        new_ys = np.array([c.y for c in alive_cars], dtype=np.float64)
        center_dists = self.track.distance_to_centerline_batch(new_xs, new_ys)
        wall_limit = self.track.half_width - 7.5
        circles = self.track.get_dynamic_circles()

        total_cps = len(self.track.centerline)
        max_cps = int(total_cps * 1.25)

        any_alive_after = False
        for idx, car in enumerate(alive_cars):
            crashed = center_dists[idx] > wall_limit
            if not crashed and circles.shape[0] > 0:
                cd = np.hypot(car.x - circles[:, 0], car.y - circles[:, 1])
                if np.any(cd < (circles[:, 2] + 7.5)):
                    crashed = True

            if crashed:
                car.alive = False
                if not car.is_human:
                    self.crash_points.append((round(car.x, 1), round(car.y, 1)))
                    if len(self.crash_points) > 450:
                        self.crash_points.pop(0)
                else:
                    # Auto-respawn human car after crash in human mode
                    sx, sy, sa = self.track.get_start_pose()
                    car.x, car.y, car.angle = sx, sy, sa
                    car.vx, car.vy, car.speed = 0.0, 0.0, 0.0
                    car.checkpoint_idx = 0
                    car.checkpoints_passed = 0
                    car.ticks_alive = 0
                    car.alive = True
                    any_alive_after = True
                continue

            # 4. Checkpoint progression & Racing-Line Fitness
            next_cp = self.track.centerline[(car.checkpoint_idx + 1) % total_cps]
            dist_to_next = math.hypot(car.x - next_cp[0], car.y - next_cp[1])

            if dist_to_next < self.track.half_width + 12.0:
                car.checkpoint_idx = (car.checkpoint_idx + 1) % total_cps
                car.checkpoints_passed += 1
                car.frames_since_checkpoint = 0

                if car.checkpoints_passed == total_cps:
                    car.completed_lap = True
                    car.lap_ticks = car.ticks_alive
                    if car.is_human:
                        lap_s = round(car.ticks_alive / 60.0, 2)
                        if self.human_best_lap_sec is None or lap_s < self.human_best_lap_sec:
                            self.human_best_lap_sec = lap_s
                        car.checkpoints_passed = 0
                        car.ticks_alive = 0

                if not car.is_human and car.checkpoints_passed >= max_cps:
                    car.alive = False
                    continue
            else:
                car.frames_since_checkpoint += 1
                if not car.is_human and car.frames_since_checkpoint > 145:
                    car.alive = False
                    continue

            # Fitness: progress + average speed bonus + lap speed bonus - steering jitter penalty
            progress_bonus = max(0.0, 1.0 - (dist_to_next / 110.0))
            avg_spd = car.speed_sum / max(1, car.ticks_alive)
            speed_bonus = avg_spd * (car.checkpoints_passed * 4.5)
            lap_time_bonus = (2400.0 / max(120, car.lap_ticks)) * 45.0 if car.lap_ticks else 0.0
            jitter_pen = (car.steer_jitter_acc / max(1, car.ticks_alive)) * 18.0
            car.fitness = max(
                0.0,
                car.checkpoints_passed * 100.0 + progress_bonus * 55.0 + speed_bonus + lap_time_bonus - jitter_pen,
            )
            any_alive_after = True

        self.tick_in_gen += 1

        if self.mode != "human" and (not any_alive_after or self.tick_in_gen > 2200):
            self._evolve_all()

    def _evolve_all(self):
        pops = [self.pop_a] + ([self.pop_b] if self.mode == "dual" else [])
        for pop in pops:
            prev_conv = pop.convergence_gen
            prev_lap = pop.best_lap_ticks
            rec = pop.evolve(self.track)
            if prev_conv is None and pop.convergence_gen is not None:
                self.log_event(
                    "CONVERGENCE",
                    f"Популация {pop.tag} ({pop.arch_preset}) завърши 100% обиколка в поколение #{pop.convergence_gen}!",
                    {"pop": pop.tag, "arch": pop.arch_preset, "gen": pop.convergence_gen, "params": rec["param_count"]},
                )
            if pop.best_lap_ticks is not None and (prev_lap is None or pop.best_lap_ticks < prev_lap):
                lap_s = round(pop.best_lap_ticks / 60.0, 2)
                self.log_event(
                    "RECORD",
                    f"Нов рекорд обиколка {pop.tag} ({pop.arch_preset}): {lap_s}s (Пок. #{rec['generation']})",
                    {"pop": pop.tag, "lap_sec": lap_s, "gen": rec["generation"]},
                )
            if pop.adaptive_mutation and pop.stagnation_gens in (5, 7):
                self.log_event(
                    "MUTATION",
                    f"Адаптивен шок в {pop.tag}: стагнация {pop.stagnation_gens} пок. → мутация {pop.current_mut_scale:.2f}x",
                )
        self.tick_in_gen = 0
        self.global_skids.clear()

    def evaluate_brain_on_track(self, brain, track: Track, sensor_noise: float = 0.0) -> Dict:
        """Headless deterministic generalization test of a single brain on any track."""
        test_brain = brain.clone()
        test_brain.reset_state()
        sx, sy, sa = track.get_start_pose()
        car = Car("EVAL", "A", sx, sy, sa, brain=test_brain)
        total_cps = len(track.centerline)
        rng = np.random.default_rng(42)

        for _ in range(1800):
            if not car.alive:
                break
            closest, _, _, _ = track.raycast_batch(
                np.array([car.x]), np.array([car.y]), np.array([car.angle]),
                self.ray_angles, Car.MAX_RAY_LENGTH,
            )
            norm_rays = 1.0 - (closest[0] / Car.MAX_RAY_LENGTH)
            if sensor_noise > 0.0:
                norm_rays = np.clip(norm_rays + rng.normal(0.0, sensor_noise, size=norm_rays.shape), 0.0, 1.0)
            inputs = np.empty(self.ray_count + 2, dtype=np.float64)
            inputs[: self.ray_count] = norm_rays
            inputs[self.ray_count] = car.speed / Car.MAX_SPEED
            inputs[self.ray_count + 1] = car.slip
            steer, throt, brk = car.brain.forward(inputs)
            car.apply_physics(steer, throt, brk, track, self.physics_mode)

            dist_c = track.distance_to_centerline_batch(np.array([car.x]), np.array([car.y]))[0]
            if dist_c > (track.half_width - 7.5):
                car.alive = False
                break

            next_cp = track.centerline[(car.checkpoint_idx + 1) % total_cps]
            if math.hypot(car.x - next_cp[0], car.y - next_cp[1]) < track.half_width + 12.0:
                car.checkpoint_idx = (car.checkpoint_idx + 1) % total_cps
                car.checkpoints_passed += 1
                car.frames_since_checkpoint = 0
                if car.checkpoints_passed >= total_cps:
                    car.completed_lap = True
                    car.lap_ticks = car.ticks_alive
                    break
            else:
                car.frames_since_checkpoint += 1
                if car.frames_since_checkpoint > 145:
                    car.alive = False
                    break

        lap_pct = min(100.0, round((car.checkpoints_passed / total_cps) * 100.0, 1))
        return {
            "lap_pct": lap_pct,
            "completed": car.completed_lap,
            "lap_sec": round(car.lap_ticks / 60.0, 2) if car.lap_ticks else None,
            "avg_speed": round(car.speed_sum / max(1, car.ticks_alive), 2),
        }

    def run_generalization_test(self, noise: float = 0.05) -> Dict:
        """Evaluates current champions across 3 unseen tracks (2 procedural + 1 alternate preset)."""
        alt_preset = "technical" if self.track.preset != "technical" else "serpent"
        test_tracks = [
            Track(preset=alt_preset),
            Track(preset="random", seed=771),
            Track(preset="random", seed=993),
        ]

        results = {"noise": noise, "tracks": [t.name for t in test_tracks], "pop_a": None, "pop_b": None}

        for key, pop in (("pop_a", self.pop_a), ("pop_b", self.pop_b)):
            if key == "pop_b" and self.mode != "dual":
                continue
            champ = pop.hall_of_fame_brain
            if champ is None and pop.cars:
                champ = max(pop.cars, key=lambda c: c.fitness).brain
            if champ is None:
                continue
            per_track = []
            for tt in test_tracks:
                r_clean = self.evaluate_brain_on_track(champ, tt, sensor_noise=0.0)
                r_noisy = self.evaluate_brain_on_track(champ, tt, sensor_noise=noise)
                per_track.append({
                    "track": tt.name,
                    "clean_pct": r_clean["lap_pct"],
                    "clean_sec": r_clean["lap_sec"],
                    "noisy_pct": r_noisy["lap_pct"],
                })
            avg_clean = round(float(np.mean([p["clean_pct"] for p in per_track])), 1)
            avg_noisy = round(float(np.mean([p["noisy_pct"] for p in per_track])), 1)
            results[key] = {
                "arch": pop.arch_preset,
                "params": champ.get_param_count(),
                "avg_clean_pct": avg_clean,
                "avg_noisy_pct": avg_noisy,
                "details": per_track,
            }

        self.last_generalization_result = results
        parts = []
        if results["pop_a"]:
            parts.append(f"A({results['pop_a']['arch']}): {results['pop_a']['avg_clean_pct']}%/{results['pop_a']['avg_noisy_pct']}%")
        if results["pop_b"]:
            parts.append(f"B({results['pop_b']['arch']}): {results['pop_b']['avg_clean_pct']}%/{results['pop_b']['avg_noisy_pct']}%")
        self.log_event("GENERALIZATION", f"Тест на 3 невиждани писти (чисто/шум): {' | '.join(parts)}", results)
        return results

    def _pick_leader(self, pop: Population) -> Optional[Car]:
        if not pop.cars:
            return None
        alive = [c for c in pop.cars if c.alive]
        return max(alive if alive else pop.cars, key=lambda c: c.fitness)

    def get_state_payload(self) -> Dict:
        leader_a = self._pick_leader(self.pop_a)
        leader_b = self._pick_leader(self.pop_b) if self.mode == "dual" else None

        all_cars = self._active_cars()
        inspected = None
        if self.selected_car_id:
            for c in all_cars:
                if c.id == self.selected_car_id:
                    inspected = c
                    break
        if inspected is None:
            if self.mode == "human" and self.human_ai_rivals:
                inspected = self.human_ai_rivals[0]
            else:
                inspected = leader_a

        total_cps = len(self.track.centerline)

        def _car_dict(c: Car, is_leader: bool, is_inspected: bool) -> Dict:
            return {
                "id": c.id,
                "pop": c.pop_tag,
                "x": round(c.x, 1),
                "y": round(c.y, 1),
                "angle": round(c.angle, 3),
                "speed": round(c.speed, 2),
                "drift": round(c.drift_intensity, 2),
                "brake": round(c.brake, 2),
                "throttle": round(c.throttle, 2),
                "steering": round(c.steering, 2),
                "on_ice": c.on_ice,
                "alive": c.alive,
                "is_leader": is_leader,
                "is_inspected": is_inspected,
                "is_human": c.is_human,
                "rays": c.rays if (is_leader or is_inspected or c.is_human) else [],
            }

        cars_payload = []
        for c in all_cars:
            is_l = (c is leader_a) or (c is leader_b)
            is_i = c is inspected
            cars_payload.append(_car_dict(c, is_l, is_i))

        # Ghost replay frame synced to tick_in_gen
        ghost_frame = None
        if self.pop_a.ghost_trail:
            g_idx = min(len(self.pop_a.ghost_trail) - 1, self.tick_in_gen // 2)
            gx, gy, ga, gspd, _ = self.pop_a.ghost_trail[g_idx]
            ghost_frame = {"x": gx, "y": gy, "angle": ga, "speed": gspd}

        def _pop_summary(pop: Population, leader: Optional[Car]) -> Dict:
            alive_n = sum(1 for c in pop.cars if c.alive)
            lap_pct = min(100.0, round((leader.checkpoints_passed / total_cps) * 100.0, 1)) if leader else 0.0
            return {
                "tag": pop.tag,
                "arch": pop.arch_preset,
                "activation": pop.activation,
                "generation": pop.generation,
                "population_size": pop.population_size,
                "alive_count": alive_n,
                "param_count": leader.brain.get_param_count() if (leader and leader.brain) else 0,
                "leader_lap_pct": lap_pct,
                "convergence_gen": pop.convergence_gen,
                "best_lap_sec": round(pop.best_lap_ticks / 60.0, 2) if pop.best_lap_ticks else None,
                "species_count": pop.species_count,
                "mut_scale": round(pop.current_mut_scale, 2),
                "stagnation": pop.stagnation_gens,
                "latest_stats": pop.history[-1] if pop.history else None,
                "history": pop.history[-80:],
                "racing_line": pop.best_racing_line[::2] if pop.best_racing_line else [],
            }

        inspected_brain = None
        inspected_meta = None
        if inspected is not None and inspected.brain is not None:
            inspected_brain = inspected.brain.to_visualization_dict()
            inspected_brain["input_labels"] = get_ray_labels(self.ray_count)
            inspected_brain["output_labels"] = ["Волан", "Газ", "Спирачка"]
            inspected_meta = {
                "id": inspected.id,
                "pop": inspected.pop_tag,
                "speed": round(inspected.speed, 2),
                "drift": round(inspected.drift_intensity, 2),
                "steering": round(inspected.steering, 2),
                "throttle": round(inspected.throttle, 2),
                "brake": round(inspected.brake, 2),
                "fitness": round(inspected.fitness, 1),
                "on_ice": inspected.on_ice,
                "species_id": getattr(inspected.brain, "species_id", 0),
            }

        human_hud = None
        if self.mode == "human" and self.human_car is not None:
            human_hud = {
                "speed": round(self.human_car.speed * 34.0, 0),  # simulated km/h
                "drift": round(self.human_car.drift_intensity * 100.0, 0),
                "lap_pct": min(100.0, round((self.human_car.checkpoints_passed / total_cps) * 100.0, 1)),
                "current_sec": round(self.human_car.ticks_alive / 60.0, 2),
                "best_lap_sec": self.human_best_lap_sec,
                "ai_best_sec": round(self.pop_a.best_lap_ticks / 60.0, 2) if self.pop_a.best_lap_ticks else None,
                "on_ice": self.human_car.on_ice,
            }

        return {
            "mode": self.mode,
            "physics_mode": self.physics_mode,
            "ray_count": self.ray_count,
            "sensor_noise": self.sensor_noise,
            "pop_a": _pop_summary(self.pop_a, leader_a),
            "pop_b": _pop_summary(self.pop_b, leader_b) if self.mode == "dual" else None,
            "cars": cars_payload,
            "traffic": [tc.to_dict() for tc in self.track.traffic] if self.track.traffic_enabled else [],
            "ghost": ghost_frame,
            "skids": self.global_skids[-180:],
            "crash_points": self.crash_points[-280:],
            "inspected_brain": inspected_brain,
            "inspected_meta": inspected_meta,
            "human_hud": human_hud,
            "generalization": self.last_generalization_result,
            "recent_logs": self.event_log[-25:],
        }
