import csv
import io
import math
import threading
import time
from typing import Dict, List, Optional
import numpy as np

from simulation import Car, Population, get_ray_angles
from tracks import Track


ARCH_LABELS = {
    "mlp_4": "MLP (4 неврона)",
    "mlp_12": "MLP (12 неврона)",
    "mlp_24": "MLP (24 неврона)",
    "deep_12_8": "Deep MLP (12-8)",
    "rnn_8": "RNN Elman (8 памет)",
    "neat": "NEAT (Еволюираща)",
}


def _run_single_headless_run(
    arch: str,
    seed: int,
    generations: int,
    population_size: int,
    train_track: Track,
    test_track: Track,
    ray_count: int = 7,
    sensor_noise: float = 0.0,
    physics_mode: str = "drift",
) -> Dict:
    ray_angles = get_ray_angles(ray_count)
    rng = np.random.default_rng(seed)
    pop = Population(
        tag="EXP",
        arch_preset=arch,
        population_size=population_size,
        ray_count=ray_count,
        activation="tanh",
        selection_method="tournament",
        adaptive_mutation=True,
        seed=seed,
    )
    pop.spawn_initial(train_track)

    total_cps = len(train_track.centerline)
    max_cps = int(total_cps * 1.2)
    wall_limit = train_track.half_width - 7.5

    for _gen in range(generations):
        for _tick in range(1500):
            alive = [c for c in pop.cars if c.alive]
            if not alive:
                break

            xs = np.array([c.x for c in alive], dtype=np.float64)
            ys = np.array([c.y for c in alive], dtype=np.float64)
            angles = np.array([c.angle for c in alive], dtype=np.float64)

            closest, _, _, _ = train_track.raycast_batch(xs, ys, angles, ray_angles, Car.MAX_RAY_LENGTH)
            norm_rays = 1.0 - (closest / Car.MAX_RAY_LENGTH)
            if sensor_noise > 0.0:
                norm_rays = np.clip(norm_rays + rng.normal(0.0, sensor_noise, size=norm_rays.shape), 0.0, 1.0)

            for idx, car in enumerate(alive):
                inputs = np.empty(ray_count + 2, dtype=np.float64)
                inputs[:ray_count] = norm_rays[idx]
                inputs[ray_count] = car.speed / Car.MAX_SPEED
                inputs[ray_count + 1] = car.slip
                steer, throt, brk = car.brain.forward(inputs)
                car.apply_physics(steer, throt, brk, train_track, physics_mode)

            nxs = np.array([c.x for c in alive], dtype=np.float64)
            nys = np.array([c.y for c in alive], dtype=np.float64)
            dists = train_track.distance_to_centerline_batch(nxs, nys)

            for idx, car in enumerate(alive):
                if dists[idx] > wall_limit:
                    car.alive = False
                    continue
                next_cp = train_track.centerline[(car.checkpoint_idx + 1) % total_cps]
                d_cp = math.hypot(car.x - next_cp[0], car.y - next_cp[1])
                if d_cp < train_track.half_width + 12.0:
                    car.checkpoint_idx = (car.checkpoint_idx + 1) % total_cps
                    car.checkpoints_passed += 1
                    car.frames_since_checkpoint = 0
                    if car.checkpoints_passed == total_cps:
                        car.completed_lap = True
                        car.lap_ticks = car.ticks_alive
                    if car.checkpoints_passed >= max_cps:
                        car.alive = False
                        continue
                else:
                    car.frames_since_checkpoint += 1
                    if car.frames_since_checkpoint > 140:
                        car.alive = False
                        continue

                prog = max(0.0, 1.0 - (d_cp / 110.0))
                avg_spd = car.speed_sum / max(1, car.ticks_alive)
                spd_bonus = avg_spd * (car.checkpoints_passed * 4.5)
                lap_bonus = (2400.0 / max(120, car.lap_ticks)) * 45.0 if car.lap_ticks else 0.0
                jitter = (car.steer_jitter_acc / max(1, car.ticks_alive)) * 18.0
                car.fitness = max(0.0, car.checkpoints_passed * 100.0 + prog * 55.0 + spd_bonus + lap_bonus - jitter)

        pop.evolve(train_track)

    # Evaluate final champion on unseen test track (clean & noisy)
    champ = pop.hall_of_fame_brain or pop.cars[0].brain
    gen_clean = _eval_single(champ, test_track, ray_count, ray_angles, 0.0, physics_mode)
    gen_noisy = _eval_single(champ, test_track, ray_count, ray_angles, max(0.06, sensor_noise), physics_mode)

    return {
        "arch": arch,
        "seed": seed,
        "history": pop.history,
        "convergence_gen": pop.convergence_gen,
        "best_fitness": round(pop.best_ever_fitness, 2),
        "best_lap_sec": round(pop.best_lap_ticks / 60.0, 2) if pop.best_lap_ticks else None,
        "final_params": champ.get_param_count(),
        "gen_clean_pct": gen_clean,
        "gen_noisy_pct": gen_noisy,
    }


def _eval_single(brain, track: Track, ray_count: int, ray_angles: np.ndarray, noise: float, physics_mode: str) -> float:
    b = brain.clone()
    b.reset_state()
    sx, sy, sa = track.get_start_pose()
    car = Car("T", "EXP", sx, sy, sa, brain=b)
    total_cps = len(track.centerline)
    wall_limit = track.half_width - 7.5
    rng = np.random.default_rng(123)

    for _ in range(1600):
        if not car.alive:
            break
        closest, _, _, _ = track.raycast_batch(
            np.array([car.x]), np.array([car.y]), np.array([car.angle]), ray_angles, Car.MAX_RAY_LENGTH
        )
        norm_rays = 1.0 - (closest[0] / Car.MAX_RAY_LENGTH)
        if noise > 0.0:
            norm_rays = np.clip(norm_rays + rng.normal(0.0, noise, size=norm_rays.shape), 0.0, 1.0)
        inputs = np.empty(ray_count + 2, dtype=np.float64)
        inputs[:ray_count] = norm_rays
        inputs[ray_count] = car.speed / Car.MAX_SPEED
        inputs[ray_count + 1] = car.slip
        steer, throt, brk = car.brain.forward(inputs)
        car.apply_physics(steer, throt, brk, track, physics_mode)

        d_wall = track.distance_to_centerline_batch(np.array([car.x]), np.array([car.y]))[0]
        if d_wall > wall_limit:
            break
        next_cp = track.centerline[(car.checkpoint_idx + 1) % total_cps]
        if math.hypot(car.x - next_cp[0], car.y - next_cp[1]) < track.half_width + 12.0:
            car.checkpoint_idx = (car.checkpoint_idx + 1) % total_cps
            car.checkpoints_passed += 1
            car.frames_since_checkpoint = 0
            if car.checkpoints_passed >= total_cps:
                break
        else:
            car.frames_since_checkpoint += 1
            if car.frames_since_checkpoint > 140:
                break

    return min(100.0, round((car.checkpoints_passed / total_cps) * 100.0, 1))


class BatchExperimentManager:
    """Runs asynchronous multi-seed scientific comparisons without blocking the live simulation."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.cancel_flag = False
        self.progress = 0.0
        self.status_text = "Готов за старт"
        self.completed_runs = 0
        self.total_runs = 0
        self.elapsed_sec = 0.0
        self.config: Optional[Dict] = None
        self.raw_runs: List[Dict] = []
        self.summary: List[Dict] = []
        self.curves: Dict[str, Dict] = {}

    def start(self, config: Dict) -> bool:
        with self.lock:
            if self.running:
                return False
            self.running = True
            self.cancel_flag = False
            self.progress = 0.0
            self.completed_runs = 0
            self.raw_runs = []
            self.summary = []
            self.curves = {}
            self.config = config
            archs = config.get("archs", ["mlp_4", "mlp_24", "neat"])
            seeds = max(1, min(10, int(config.get("seeds", 3))))
            self.total_runs = len(archs) * seeds
            self.status_text = "Инициализиране..."

        t = threading.Thread(target=self._worker, args=(config,), daemon=True)
        t.start()
        return True

    def cancel(self):
        with self.lock:
            self.cancel_flag = True

    def _worker(self, config: Dict):
        t0 = time.time()
        archs = config.get("archs", ["mlp_4", "mlp_24", "neat"])
        seeds = max(1, min(10, int(config.get("seeds", 3))))
        generations = max(5, min(60, int(config.get("generations", 18))))
        pop_size = max(16, min(80, int(config.get("population_size", 36))))
        train_preset = config.get("train_track", "classic")
        test_preset = config.get("test_track", "technical")
        noise = max(0.0, min(0.25, float(config.get("sensor_noise", 0.0))))
        physics_mode = config.get("physics_mode", "drift")

        train_track = Track(preset=train_preset, seed=101)
        test_track = Track(preset=test_preset, seed=808)

        runs_by_arch: Dict[str, List[Dict]] = {a: [] for a in archs}
        done = 0

        for arch in archs:
            for s_idx in range(seeds):
                if self.cancel_flag:
                    with self.lock:
                        self.running = False
                        self.status_text = "Прекъснат"
                    return
                seed_val = 1000 + s_idx * 137
                with self.lock:
                    self.status_text = f"{ARCH_LABELS.get(arch, arch)} — Seed {s_idx + 1}/{seeds}"
                res = _run_single_headless_run(
                    arch=arch,
                    seed=seed_val,
                    generations=generations,
                    population_size=pop_size,
                    train_track=train_track,
                    test_track=test_track,
                    sensor_noise=noise,
                    physics_mode=physics_mode,
                )
                runs_by_arch[arch].append(res)
                done += 1
                with self.lock:
                    self.raw_runs.append(res)
                    self.completed_runs = done
                    self.progress = round((done / max(1, self.total_runs)) * 100.0, 1)
                    self.elapsed_sec = round(time.time() - t0, 1)

        # Compute statistically sound summaries (Mean, Std, 95% CI)
        summary = []
        curves = {}
        for arch in archs:
            runs = runs_by_arch[arch]
            n = len(runs)
            best_fits = np.array([r["best_fitness"] for r in runs], dtype=np.float64)
            params = np.array([r["final_params"] for r in runs], dtype=np.float64)
            clean_g = np.array([r["gen_clean_pct"] for r in runs], dtype=np.float64)
            noisy_g = np.array([r["gen_noisy_pct"] for r in runs], dtype=np.float64)
            conv_gens = [r["convergence_gen"] for r in runs if r["convergence_gen"] is not None]
            lap_secs = [r["best_lap_sec"] for r in runs if r["best_lap_sec"] is not None]

            ci95_fit = 1.96 * float(np.std(best_fits)) / math.sqrt(max(1, n))

            # Per-generation mean + CI curve
            gen_means = []
            gen_ci = []
            for g in range(generations):
                vals = [r["history"][g]["best_fitness"] for r in runs if g < len(r["history"])]
                if vals:
                    m = float(np.mean(vals))
                    sd = float(np.std(vals))
                    gen_means.append(round(m, 1))
                    gen_ci.append(round(1.96 * sd / math.sqrt(len(vals)), 1))

            curves[arch] = {
                "label": ARCH_LABELS.get(arch, arch),
                "mean": gen_means,
                "ci95": gen_ci,
            }

            summary.append({
                "arch": arch,
                "label": ARCH_LABELS.get(arch, arch),
                "seeds": n,
                "avg_params": round(float(np.mean(params)), 1),
                "mean_best_fit": round(float(np.mean(best_fits)), 1),
                "std_best_fit": round(float(np.std(best_fits)), 1),
                "ci95_fit": round(ci95_fit, 1),
                "convergence_rate_pct": round((len(conv_gens) / max(1, n)) * 100.0, 1),
                "mean_conv_gen": round(float(np.mean(conv_gens)), 1) if conv_gens else None,
                "mean_lap_sec": round(float(np.mean(lap_secs)), 2) if lap_secs else None,
                "gen_clean_pct": round(float(np.mean(clean_g)), 1),
                "gen_noisy_pct": round(float(np.mean(noisy_g)), 1),
            })

        with self.lock:
            self.summary = summary
            self.curves = curves
            self.elapsed_sec = round(time.time() - t0, 1)
            self.status_text = f"Готово за {self.elapsed_sec}s"
            self.running = False

    def get_status(self) -> Dict:
        with self.lock:
            return {
                "running": self.running,
                "progress": self.progress,
                "status_text": self.status_text,
                "completed_runs": self.completed_runs,
                "total_runs": self.total_runs,
                "elapsed_sec": self.elapsed_sec,
                "config": self.config,
                "summary": self.summary,
                "curves": self.curves,
            }

    def export_csv(self) -> str:
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "Architecture", "Seed", "Generation", "Params",
            "Best_Fitness", "Mean_Fitness", "Std_Fitness",
            "Survival_Rate_Pct", "Max_Lap_Pct", "Diversity",
            "Species_Count", "Best_Lap_Sec",
            "Unseen_Track_Clean_Pct", "Unseen_Track_Noisy_Pct",
        ])
        with self.lock:
            for run in self.raw_runs:
                for row in run["history"]:
                    writer.writerow([
                        run["arch"], run["seed"], row["generation"], row["param_count"],
                        row["best_fitness"], row["mean_fitness"], row["std_fitness"],
                        row["survival_rate"], row["max_lap_pct"], row["diversity"],
                        row["species_count"], row["best_lap_sec"] or "",
                        run["gen_clean_pct"], run["gen_noisy_pct"],
                    ])
        return output.getvalue()
