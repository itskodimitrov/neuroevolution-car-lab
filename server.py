import asyncio
import csv
import io
import json
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from brains import brain_from_dict
from experiments import BatchExperimentManager
from simulation import Simulation

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

sim = Simulation()
batch_mgr = BatchExperimentManager()
state = {"paused": False, "speed": 1}
connected_clients = set()


async def broadcast(payload_dict: Dict):
    if not connected_clients:
        return
    text = json.dumps(payload_dict)
    dead = []
    for ws in list(connected_clients):
        try:
            await ws.send_text(text)
        except Exception:
            dead.append(ws)
    for ws in dead:
        connected_clients.discard(ws)


async def simulation_loop():
    while True:
        t_start = time.perf_counter()
        if not state["paused"] and connected_clients:
            steps_target = 1 if sim.mode == "human" else state["speed"]
            # Cap time spent per frame (~22ms) so high speeds stay responsive
            for i in range(steps_target):
                sim.step()
                if i > 0 and (time.perf_counter() - t_start) > 0.022:
                    break

            await broadcast({
                "type": "tick",
                "data": sim.get_state_payload(),
                "paused": state["paused"],
                "speed": state["speed"],
            })

        elapsed = time.perf_counter() - t_start
        await asyncio.sleep(max(0.004, (1 / 45) - elapsed))


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(simulation_loop())
    yield
    task.cancel()


app = FastAPI(title="NeuroEvolution Pro Lab", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


def _build_live_csv() -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Population",
        "Architecture",
        "Generation",
        "Trainable_Parameters",
        "Avg_Params",
        "Best_Fitness",
        "Mean_Fitness",
        "Std_Deviation",
        "Survival_Rate_Pct",
        "Max_Lap_Progress_Pct",
        "Best_Lap_Sec",
        "Avg_Top_Speed",
        "Diversity",
        "Species_Count",
        "Mutation_Scale",
    ])
    pops = [sim.pop_a] + ([sim.pop_b] if (sim.mode == "dual" or sim.pop_b.history) else [])
    for pop in pops:
        for row in pop.history:
            writer.writerow([
                row["pop"],
                row["arch"],
                row["generation"],
                row["param_count"],
                row["avg_params"],
                row["best_fitness"],
                row["mean_fitness"],
                row["std_fitness"],
                row["survival_rate"],
                row["max_lap_pct"],
                row["best_lap_sec"] or "",
                row["avg_top_speed"],
                row["diversity"],
                row["species_count"],
                row["mut_scale"],
            ])
    return output.getvalue()


def _build_markdown_report() -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# NeuroEvolution Pro Lab — Научен Отчет и Резултати",
        f"- **Дата и час на експорта:** {now_str}",
        f"- **Режим:** `{sim.mode}`",
        f"- **Писта:** {sim.track.name} (`{sim.track.preset}`), ширина: {sim.track.half_width * 2:.0f}px",
        f"- **Физика:** `{sim.physics_mode}` | **LiDAR лъчи:** {sim.ray_count} (+2 телеметрия) | **Сензорен шум σ:** {sim.sensor_noise * 100:.1f}%",
        f"- **Препятствия:** {len(sim.track.obstacles)} конуса | **Ледени зони:** {len(sim.track.ice_zones)} | **Трафик:** {'Да' if sim.track.traffic_enabled else 'Не'}",
        "",
        "## 1. Резултати от текущата симулация",
    ]
    pops = [sim.pop_a] + ([sim.pop_b] if (sim.mode == "dual" or sim.pop_b.history) else [])
    for pop in pops:
        last = pop.history[-1] if pop.history else None
        best_lap = f"{pop.best_lap_ticks / 60.0:.2f}s" if pop.best_lap_ticks else "—"
        conv = f"Поколение #{pop.convergence_gen}" if pop.convergence_gen else "Не е достигната"
        mean_std_str = f"{last['mean_fitness']} ± {last['std_fitness']}" if last else "—"
        surv_str = f"{last['survival_rate']}%" if last else "—"
        lines.extend([
            f"### Популация {pop.tag} (`{pop.arch_preset}`)",
            f"- **Активация:** `{pop.activation}` | **Селекция:** `{pop.selection_method}` | **Размер популация:** {pop.population_size}",
            f"- **Изминати поколения:** {len(pop.history)}",
            f"- **Обучаеми параметри (лидер):** {last['param_count'] if last else '—'}",
            f"- **Рекорден Best Fitness:** {round(pop.best_ever_fitness, 2) if pop.best_ever_fitness > -1e8 else '—'}",
            f"- **Последно поколение (Mean ± σ):** {mean_std_str}",
            f"- **Сходимост (100% обиколка):** {conv}",
            f"- **Най-бърза обиколка:** {best_lap}",
            f"- **Оцелели (последно пок.):** {surv_str} | **Видове (Species):** {pop.species_count}",
            "",
        ])

    if sim.last_generalization_result:
        g = sim.last_generalization_result
        lines.append(f"## 2. Тест за Генерализация (3 невиждани писти, шум σ={g['noise'] * 100:.0f}%)")
        for key, label in (("pop_a", "Популация A"), ("pop_b", "Популация B")):
            obj = g.get(key)
            if not obj:
                continue
            lines.append(f"- **{label} (`{obj['arch']}`, {obj['params']} парам.):** Средно **{obj['avg_clean_pct']}%** (чисто) / **{obj['avg_noisy_pct']}%** (с шум)")
            for d in obj["details"]:
                lines.append(f"  - {d['track']}: {d['clean_pct']}% чисто / {d['noisy_pct']}% шум")
        lines.append("")

    bst = batch_mgr.get_status()
    if bst["summary"]:
        lines.extend([
            "## 3. Multi-Seed Batch Експеримент (Статистическо обобщение)",
            "| Архитектура | Seeds | Параметри | Best Fitness ± 95% CI | Сходимост (%) | Средно Пок. Сход. | Unseen (Чист / Шум) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in bst["summary"]:
            lines.append(
                f"| {r['label']} | {r['seeds']} | {r['avg_params']} | "
                f"{r['mean_best_fit']} ± {r['ci95_fit']} | {r['convergence_rate_pct']}% | "
                f"{r['mean_conv_gen'] or '—'} | {r['gen_clean_pct']}% / {r['gen_noisy_pct']}% |"
            )
        lines.append("")

    lines.append("## 4. Хронологичен лог на събитията (последни 50)")
    for ev in sim.event_log[-50:]:
        lines.append(f"- `[{ev['time']}]` **[{ev['category']}]** {ev['message']}")

    return "\n".join(lines) + "\n"


@app.get("/export-csv")
async def export_csv():
    csv_text = _build_live_csv()
    filename = f"neuroevolution_{sim.mode}_{sim.pop_a.arch_preset}.csv"
    return StreamingResponse(
        iter([csv_text]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.get("/export-bundle")
async def export_bundle():
    """Downloads a complete ZIP archive containing summary report, CSV tables, event logs, generalization & batch results, and champion brains."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("01_summary_report.md", _build_markdown_report())
        zf.writestr("02_live_generations.csv", _build_live_csv())

        log_txt = "\n".join(f"[{e['iso']}] [{e['category']}] {e['message']}" for e in sim.event_log) + "\n"
        zf.writestr("03_event_log.txt", log_txt)
        zf.writestr("03_event_log.json", json.dumps(sim.event_log, ensure_ascii=False, indent=2))

        if sim.last_generalization_result:
            zf.writestr("04_generalization_test.json", json.dumps(sim.last_generalization_result, ensure_ascii=False, indent=2))

        for pop in (sim.pop_a, sim.pop_b):
            if pop is sim.pop_b and sim.mode != "dual" and not pop.history:
                continue
            champ = pop.hall_of_fame_brain or (max(pop.cars, key=lambda c: c.fitness).brain if pop.cars else None)
            if champ is not None:
                zf.writestr(
                    f"05_champion_{pop.tag}_{pop.arch_preset}.json",
                    json.dumps({
                        "pop": pop.tag,
                        "arch": pop.arch_preset,
                        "generation": pop.generation,
                        "best_fitness": round(pop.best_ever_fitness, 2),
                        "brain": champ.to_dict(),
                    }, indent=2),
                )

        bst = batch_mgr.get_status()
        if bst["summary"]:
            zf.writestr("06_batch_raw_runs.csv", batch_mgr.export_csv())
            s_out = io.StringIO()
            w = csv.DictWriter(s_out, fieldnames=list(bst["summary"][0].keys()))
            w.writeheader()
            w.writerows(bst["summary"])
            zf.writestr("06_batch_summary_ci95.csv", s_out.getvalue())
            zf.writestr("06_batch_summary.json", json.dumps(bst, ensure_ascii=False, indent=2))

    buf.seek(0)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"neuroevolution_report_{stamp}.zip"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.get("/api/brain/export/{pop_tag}")
async def export_brain(pop_tag: str):
    pop = sim.pop_b if pop_tag.upper() == "B" else sim.pop_a
    brain = pop.hall_of_fame_brain
    if brain is None and pop.cars:
        brain = max(pop.cars, key=lambda c: c.fitness).brain
    if brain is None:
        raise HTTPException(status_code=404, detail="No brain available to export.")

    payload = {
        "meta": {
            "pop": pop.tag,
            "arch": pop.arch_preset,
            "generation": pop.generation,
            "ray_count": sim.ray_count,
            "track": sim.track.name,
            "best_fitness": round(pop.best_ever_fitness, 2),
            "best_lap_sec": round(pop.best_lap_ticks / 60.0, 2) if pop.best_lap_ticks else None,
        },
        "brain": brain.to_dict(),
    }
    text = json.dumps(payload, indent=2)
    filename = f"champion_{pop.tag}_{pop.arch_preset}_gen{pop.generation}.json"
    return StreamingResponse(
        iter([text]),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.post("/api/brain/import/{pop_tag}")
async def import_brain(pop_tag: str, payload: Dict):
    try:
        brain_data = payload.get("brain", payload)
        brain = brain_from_dict(brain_data)
        expected_in = sim.ray_count + 2
        if brain.input_size != expected_in:
            # Adjust sim ray_count automatically to match imported brain if valid
            rc = brain.input_size - 2
            if rc in (5, 7, 9):
                sim.configure({"ray_count": rc})
            else:
                raise ValueError(f"Несъвместим брой входове ({brain.input_size}), очаквани {expected_in}.")
        pop = sim.pop_b if pop_tag.upper() == "B" else sim.pop_a
        pop.inject_champion_brain(brain, sim.track)
        if sim.mode == "human":
            sim._setup_human_race()
        await broadcast({
            "type": "tick",
            "data": sim.get_state_payload(),
            "paused": state["paused"],
            "speed": state["speed"],
        })
        return JSONResponse({"ok": True, "params": brain.get_param_count(), "type": brain.brain_type})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/experiments/start")
async def start_experiment(config: Dict):
    started = batch_mgr.start(config)
    if started:
        sim.log_event("BATCH", f"Стартиран Batch експеримент: {config.get('archs')} × {config.get('seeds')} seeds")
    return JSONResponse({"started": started, "status": batch_mgr.get_status()})


@app.post("/api/experiments/cancel")
async def cancel_experiment():
    batch_mgr.cancel()
    return JSONResponse({"ok": True})


@app.get("/api/experiments/status")
async def experiment_status():
    return JSONResponse(batch_mgr.get_status())


@app.get("/api/experiments/csv")
async def experiment_csv():
    csv_data = batch_mgr.export_csv()
    return StreamingResponse(
        iter([csv_data]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=batch_experiment_results.csv"},
    )


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    connected_clients.add(ws)

    await ws.send_text(json.dumps({
        "type": "init",
        "track": sim.track.to_dict(),
        "data": sim.get_state_payload(),
        "paused": state["paused"],
        "speed": state["speed"],
    }))

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            action = msg.get("action")
            track_changed = False

            if action == "set_mode":
                sim.set_mode(msg.get("mode", "single"))
                if sim.mode == "human":
                    state["speed"] = 1
                    state["paused"] = False
            elif action == "set_speed":
                state["speed"] = max(1, min(100, int(msg.get("speed", 1))))
            elif action == "toggle_pause":
                state["paused"] = not state["paused"]
            elif action == "reset":
                sim.reset_populations()
            elif action == "configure":
                sim.configure(msg.get("config", {}))
            elif action == "set_track":
                sim.set_track(
                    preset=msg.get("preset", "classic"),
                    custom_points=msg.get("custom_points"),
                    seed=msg.get("seed"),
                    keep_brains=bool(msg.get("keep_brains", False)),
                )
                track_changed = True
            elif action == "add_obstacle":
                sim.track.add_obstacle(float(msg["x"]), float(msg["y"]))
                track_changed = True
            elif action == "add_ice":
                sim.track.add_ice_zone(float(msg["x"]), float(msg["y"]))
                track_changed = True
            elif action == "clear_hazards":
                sim.track.clear_hazards()
                track_changed = True
            elif action == "toggle_traffic":
                sim.track.set_traffic(not sim.track.traffic_enabled)
                track_changed = True
            elif action == "select_car":
                sim.selected_car_id = msg.get("car_id")
            elif action == "human_input":
                for k in ("up", "down", "left", "right", "brake"):
                    if k in msg:
                        sim.human_controls[k] = bool(msg[k])
            elif action == "run_generalization":
                noise = float(msg.get("noise", 0.06))
                sim.run_generalization_test(noise=noise)

            if track_changed:
                await broadcast({
                    "type": "track_update",
                    "track": sim.track.to_dict(),
                })

            await broadcast({
                "type": "tick",
                "data": sim.get_state_payload(),
                "paused": state["paused"],
                "speed": state["speed"],
            })
    except WebSocketDisconnect:
        connected_clients.discard(ws)
