import math
import random
from typing import Dict, List, Optional, Tuple
import numpy as np


def _activate(x: np.ndarray, fn: str) -> np.ndarray:
    if fn == "relu":
        return np.maximum(0.0, x)
    if fn == "silu":
        clipped = np.clip(x, -20.0, 20.0)
        return clipped / (1.0 + np.exp(-clipped))
    return np.tanh(x)


def _activate_scalar(x: float, fn: str) -> float:
    if fn == "relu":
        return x if x > 0.0 else 0.0
    if fn == "silu":
        c = max(-20.0, min(20.0, x))
        return c / (1.0 + math.exp(-c))
    return math.tanh(x)


def _weight_histogram(weights: np.ndarray, bins: int = 12) -> Dict:
    if weights.size == 0:
        return {"counts": [0] * bins, "min": -2.0, "max": 2.0}
    clipped = np.clip(weights, -3.0, 3.0)
    counts, edges = np.histogram(clipped, bins=bins, range=(-3.0, 3.0))
    return {
        "counts": [int(c) for c in counts],
        "edges": [round(float(e), 2) for e in edges],
        "mean": round(float(np.mean(weights)), 3),
        "std": round(float(np.std(weights)), 3),
    }


class MLPBrain:
    """
    Configurable multi-layer neural network with optional Elman recurrent memory
    on the first hidden layer. Outputs 3 values: [steering (-1..1), throttle (0..1), brake (0..1)].
    """

    def __init__(
        self,
        input_size: int = 9,
        hidden_layers: Optional[List[int]] = None,
        output_size: int = 3,
        activation: str = "tanh",
        recurrent: bool = False,
        rng: Optional[np.random.Generator] = None,
    ):
        self.brain_type = "rnn" if recurrent else "mlp"
        self.input_size = int(input_size)
        self.hidden_layers = list(hidden_layers) if hidden_layers else [8]
        self.output_size = int(output_size)
        self.activation = activation
        self.recurrent = bool(recurrent)
        self.species_id = 0

        r = rng if rng is not None else np.random.default_rng()
        dims = [self.input_size] + self.hidden_layers + [self.output_size]
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []

        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            scale = math.sqrt(2.0 / max(1, fan_in))
            self.weights.append(r.standard_normal((fan_in, fan_out)) * scale)
            self.biases.append(np.zeros(fan_out, dtype=np.float64))

        # Elman recurrent weights on first hidden layer: h_t = act(x W0 + h_{t-1} Wr + b0)
        self.w_rec: Optional[np.ndarray] = None
        if self.recurrent and self.hidden_layers:
            h0 = self.hidden_layers[0]
            self.w_rec = r.standard_normal((h0, h0)) * math.sqrt(1.0 / max(1, h0))

        self.hidden_state = np.zeros(self.hidden_layers[0], dtype=np.float64) if self.hidden_layers else np.zeros(0)
        self.last_activations: List[List[float]] = [[0.0] * d for d in dims]

    def reset_state(self):
        if self.hidden_layers:
            self.hidden_state = np.zeros(self.hidden_layers[0], dtype=np.float64)

    def forward(self, inputs: np.ndarray) -> Tuple[float, float, float]:
        x = np.asarray(inputs, dtype=np.float64)
        acts = [x.tolist()]
        curr = x
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = np.dot(curr, self.weights[i]) + self.biases[i]
            if i == 0 and self.recurrent and self.w_rec is not None:
                z = z + np.dot(self.hidden_state, self.w_rec)
            if i < n_layers - 1:
                curr = _activate(z, self.activation)
                if i == 0 and self.recurrent:
                    self.hidden_state = curr.copy()
            else:
                # Output layer: steering tanh (-1..1), throttle sigmoid (0..1), brake sigmoid (0..1)
                steer = math.tanh(float(z[0]))
                throt = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, float(z[1])))))
                brk = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, float(z[2]))))) if len(z) > 2 else 0.0
                curr = np.array([steer, throt, brk], dtype=np.float64)
            acts.append(curr.tolist())

        self.last_activations = acts
        return float(curr[0]), float(curr[1]), float(curr[2])

    def get_param_count(self) -> int:
        total = sum(w.size + b.size for w, b in zip(self.weights, self.biases))
        if self.w_rec is not None:
            total += self.w_rec.size
        return int(total)

    def flat_params(self) -> np.ndarray:
        parts = []
        for w, b in zip(self.weights, self.biases):
            parts.append(w.ravel())
            parts.append(b.ravel())
        if self.w_rec is not None:
            parts.append(self.w_rec.ravel())
        return np.concatenate(parts)

    def clone(self) -> "MLPBrain":
        copy = MLPBrain(
            self.input_size,
            self.hidden_layers,
            self.output_size,
            self.activation,
            self.recurrent,
        )
        copy.weights = [w.copy() for w in self.weights]
        copy.biases = [b.copy() for b in self.biases]
        if self.w_rec is not None:
            copy.w_rec = self.w_rec.copy()
        copy.reset_state()
        return copy

    def mutate(self, rate: float = 0.16, strength: float = 0.35, rng: Optional[np.random.Generator] = None):
        r = rng if rng is not None else np.random.default_rng()
        params = list(self.weights) + list(self.biases)
        if self.w_rec is not None:
            params.append(self.w_rec)
        for p in params:
            mask = r.random(p.shape) < rate
            noise = r.standard_normal(p.shape) * strength
            p += mask * noise
            # Rare hard weight reset to escape local minima
            reset_mask = r.random(p.shape) < (rate * 0.05)
            if np.any(reset_mask):
                p[reset_mask] = r.standard_normal(int(np.sum(reset_mask))) * 0.8

    @staticmethod
    def crossover(p1: "MLPBrain", p2: "MLPBrain", rng: Optional[np.random.Generator] = None) -> "MLPBrain":
        r = rng if rng is not None else np.random.default_rng()
        child = p1.clone()
        for i in range(len(child.weights)):
            mw = r.random(child.weights[i].shape) < 0.5
            mb = r.random(child.biases[i].shape) < 0.5
            # Blend + uniform crossover hybrid
            alpha = 0.5
            blended_w = alpha * p1.weights[i] + (1.0 - alpha) * p2.weights[i]
            child.weights[i] = np.where(mw, p1.weights[i], np.where(r.random(mw.shape) < 0.3, blended_w, p2.weights[i]))
            child.biases[i] = np.where(mb, p1.biases[i], p2.biases[i])
        if child.w_rec is not None and p2.w_rec is not None:
            mr = r.random(child.w_rec.shape) < 0.5
            child.w_rec = np.where(mr, p1.w_rec, p2.w_rec)
        return child

    def to_visualization_dict(self) -> Dict:
        all_w = np.concatenate([w.ravel() for w in self.weights] + ([self.w_rec.ravel()] if self.w_rec is not None else []))
        return {
            "type": self.brain_type,
            "recurrent": self.recurrent,
            "activation": self.activation,
            "layers": [self.input_size] + self.hidden_layers + [self.output_size],
            "weights": [
                [[round(float(val), 3) for val in row] for row in w]
                for w in self.weights
            ],
            "w_rec": (
                [[round(float(val), 3) for val in row] for row in self.w_rec]
                if self.w_rec is not None
                else None
            ),
            "activations": [[round(float(v), 3) for v in layer] for layer in self.last_activations],
            "param_count": self.get_param_count(),
            "weight_hist": _weight_histogram(all_w),
        }

    def to_dict(self) -> Dict:
        return {
            "type": self.brain_type,
            "input_size": self.input_size,
            "hidden_layers": self.hidden_layers,
            "output_size": self.output_size,
            "activation": self.activation,
            "recurrent": self.recurrent,
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
            "w_rec": self.w_rec.tolist() if self.w_rec is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "MLPBrain":
        brain = cls(
            input_size=data["input_size"],
            hidden_layers=data["hidden_layers"],
            output_size=data["output_size"],
            activation=data.get("activation", "tanh"),
            recurrent=data.get("recurrent", False),
        )
        brain.weights = [np.array(w, dtype=np.float64) for w in data["weights"]]
        brain.biases = [np.array(b, dtype=np.float64) for b in data["biases"]]
        if data.get("w_rec") is not None:
            brain.w_rec = np.array(data["w_rec"], dtype=np.float64)
        return brain


# ============================================================================
# NEAT (NeuroEvolution of Augmenting Topologies)
# ============================================================================

class InnovationTracker:
    def __init__(self, start_node_id: int):
        self.next_innovation = 1
        self.next_node_id = start_node_id
        self.conn_innovations: Dict[Tuple[int, int], int] = {}
        self.split_nodes: Dict[int, int] = {}

    def get_conn_innovation(self, in_node: int, out_node: int) -> int:
        key = (in_node, out_node)
        if key not in self.conn_innovations:
            self.conn_innovations[key] = self.next_innovation
            self.next_innovation += 1
        return self.conn_innovations[key]

    def get_split_node_id(self, conn_innovation: int) -> int:
        if conn_innovation not in self.split_nodes:
            self.split_nodes[conn_innovation] = self.next_node_id
            self.next_node_id += 1
        return self.split_nodes[conn_innovation]


class NEATGenome:
    """
    Feed-forward NEAT genome supporting dynamic node/connection mutations,
    innovation-aligned crossover, compatibility distance, and topological evaluation.
    """

    def __init__(
        self,
        input_size: int = 9,
        output_size: int = 3,
        activation: str = "tanh",
        tracker: Optional[InnovationTracker] = None,
        init_connected: bool = True,
        rng: Optional[random.Random] = None,
    ):
        self.brain_type = "neat"
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation
        self.species_id = 0

        r = rng if rng is not None else random
        # node_id -> {"type": "input"|"hidden"|"output", "bias": float, "layer": float}
        self.nodes: Dict[int, Dict] = {}
        for i in range(input_size):
            self.nodes[i] = {"type": "input", "bias": 0.0, "layer": 0.0}
        for o in range(output_size):
            nid = input_size + o
            self.nodes[nid] = {"type": "output", "bias": r.uniform(-0.3, 0.3), "layer": 1.0}

        # innovation -> {"in": int, "out": int, "weight": float, "enabled": bool, "innov": int}
        self.connections: Dict[int, Dict] = {}

        if init_connected and tracker is not None:
            for i in range(input_size):
                for o in range(output_size):
                    out_id = input_size + o
                    innov = tracker.get_conn_innovation(i, out_id)
                    self.connections[innov] = {
                        "in": i,
                        "out": out_id,
                        "weight": r.gauss(0.0, 0.7),
                        "enabled": True,
                        "innov": innov,
                    }

        self._eval_order: List[int] = []
        self._incoming: Dict[int, List[Tuple[int, float]]] = {}
        self.last_node_values: Dict[int, float] = {nid: 0.0 for nid in self.nodes}
        self._compiled = False

    def reset_state(self):
        self.last_node_values = {nid: 0.0 for nid in self.nodes}

    def _compile(self):
        # Compute topological sort over enabled connections (DAG guaranteed by layer order)
        incoming: Dict[int, List[Tuple[int, float]]] = {nid: [] for nid in self.nodes}
        for c in self.connections.values():
            if c["enabled"] and c["in"] in self.nodes and c["out"] in self.nodes:
                incoming[c["out"]].append((c["in"], c["weight"]))

        hidden_ids = [nid for nid, n in self.nodes.items() if n["type"] == "hidden"]
        hidden_ids.sort(key=lambda nid: (self.nodes[nid]["layer"], nid))
        output_ids = [self.input_size + o for o in range(self.output_size)]

        self._incoming = incoming
        self._eval_order = hidden_ids + output_ids
        self._compiled = True

    def forward(self, inputs: np.ndarray) -> Tuple[float, float, float]:
        if not self._compiled:
            self._compile()

        vals: Dict[int, float] = {}
        for i in range(self.input_size):
            vals[i] = float(inputs[i])

        for nid in self._eval_order:
            node = self.nodes[nid]
            s = node["bias"]
            for src, w in self._incoming[nid]:
                s += vals.get(src, 0.0) * w
            if node["type"] == "hidden":
                vals[nid] = _activate_scalar(s, self.activation)
            else:
                out_idx = nid - self.input_size
                if out_idx == 0:
                    vals[nid] = math.tanh(s)
                else:
                    c = max(-15.0, min(15.0, s))
                    vals[nid] = 1.0 / (1.0 + math.exp(-c))

        self.last_node_values = vals
        o0 = vals.get(self.input_size, 0.0)
        o1 = vals.get(self.input_size + 1, 0.5)
        o2 = vals.get(self.input_size + 2, 0.0)
        return float(o0), float(o1), float(o2)

    def get_param_count(self) -> int:
        enabled_conns = sum(1 for c in self.connections.values() if c["enabled"])
        non_input_nodes = sum(1 for n in self.nodes.values() if n["type"] != "input")
        return int(enabled_conns + non_input_nodes)

    def hidden_count(self) -> int:
        return sum(1 for n in self.nodes.values() if n["type"] == "hidden")

    def clone(self) -> "NEATGenome":
        g = NEATGenome(self.input_size, self.output_size, self.activation, tracker=None, init_connected=False)
        g.nodes = {nid: dict(info) for nid, info in self.nodes.items()}
        g.connections = {inv: dict(c) for inv, c in self.connections.items()}
        g.species_id = self.species_id
        g._compiled = False
        return g

    def mutate(
        self,
        tracker: InnovationTracker,
        weight_rate: float = 0.8,
        weight_strength: float = 0.4,
        add_conn_rate: float = 0.14,
        add_node_rate: float = 0.08,
        rng: Optional[random.Random] = None,
    ):
        r = rng if rng is not None else random
        # 1. Weight & bias mutations
        for c in self.connections.values():
            if r.random() < weight_rate:
                if r.random() < 0.08:
                    c["weight"] = r.gauss(0.0, 1.0)
                else:
                    c["weight"] += r.gauss(0.0, weight_strength)
                    c["weight"] = max(-6.0, min(6.0, c["weight"]))

        for n in self.nodes.values():
            if n["type"] != "input" and r.random() < (weight_rate * 0.5):
                n["bias"] += r.gauss(0.0, weight_strength * 0.6)
                n["bias"] = max(-4.0, min(4.0, n["bias"]))

        # 2. Structural mutation: add connection (strictly forward by layer to keep DAG)
        if r.random() < add_conn_rate:
            existing_pairs = {(c["in"], c["out"]) for c in self.connections.values()}
            node_ids = list(self.nodes.keys())
            candidates = []
            for u in node_ids:
                if self.nodes[u]["type"] == "output":
                    continue
                for v in node_ids:
                    if self.nodes[v]["type"] == "input":
                        continue
                    if self.nodes[u]["layer"] < self.nodes[v]["layer"] and (u, v) not in existing_pairs:
                        candidates.append((u, v))
            if candidates:
                u, v = r.choice(candidates)
                innov = tracker.get_conn_innovation(u, v)
                self.connections[innov] = {
                    "in": u,
                    "out": v,
                    "weight": r.gauss(0.0, 0.8),
                    "enabled": True,
                    "innov": innov,
                }

        # 3. Structural mutation: add node (split an enabled connection)
        if r.random() < add_node_rate and len(self.nodes) < (self.input_size + self.output_size + 28):
            enabled_conns = [c for c in self.connections.values() if c["enabled"]]
            if enabled_conns:
                conn = r.choice(enabled_conns)
                conn["enabled"] = False
                new_nid = tracker.get_split_node_id(conn["innov"])
                if new_nid not in self.nodes:
                    l_in = self.nodes[conn["in"]]["layer"]
                    l_out = self.nodes[conn["out"]]["layer"]
                    self.nodes[new_nid] = {
                        "type": "hidden",
                        "bias": 0.0,
                        "layer": 0.5 * (l_in + l_out),
                    }
                inv1 = tracker.get_conn_innovation(conn["in"], new_nid)
                inv2 = tracker.get_conn_innovation(new_nid, conn["out"])
                self.connections[inv1] = {
                    "in": conn["in"],
                    "out": new_nid,
                    "weight": 1.0,
                    "enabled": True,
                    "innov": inv1,
                }
                self.connections[inv2] = {
                    "in": new_nid,
                    "out": conn["out"],
                    "weight": conn["weight"],
                    "enabled": True,
                    "innov": inv2,
                }

        self._compiled = False

    @staticmethod
    def compatibility_distance(g1: "NEATGenome", g2: "NEATGenome", c1: float = 1.0, c2: float = 1.0, c3: float = 0.45) -> float:
        invs1 = set(g1.connections.keys())
        invs2 = set(g2.connections.keys())
        if not invs1 and not invs2:
            return 0.0

        max1 = max(invs1) if invs1 else 0
        max2 = max(invs2) if invs2 else 0
        max_common = min(max1, max2)

        matching = invs1 & invs2
        diff = invs1 ^ invs2
        excess = sum(1 for i in diff if i > max_common)
        disjoint = len(diff) - excess

        avg_w_diff = 0.0
        if matching:
            avg_w_diff = sum(abs(g1.connections[i]["weight"] - g2.connections[i]["weight"]) for i in matching) / len(matching)

        n = max(len(invs1), len(invs2), 1)
        if n < 20:
            n = 1
        return (c1 * excess) / n + (c2 * disjoint) / n + c3 * avg_w_diff

    @staticmethod
    def crossover(fitter: "NEATGenome", other: "NEATGenome", rng: Optional[random.Random] = None) -> "NEATGenome":
        r = rng if rng is not None else random
        child = fitter.clone()
        for inv, c1 in list(child.connections.items()):
            if inv in other.connections:
                c2 = other.connections[inv]
                chosen = c1 if r.random() < 0.5 else c2
                child.connections[inv] = dict(chosen)
                if not c1["enabled"] or not c2["enabled"]:
                    child.connections[inv]["enabled"] = r.random() > 0.75
        for nid, n1 in list(child.nodes.items()):
            if nid in other.nodes and n1["type"] != "input":
                if r.random() < 0.5:
                    child.nodes[nid]["bias"] = other.nodes[nid]["bias"]
        child._compiled = False
        return child

    def to_visualization_dict(self) -> Dict:
        nodes_vis = []
        for nid, info in sorted(self.nodes.items()):
            nodes_vis.append({
                "id": nid,
                "type": info["type"],
                "layer": round(float(info["layer"]), 4),
                "activation": round(float(self.last_node_values.get(nid, 0.0)), 3),
                "bias": round(float(info["bias"]), 3),
            })
        edges_vis = []
        weights_arr = []
        for c in self.connections.values():
            if c["enabled"]:
                edges_vis.append({
                    "in": c["in"],
                    "out": c["out"],
                    "weight": round(float(c["weight"]), 3),
                })
                weights_arr.append(c["weight"])
        return {
            "type": "neat",
            "input_size": self.input_size,
            "output_size": self.output_size,
            "hidden_count": self.hidden_count(),
            "species_id": self.species_id,
            "nodes": nodes_vis,
            "edges": edges_vis,
            "param_count": self.get_param_count(),
            "weight_hist": _weight_histogram(np.array(weights_arr, dtype=np.float64)),
        }

    def to_dict(self) -> Dict:
        return {
            "type": "neat",
            "input_size": self.input_size,
            "output_size": self.output_size,
            "activation": self.activation,
            "nodes": {str(k): v for k, v in self.nodes.items()},
            "connections": {str(k): v for k, v in self.connections.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "NEATGenome":
        g = cls(
            input_size=data["input_size"],
            output_size=data["output_size"],
            activation=data.get("activation", "tanh"),
            tracker=None,
            init_connected=False,
        )
        g.nodes = {int(k): dict(v) for k, v in data["nodes"].items()}
        g.connections = {int(k): dict(v) for k, v in data["connections"].items()}
        g._compiled = False
        return g


class NEATSpecies:
    def __init__(self, species_id: int, representative: NEATGenome):
        self.id = species_id
        self.representative = representative.clone()
        self.members: List[Tuple[NEATGenome, float]] = []
        self.best_fitness = -1e9
        self.stagnation = 0


class NEATEvolver:
    """Manages speciation, adjusted fitness sharing, and reproduction for a NEAT population."""

    def __init__(self, input_size: int, output_size: int, activation: str = "tanh", seed: Optional[int] = None):
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation
        self.rng = random.Random(seed)
        self.tracker = InnovationTracker(start_node_id=input_size + output_size)
        self.species: List[NEATSpecies] = []
        self.next_species_id = 1
        self.compat_threshold = 1.8

    def create_initial_population(self, size: int) -> List[NEATGenome]:
        pop = []
        for _ in range(size):
            g = NEATGenome(
                self.input_size,
                self.output_size,
                self.activation,
                tracker=self.tracker,
                init_connected=True,
                rng=self.rng,
            )
            # Small chance to start with 1 hidden node for immediate structural variety
            if self.rng.random() < 0.25:
                g.mutate(self.tracker, weight_rate=0.3, add_conn_rate=0.0, add_node_rate=1.0, rng=self.rng)
            pop.append(g)
        return pop

    def evolve(
        self,
        genomes_and_fitness: List[Tuple[NEATGenome, float]],
        population_size: int,
        mutation_scale: float = 1.0,
    ) -> Tuple[List[NEATGenome], int]:
        # 1. Speciate
        for sp in self.species:
            sp.members.clear()

        for genome, fit in genomes_and_fitness:
            placed = False
            for sp in self.species:
                if NEATGenome.compatibility_distance(genome, sp.representative) < self.compat_threshold:
                    sp.members.append((genome, fit))
                    genome.species_id = sp.id
                    placed = True
                    break
            if not placed:
                sp = NEATSpecies(self.next_species_id, genome)
                self.next_species_id += 1
                sp.members.append((genome, fit))
                genome.species_id = sp.id
                self.species.append(sp)

        self.species = [sp for sp in self.species if sp.members]

        # Dynamically steer species count toward 4..8
        if len(self.species) < 4:
            self.compat_threshold = max(0.6, self.compat_threshold - 0.12)
        elif len(self.species) > 8:
            self.compat_threshold = min(4.5, self.compat_threshold + 0.12)

        # 2. Update species stats & pick representatives
        species_adj_sums = []
        for sp in self.species:
            sp.members.sort(key=lambda x: x[1], reverse=True)
            sp.representative = sp.members[0][0].clone()
            top_fit = sp.members[0][1]
            if top_fit > sp.best_fitness + 1e-3:
                sp.best_fitness = top_fit
                sp.stagnation = 0
            else:
                sp.stagnation += 1
            mean_fit = sum(max(0.01, f) for _, f in sp.members) / len(sp.members)
            species_adj_sums.append((sp, mean_fit))

        # Keep at least top 2 species even if stagnant
        if len(self.species) > 2:
            self.species.sort(key=lambda s: s.best_fitness, reverse=True)
            kept = []
            for idx, sp in enumerate(self.species):
                if idx < 2 or sp.stagnation < 14:
                    kept.append(sp)
            self.species = kept
            species_adj_sums = [
                (sp, sum(max(0.01, f) for _, f in sp.members) / len(sp.members))
                for sp in self.species
            ]

        total_adj = sum(s for _, s in species_adj_sums) or 1.0
        next_pop: List[NEATGenome] = []

        # Global champion elitism
        global_sorted = sorted(genomes_and_fitness, key=lambda x: x[1], reverse=True)
        for i in range(min(2, len(global_sorted))):
            champ = global_sorted[i][0].clone()
            next_pop.append(champ)

        # Allocate offspring per species
        for sp, adj_mean in species_adj_sums:
            quota = max(1, int(round((adj_mean / total_adj) * (population_size - len(next_pop)))))
            # Elitism inside species
            if len(sp.members) >= 3 and len(next_pop) < population_size:
                next_pop.append(sp.members[0][0].clone())
                quota -= 1

            survivors_n = max(1, int(math.ceil(len(sp.members) * 0.45)))
            pool = sp.members[:survivors_n]

            for _ in range(max(0, quota)):
                if len(next_pop) >= population_size:
                    break
                if len(pool) >= 2 and self.rng.random() < 0.75:
                    p1, f1 = self.rng.choice(pool)
                    p2, f2 = self.rng.choice(pool)
                    fitter, other = (p1, p2) if f1 >= f2 else (p2, p1)
                    child = NEATGenome.crossover(fitter, other, rng=self.rng)
                else:
                    child = self.rng.choice(pool)[0].clone()

                child.mutate(
                    self.tracker,
                    weight_rate=min(0.95, 0.78 * mutation_scale),
                    weight_strength=0.38 * mutation_scale,
                    add_conn_rate=min(0.4, 0.14 * mutation_scale),
                    add_node_rate=min(0.25, 0.08 * mutation_scale),
                    rng=self.rng,
                )
                child.species_id = sp.id
                next_pop.append(child)

        # Pad if rounding left slots open
        while len(next_pop) < population_size:
            parent = global_sorted[self.rng.randrange(min(6, len(global_sorted)))][0]
            child = parent.clone()
            child.mutate(
                self.tracker,
                weight_rate=0.8,
                weight_strength=0.4 * mutation_scale,
                add_conn_rate=0.15,
                add_node_rate=0.08,
                rng=self.rng,
            )
            next_pop.append(child)

        return next_pop[:population_size], len(self.species)


def brain_from_dict(data: Dict):
    btype = data.get("type", "mlp")
    if btype == "neat":
        return NEATGenome.from_dict(data)
    return MLPBrain.from_dict(data)


def parse_architecture_preset(preset: str, input_size: int = 9, output_size: int = 3, activation: str = "tanh", seed: Optional[int] = None):
    """
    Supported presets:
      - 'mlp_4'    -> 1 hidden layer [4]
      - 'mlp_12'   -> 1 hidden layer [12]
      - 'mlp_24'   -> 1 hidden layer [24]
      - 'deep_12_8'-> 2 hidden layers [12, 8]
      - 'rnn_8'    -> Elman Recurrent [8]
      - 'rnn_16'   -> Elman Recurrent [16]
      - 'neat'     -> NEAT evolving topology
    """
    rng = np.random.default_rng(seed)
    if preset == "mlp_4":
        return MLPBrain(input_size, [4], output_size, activation, recurrent=False, rng=rng)
    if preset == "mlp_12":
        return MLPBrain(input_size, [12], output_size, activation, recurrent=False, rng=rng)
    if preset == "mlp_24":
        return MLPBrain(input_size, [24], output_size, activation, recurrent=False, rng=rng)
    if preset == "deep_12_8":
        return MLPBrain(input_size, [12, 8], output_size, activation, recurrent=False, rng=rng)
    if preset == "rnn_8":
        return MLPBrain(input_size, [8], output_size, activation, recurrent=True, rng=rng)
    if preset == "rnn_16":
        return MLPBrain(input_size, [16], output_size, activation, recurrent=True, rng=rng)
    # Custom format like "custom:10,6"
    if preset.startswith("custom:"):
        dims = [max(2, min(32, int(x))) for x in preset.split(":", 1)[1].split(",") if x.strip().isdigit()]
        if dims:
            return MLPBrain(input_size, dims, output_size, activation, recurrent=False, rng=rng)
    return MLPBrain(input_size, [8], output_size, activation, recurrent=False, rng=rng)
