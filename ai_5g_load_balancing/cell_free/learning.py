"""Train local and GraphSAGE-style residual estimators on independent topologies."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from .distributed_csi import CooperationGraph, JointLmmse
from .fronthaul import LinkConfig
from .phy import large_scale_gain, pilot_estimator_weights
from .scenarios import CsiMetrics, Scenario, ScenarioConfig


@dataclass(frozen=True)
class LearningConfig:
    training_topologies: int = 12
    validation_topologies: int = 3
    epochs: int = 12
    hidden: int = 24
    message_width: int = 8
    message_bits: int = 6
    depth: int = 2
    degree: int = 2
    learning_rate: float = .002
    nominal_path_loss_exponent: float = 3


@dataclass(frozen=True)
class Trial:
    scenario: Scenario
    features: np.ndarray
    baseline: np.ndarray
    scale: np.ndarray
    channels: np.ndarray
    pilots: np.ndarray


def pack_complex(values: np.ndarray) -> np.ndarray:
    """Pack real/imaginary antenna components for each AP-UE pair."""
    transposed = np.swapaxes(values, -1, -2)
    return np.concatenate([transposed.real, transposed.imag], axis=-1).astype(np.float32)


def unpack_complex(values: np.ndarray) -> np.ndarray:
    real, imag = np.split(values, 2, axis=-1)
    return np.swapaxes(real + 1j * imag, -1, -2)


def collect_trial(config: ScenarioConfig, settings: LearningConfig, seed: int) -> Trial:
    """Build deployable features from local pilots and nominal geometric gains."""
    scenario = config.build(seed)
    gain = large_scale_gain(scenario.topology, config.propagation.frequency_ghz,
                            settings.nominal_path_loss_exponent)
    (ls, _), (weights, _) = pilot_estimator_weights(gain, scenario.assignment,
                                                   scenario.pilot_energy, scenario.noise)
    scale = np.sqrt(gain[:, None])
    channels, pilots = map(np.stack, zip(*scenario.trace()))
    selected = pilots[..., scenario.assignment]
    approximate = weights[:, None] * selected
    ls_scaled = pack_complex(ls * selected / scale)
    approximate_scaled = pack_complex(approximate / scale)
    snr = np.log1p(gain * scenario.pilot_energy / scenario.noise)
    reuse = np.bincount(scenario.assignment, minlength=config.pilots)[scenario.assignment]
    extra = np.broadcast_to(np.stack([snr, np.broadcast_to(reuse, gain.shape)], axis=-1),
                            (*ls_scaled.shape[:-1], 2))
    features = np.concatenate((ls_scaled, approximate_scaled, extra), axis=-1).astype(np.float32)
    return Trial(scenario, features, approximate, scale, channels, pilots)


def delivery_masks(trial: Trial, settings: LearningConfig, link: LinkConfig, seed: int,
                   *, bits: int | None = None) -> tuple[np.ndarray, float]:
    """Draw independent channel deliveries under a one-packet-per-edge round budget."""
    cfg = trial.scenario.config
    graph = CooperationGraph.build(np.asarray(trial.scenario.geometry()["ap_xy"]), settings.degree)
    aps, users = trial.scenario.mask.shape
    bits = settings.message_bits if bits is None else bits
    payload_bits = settings.message_width * users * bits + link.protocol_bits
    duration = cfg.block_seconds / settings.depth
    shape = (cfg.blocks, settings.depth, aps, aps)
    eligible = np.zeros((aps, aps), dtype=bool)
    # Reserve one round per layer, including the worst configured jitter. Queues
    # are unnecessary since an admitted packet finishes before the next round.
    latency = payload_bits / link.capacity_bps + link.processing_seconds + link.jitter_seconds
    latency += link.propagation_seconds
    if link.available and latency <= duration:
        for source, neighbors in enumerate(graph.neighbors):
            eligible[list(neighbors), source] = True
    rng = np.random.default_rng(seed)
    delivered = (rng.random(shape) >= link.loss_probability) & eligible
    sent = float(settings.depth * eligible.sum() * payload_bits)
    return delivered.astype(np.float32), sent


def _model(torch, input_width: int, antennas: int, settings: LearningConfig, graph: bool):
    nn = torch.nn

    class ResidualEstimator(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = settings.hidden
            self.encoder = nn.Sequential(nn.Linear(input_width, hidden), nn.GELU())
            layers = settings.depth if graph else 0
            self.messages = nn.ModuleList(nn.Linear(hidden, settings.message_width) for _ in range(layers))
            self.updates = nn.ModuleList(
                nn.Sequential(nn.Linear(hidden + settings.message_width, hidden), nn.GELU())
                for _ in range(layers)
            )
            self.output = nn.Linear(hidden, 2 * antennas)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

        def forward(self, features, edges, bits):
            state = self.encoder(features)
            for step, (message_layer, update) in enumerate(zip(self.messages, self.updates)):
                message = torch.tanh(message_layer(state))
                if bits < 32:
                    levels = (1 << bits) - 1
                    rounded = torch.round((message + 1) * (levels / 2)) * (2 / levels) - 1
                    message = message + (rounded - message).detach()
                adjacency = edges[:, step]
                aggregation = torch.einsum("bij,bjkm->bikm", adjacency, message)
                aggregation = aggregation / adjacency.sum(dim=-1).clamp(min=1)[..., None, None]
                state = state + update(torch.cat((state, aggregation), dim=-1))
            return self.output(state)

    return ResidualEstimator()


def _train(torch, model, config: LearningConfig, training: list, validation: list,
           mean: np.ndarray, std: np.ndarray, link: LinkConfig, seed: int) -> list[dict]:
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    order = np.random.default_rng(seed)
    history = []
    best_loss = float("inf")
    best = None

    def tensors(trials, split_seed):
        for index, trial in enumerate(trials):
            features = torch.from_numpy((trial.features - mean) / std)
            desired = torch.from_numpy(pack_complex((trial.channels - trial.baseline) / trial.scale))
            masks, _ = delivery_masks(trial, config, link, split_seed + index)
            yield features, desired, torch.from_numpy(masks)

    train_tensors = list(tensors(training, seed))
    validation_tensors = list(tensors(validation, seed + len(training)))
    for epoch in range(config.epochs):
        model.train()
        train_loss = []
        for index in order.permutation(len(train_tensors)):
            features, desired, masks = train_tensors[index]
            for batch in np.array_split(order.permutation(len(features)), max(1, len(features) // 24)):
                optimizer.zero_grad()
                loss = (model(features[batch], masks[batch], config.message_bits) - desired[batch]).square().mean()
                loss.backward()
                optimizer.step()
                train_loss.append(loss.item())
        model.eval()
        with torch.no_grad():
            val_loss = float(np.mean([(model(x, masks, config.message_bits) - y).square().mean().item()
                                      for x, y, masks in validation_tensors]))
        if val_loss < best_loss:
            best_loss = val_loss
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
        history.append({"epoch": epoch + 1, "training_loss": float(np.mean(train_loss)),
                        "validation_loss": val_loss})
    model.load_state_dict(best)
    return history


def _evaluate(torch, trial: Trial, models: dict, settings: LearningConfig, link: LinkConfig,
              mean: np.ndarray, std: np.ndarray, seed: int, bits: int) -> list[dict]:
    scenario = trial.scenario
    masks, sent = delivery_masks(trial, settings, link, seed, bits=bits)
    names = ("LS", "Approximate local LMMSE", "Oracle local LMMSE", "Oracle joint LMMSE",
             "One-hop model-based")
    joint = JointLmmse(scenario)
    methods = {
        names[0]: trial.pilots[..., scenario.assignment] / np.sqrt(scenario.pilot_energy),
        names[1]: trial.baseline,
        names[2]: np.stack([scenario.local.estimate(y) for y in trial.pilots]),
        names[3]: np.stack([np.stack([joint.estimate(ap, dict(enumerate(y)))
                                     for ap in range(len(y))]) for y in trial.pilots]),
    }
    # This baseline uses its own raw-pilot payload budget on the same link.
    graph = CooperationGraph.build(np.asarray(scenario.geometry()["ap_xy"]), settings.degree)
    raw_packet_bits = 128 * scenario.config.antennas * scenario.config.pilots + link.protocol_bits
    feasible = link.available and (raw_packet_bits / link.capacity_bps + link.propagation_seconds
                                   + link.processing_seconds + link.jitter_seconds <= scenario.config.block_seconds)
    rng = np.random.default_rng(seed)
    raw_bits = raw_packet_bits * sum(map(len, graph.neighbors)) if feasible else 0
    methods[names[4]] = np.stack([
        np.stack([joint.estimate(ap, {ap: y[ap], **{
            other: y[other] for other in graph.neighbors[ap]
            if feasible and rng.random() >= link.loss_probability
        }}) for ap in range(len(y))]) for y in trial.pilots
    ])
    timings = {}
    for name, model in models.items():
        features = torch.from_numpy((trial.features - mean) / std)
        start = perf_counter()
        with torch.no_grad():
            residual = model(features, torch.from_numpy(masks), bits).numpy()
        timings[name] = (perf_counter() - start) / len(features)
        methods[name] = trial.baseline + unpack_complex(residual) * trial.scale
    rows = []
    for name, estimates in methods.items():
        metrics = CsiMetrics(scenario)
        for estimate, truth in zip(estimates, trial.channels):
            metrics.add(estimate, truth)
        rows.append({
            "estimator": name, "neighbor_bits_per_block": sent if name.startswith("GraphSAGE")
            else (raw_bits if name == names[4] else 0),
            "inference_seconds_per_block": timings.get(name), **metrics.report(),
        })
    return rows


def learning_sweep(spec: dict) -> list[dict]:
    """Train with isolated dataset seeds and test on independent scenarios."""
    try:
        import torch
    except ImportError as error:
        raise ValueError("the learning experiment requires PyTorch in this interpreter") from error
    from dataclasses import asdict

    settings = LearningConfig(**spec.get("training", {}))
    dimensions = (settings.training_topologies, settings.validation_topologies, settings.epochs,
                  settings.hidden, settings.message_width, settings.depth)
    if min(dimensions) < 1 or not 1 <= settings.message_bits <= 16 or settings.learning_rate <= 0:
        raise ValueError("invalid learning schedule, network dimensions or quantisation")
    scenario = ScenarioConfig.from_dict(spec.get("scenario", {
        "deployment": {"layout": "uniform"}, "propagation": {"ap_correlation": .7, "shadow_std_db": 6},
    }))
    link = LinkConfig(**spec.get("link", {}))
    rows = []
    torch.set_num_threads(1)
    for seed in spec.get("seeds", [42]):
        data_seed, model_seed, test_seed = np.random.SeedSequence(seed).spawn(3)
        ntraining = settings.training_topologies
        seeds = list(map(int, data_seed.generate_state(ntraining + settings.validation_topologies)))
        training = [collect_trial(scenario, settings, sub) for sub in seeds[:ntraining]]
        validation = [collect_trial(scenario, settings, sub) for sub in seeds[ntraining:]]
        features = np.concatenate([trial.features.reshape(-1, trial.features.shape[-1]) for trial in training])
        mean = features.mean(axis=0)
        std = np.maximum(features.std(axis=0), 1e-6)
        models, traces = {}, {}
        for name, is_graph in (("Local MLP", False), ("GraphSAGE residual", True)):
            torch.manual_seed(int(model_seed.generate_state(1)[0]))
            model = _model(torch, len(mean), scenario.antennas, settings, is_graph)
            traces[name] = _train(torch, model, settings, training, validation, mean, std, link, seed)
            models[name] = model
        test = int(test_seed.generate_state(1)[0])
        options = spec.get("sweeps", {"pilot_power_dbm": [0, 10, 20], "bits": [2, 6, 32]})
        for axis, values in options.items():
            for value in values:
                bits = value if axis == "bits" else settings.message_bits
                if not isinstance(bits, int) or not (1 <= bits <= 16 or bits == 32):
                    raise ValueError("use 1–16 quantisation bits or 32 for unquantised messages")
                if axis == "access_points":
                    case = replace(scenario, deployment=replace(scenario.deployment, access_points=value))
                elif axis == "pilot_power_dbm":
                    case = replace(scenario, pilot_power_dbm=value)
                elif axis in {"bits", "capacity_bps"}:
                    case = scenario
                else:
                    raise ValueError(f"unknown learning sweep {axis!r}")
                transport = replace(link, capacity_bps=value) if axis == "capacity_bps" else link
                trial = collect_trial(case, settings, test)
                estimates = _evaluate(torch, trial, models, settings, transport, mean, std, test, bits)
                for row in estimates:
                    rows.append({
                        "sweep": axis, "value": value, "seed": seed, "test_topology_seed": test,
                        "training_topology_seeds": seeds[:ntraining], "validation_topology_seeds": seeds[ntraining:],
                        "learning": asdict(settings), "scenario": asdict(case), "torch": torch.__version__,
                        "link": asdict(transport), "test_message_bits": bits,
                        "history": traces.get(row["estimator"]), **row,
                    })
    return rows
