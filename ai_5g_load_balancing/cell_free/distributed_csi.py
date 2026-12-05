"""Cooperative Gaussian conditioning on pilots received through graph edges."""

from dataclasses import asdict, dataclass, replace
from time import perf_counter

import numpy as np

from .fronthaul import Link, LinkConfig, Quantization
from .scenarios import CsiMetrics, Scenario, ScenarioConfig


@dataclass(frozen=True)
class CooperationGraph:
    neighbors: tuple[tuple[int, ...], ...]
    distance_m: np.ndarray

    @classmethod
    def build(cls, ap_xy: np.ndarray, degree: int) -> "CooperationGraph":
        if not isinstance(degree, int) or degree < 0:
            raise ValueError("graph degree must be a nonnegative integer")
        n = len(ap_xy)
        distance = np.linalg.norm(ap_xy[:, None] - ap_xy, axis=-1)
        adjacent = np.zeros((n, n), dtype=bool)
        ranking = distance.copy()
        np.fill_diagonal(ranking, np.inf)
        np.put_along_axis(adjacent, np.argsort(ranking, axis=1, kind="stable")[:, :min(degree, n - 1)],
                          True, axis=1)
        adjacent |= adjacent.T
        return cls(tuple(tuple(np.flatnonzero(row)) for row in adjacent), distance)


class JointLmmse:
    """Estimate a target AP from a subset of explicitly available observations.

    Array covariance is common to all APs and UEs. Rotation to its eigenbasis
    leaves small, independent systems over the observed APs for each pilot.
    """

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.values, self.vectors = np.linalg.eigh(scenario.channel.array_correlation)
        self.pilot_groups = tuple(np.flatnonzero(scenario.assignment == p)
                                  for p in range(scenario.config.pilots))
        self.cache: dict = {}

    def weights(self, target: int, sources: tuple[int, ...],
                ages: tuple[int, ...], rho: float) -> tuple[np.ndarray, ...]:
        key = (target, sources, ages, rho)
        if key in self.cache:
            return self.cache[key]
        scenario = self.scenario
        model = scenario.channel
        s = np.asarray(sources)
        age_array = np.asarray(ages)
        temporal = rho ** abs(age_array[:, None] - age_array)
        cross = model.ap_correlation[target, s] * rho ** age_array
        within = model.ap_correlation[np.ix_(s, s)] * temporal
        eye = scenario.noise * np.eye(len(s))
        result = []
        for users in self.pilot_groups:
            gains = np.sqrt(model.scatter[np.ix_(s, users)])
            cov = within * (gains @ gains.T)
            cross_cov = cross[:, None] * gains * np.sqrt(model.scatter[target, users])
            system = scenario.pilot_energy * self.values[:, None, None] * cov + eye
            rhs = np.sqrt(scenario.pilot_energy) * self.values[:, None, None] * cross_cov
            result.append(np.linalg.solve(system, rhs))
        # Limit the cache for long asynchronous traces with many age patterns.
        if len(self.cache) >= 4096:
            self.cache.clear()
        self.cache[key] = tuple(result)
        return self.cache[key]

    def estimate(self, target: int, available: dict[int, np.ndarray],
                 age_by_source: dict[int, int] | None = None, rho: float = 1) -> np.ndarray:
        model = self.scenario.channel
        if not available:
            return model.mean[target].copy()
        sources = tuple(sorted(available))
        ages = tuple(age_by_source[source] for source in sources) if age_by_source is not None else (0,) * len(sources)
        weights = self.weights(target, sources, ages, rho)
        observations = np.stack([available[source] for source in sources])
        for pilot, users in enumerate(self.pilot_groups):
            observations[..., pilot] -= np.sqrt(self.scenario.pilot_energy) * model.mean[
                np.asarray(sources)[:, None], :, users[None, :]
            ].sum(axis=1)
        rotated = np.einsum("mn,smp->nsp", self.vectors.conj(), observations)
        result = model.mean[target].copy()
        for pilot, users in enumerate(self.pilot_groups):
            result[:, users] += self.vectors @ np.einsum("msu,ms->mu", weights[pilot], rotated[..., pilot])
        return result


def graph_links(graph: CooperationGraph, config: LinkConfig, seed: int) -> dict[tuple[int, int], Link]:
    """Create separate directed digital channels on the available graph edges."""
    edges = [(source, int(dest)) for source, neighbors in enumerate(graph.neighbors) for dest in neighbors]
    rngs = np.random.SeedSequence(seed).spawn(len(edges))
    return {edge: Link(*edge, config, np.random.default_rng(rng)) for edge, rng in zip(edges, rngs)}


def run_cooperation(scenario: Scenario, rounds: int, degree: int, link: LinkConfig,
                    quantization: Quantization | None, seed: int,
                    data_link: LinkConfig | None = None, *, include_central: bool = True) -> list[dict]:
    """Flood distinct pilot packets over permitted links and condition locally."""
    if not isinstance(rounds, int) or rounds < 0:
        raise ValueError("message rounds must be a nonnegative integer")
    graph = CooperationGraph.build(np.asarray(scenario.geometry()["ap_xy"]), degree)
    links = graph_links(graph, link, seed)
    joint = JointLmmse(scenario)
    aps = scenario.mask.shape[0]
    data_config = data_link if data_link is not None else LinkConfig()
    data_rngs = np.random.SeedSequence([seed, 4]).spawn(aps)
    data_links = [Link(ap, -1, data_config, np.random.default_rng(data_rngs[ap])) for ap in range(aps)]
    data_bits = 2 * 12 * (scenario.config.coherence_symbols - scenario.config.pilots)
    association_counts = scenario.mask.sum(axis=1)
    data_available = np.ones(aps, dtype=bool)
    names = ["Local LS", "Local LMMSE"]
    if include_central:
        names.append("Central LMMSE")
    names.append("Perfect CSI")
    stats = {name: CsiMetrics(scenario) for name in names}
    incremental = [CsiMetrics(scenario) for _ in range(rounds)]
    residuals = np.zeros(rounds)
    transmitted = np.zeros(rounds, dtype=np.int64)
    messages = np.zeros(rounds, dtype=np.int64)
    attempted = np.zeros(rounds, dtype=np.int64)
    started = perf_counter()
    for block, (channel, pilots) in enumerate(scenario.trace()):
        # Combined outputs have their own processor-facing links and one block
        # of reservation. Reusing the same delivery draw pairs all round counts.
        generated = block * scenario.config.block_seconds
        for ap, count in enumerate(association_counts):
            if count:
                msg = data_links[ap].send(int(count) * data_bits, generated)
                data_available[ap] = msg.usable_at(generated + scenario.config.block_seconds)
        local = scenario.local.estimate(pilots)
        estimates = [pilots[..., scenario.assignment] / np.sqrt(scenario.pilot_energy), local]
        if include_central:
            full = dict(enumerate(pilots))
            estimates.append(np.stack([joint.estimate(ap, full) for ap in range(aps)]))
        estimates.append(channel)
        for name, estimate in zip(names, estimates):
            stats[name].add(estimate, channel)
        observed = [{ap: pilots[ap]} for ap in range(aps)]
        packets = [{ap: quantization.encode(pilots[ap])} for ap in range(aps)] if quantization else None
        offered = set()
        last = local
        for step in range(rounds):
            interval = scenario.config.block_seconds / rounds
            now = block * scenario.config.block_seconds + step * interval
            incoming = [dict() for _ in range(aps)]
            relayed = [dict() for _ in range(aps)]
            for (source, dest), transport in links.items():
                for origin, samples in observed[source].items():
                    token = (source, dest, origin)
                    if origin in observed[dest] or token in offered:
                        continue
                    offered.add(token)
                    packet = None if packets is None else packets[source][origin]
                    # Preserve the originating packet on multi-hop relay. Include
                    # a 32-bit origin identifier alongside link protocol overhead.
                    bits = (samples.size * 128 if packet is None else packet.bit_count) + 32
                    before = transport.transmitted_bits
                    msg = transport.send(bits, now)
                    transmitted[step] += transport.transmitted_bits - before
                    attempted[step] += 1
                    if msg.usable_at(now + interval):
                        messages[step] += 1
                        incoming[dest][origin] = samples if packet is None else packet.decode()
                        if packet is not None:
                            relayed[dest][origin] = packet
            for available, received in zip(observed, incoming):
                available.update(received)
            if packets is not None:
                for stored, received in zip(packets, relayed):
                    stored.update(received)
            estimate = np.stack([joint.estimate(ap, observed[ap]) for ap in range(aps)])
            incremental[step].add(estimate * data_available[:, None, None], channel)
            residuals[step] += float(np.sum(abs(estimate - last) ** 2))
            last = estimate
    nominal_data_bits = int(scenario.mask.sum()) * data_bits
    data_committed = sum(link.transmitted_bits for link in data_links) / scenario.config.blocks
    time = perf_counter() - started
    rows = [{"estimator": name, "rounds": 0, "neighbor_bits_per_block": 0,
             "delivered_neighbor_messages_per_block": 0, "attempted_neighbor_messages_per_block": 0,
             "combined_data_bits_per_block": nominal_data_bits if name.startswith("Local") else None,
             "residual": None, "experiment_runtime_seconds": time, **metric.report()}
            for name, metric in stats.items()]
    denom = scenario.config.blocks * scenario.channel.gain.sum() * scenario.config.antennas
    for step, metric in enumerate(incremental):
        report = metric.report()
        rows.append({
            "estimator": "Distributed LMMSE", "rounds": step + 1,
            "neighbor_bits_per_block": float(transmitted[:step + 1].sum() / scenario.config.blocks),
            "delivered_neighbor_messages_per_block": float(messages[step] / scenario.config.blocks),
            "attempted_neighbor_messages_per_block": float(attempted[step] / scenario.config.blocks),
            "combined_data_bits_per_block": data_committed,
            "total_fronthaul_bits_per_block": data_committed + float(
                transmitted[:step + 1].sum() / scenario.config.blocks
            ),
            "paired_nmse_vs_local": report["nmse"] - rows[1]["nmse"],
            "residual": float(residuals[step] / denom),
            "experiment_runtime_seconds": time,
            **report,
        })
    return rows


def distributed_sweep(spec: dict) -> list[dict]:
    """Compare local, joint, and limited-neighbor conditioning."""
    config = ScenarioConfig.from_dict(spec.get("scenario", {"propagation": {"ap_correlation": .6}}))
    link = LinkConfig(**spec.get("link", {}))
    data_link = LinkConfig(**spec.get("data_link", {}))
    settings = spec.get("quantization")
    quant = Quantization(**settings) if settings is not None else None
    rows = []
    for axis, values in spec.get("sweeps", {"rounds": [spec.get("rounds", 3)]}).items():
        for value in values:
            if axis in {"access_points", "users"}:
                case = replace(config, deployment=replace(config.deployment, **{axis: value}))
            elif axis in {"ap_correlation", "antenna_correlation"}:
                case = replace(config, propagation=replace(config.propagation, **{axis: value}))
            elif axis == "antennas":
                case = replace(config, antennas=value)
            elif axis in {"rounds", "bits"}:
                case = config
            else:
                raise ValueError(f"unknown distributed sweep {axis!r}")
            resolution = (Quantization(value) if value else None) if axis == "bits" else quant
            for seed in spec.get("seeds", [42]):
                scenario = case.build(seed)
                rounds = value if axis == "rounds" else spec.get("rounds", 3)
                degree = spec.get("degree", 2)
                inputs = run_cooperation(scenario, rounds, degree, link, resolution, seed, data_link)
                if axis != "rounds":
                    inputs = inputs[:4] + inputs[-1:] if rounds else inputs
                rows.extend({"sweep": axis, "value": row["rounds"] if axis == "rounds" else value,
                             "seed": seed, "scenario": asdict(case), "graph_degree": degree,
                             "link": asdict(link), "data_link": asdict(data_link),
                             "quantization": asdict(resolution) if resolution else None,
                             **row} for row in inputs)
    return rows
