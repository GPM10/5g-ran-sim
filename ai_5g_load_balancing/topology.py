import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from .models import BaseStation, UserEquipment


@dataclass
class BaseStationSpec:
    bs_id: int
    x: float
    y: float
    z: float = 0.0
    height_m: float = 25.0
    tier: str = "macro"
    capacity_mbps: Optional[float] = None
    tx_power_dbm: Optional[float] = None
    bandwidth_mhz: Optional[float] = None
    resource_blocks: Optional[int] = None
    path_loss_model: Optional[str] = None
    path_loss_params: Optional[dict] = None
    carriers: Optional[List[dict]] = field(default=None)
    azimuth_deg: float = 0.0
    tilt_deg: float = 5.0
    beamwidth_deg: float = 65.0


@dataclass
class UserSeed:
    x: float
    y: float
    z: float = 1.5
    traffic_profile: Optional[str] = None
    environment: str = "urban"
    mobility_profile: Optional[str] = None
    trajectory: Optional[List[dict]] = None


@dataclass
class TopologySpec:
    base_stations: Sequence[BaseStationSpec]
    num_users: int = 40
    area_size: int = 100
    user_positions: Optional[Sequence[UserSeed]] = None


def build_reference_network(num_users: int = 40, area_size: int = 100):
    """Default macro+micro topology shared by demos and the RIC/xApp stack."""
    return build_network_from_spec(reference_topology_spec(num_users, area_size))


def reference_topology_spec(num_users: int = 40, area_size: int = 100) -> TopologySpec:
    return TopologySpec(
        base_stations=[
            BaseStationSpec(0, 20, 20, tier="macro"),
            BaseStationSpec(1, 80, 20, tier="macro"),
            BaseStationSpec(2, 50, 80, tier="macro"),
            BaseStationSpec(3, 35, 55, tier="micro"),
            BaseStationSpec(4, 70, 60, tier="micro"),
        ],
        num_users=num_users,
        area_size=area_size,
    )


def topology_user_positions(spec: TopologySpec) -> Sequence[UserSeed]:
    if spec.user_positions:
        return spec.user_positions
    return [
        UserSeed(x=(i * 7) % spec.area_size, y=(i * 13) % spec.area_size)
        for i in range(spec.num_users)
    ]


def build_network_from_spec(spec: TopologySpec):
    base_stations = [
        BaseStation(
            s.bs_id,
            s.x,
            s.y,
            z=s.z,
            tier=s.tier,
            capacity_mbps=s.capacity_mbps,
            tx_power_dbm=s.tx_power_dbm,
            bandwidth_mhz=s.bandwidth_mhz,
            resource_blocks=s.resource_blocks,
            height_m=s.height_m,
            azimuth_deg=s.azimuth_deg,
            tilt_deg=s.tilt_deg,
            beamwidth_deg=s.beamwidth_deg,
            path_loss_model=s.path_loss_model,
            path_loss_params=s.path_loss_params,
            carriers=s.carriers,
        )
        for s in spec.base_stations
    ]

    users = [
        UserEquipment(
            idx,
            x=seed.x,
            y=seed.y,
            z=seed.z,
            traffic_profile=seed.traffic_profile,
            environment=seed.environment,
            mobility_profile=seed.mobility_profile or "pedestrian",
            trajectory=seed.trajectory,
        )
        for idx, seed in enumerate(topology_user_positions(spec))
    ]
    return base_stations, users


def load_topology_spec(path: str | Path) -> TopologySpec:
    data = json.loads(Path(path).read_text())
    bs_specs = [
        BaseStationSpec(**bs_kwargs)
        for bs_kwargs in data.get("base_stations", [])
    ]
    user_positions = None
    if "user_positions" in data:
        user_positions = [UserSeed(**seed) for seed in data["user_positions"]]
    return TopologySpec(
        base_stations=bs_specs,
        num_users=data.get("num_users", 40),
        area_size=data.get("area_size", 100),
        user_positions=user_positions,
    )
