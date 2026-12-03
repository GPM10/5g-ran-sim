from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class SliceDescriptor:
    slice_id: str
    latency_target_ms: float
    bandwidth_mbps: float
    priority: int = 1
    max_users: Optional[int] = None
    reserved_ratio: float = 0.0
    current_throughput_mbps: float = 0.0
    current_latency_ms: float = 0.0
    active_users: int = 0

    def to_dict(self) -> Dict:
        return {
            "slice_id": self.slice_id,
            "latency_target_ms": self.latency_target_ms,
            "bandwidth_mbps": self.bandwidth_mbps,
            "priority": self.priority,
            "max_users": self.max_users,
            "reserved_ratio": self.reserved_ratio,
            "current_throughput_mbps": self.current_throughput_mbps,
            "current_latency_ms": self.current_latency_ms,
            "active_users": self.active_users,
        }


class SliceManager:
    def __init__(self):
        self._slices: Dict[str, SliceDescriptor] = {}

    def upsert_slice(
        self,
        slice_id: str,
        latency_target_ms: float,
        bandwidth_mbps: float,
        priority: int = 1,
        max_users: Optional[int] = None,
        reserved_ratio: float = 0.0,
    ) -> SliceDescriptor:
        desc = self._slices.get(slice_id)
        if desc is None:
            desc = SliceDescriptor(
                slice_id=slice_id,
                latency_target_ms=latency_target_ms,
                bandwidth_mbps=bandwidth_mbps,
                priority=priority,
                max_users=max_users,
                reserved_ratio=reserved_ratio,
            )
        else:
            desc.latency_target_ms = latency_target_ms
            desc.bandwidth_mbps = bandwidth_mbps
            desc.priority = priority
            desc.max_users = max_users
            desc.reserved_ratio = reserved_ratio
        self._slices[slice_id] = desc
        return desc

    def remove_slice(self, slice_id: str) -> bool:
        return self._slices.pop(slice_id, None) is not None

    def list_slices(self) -> List[SliceDescriptor]:
        return list(self._slices.values())

    def record_usage(self, slice_id: str, throughput_mbps: float, latency_ms: float, active_users: int):
        desc = self._slices.get(slice_id)
        if not desc:
            return
        desc.current_throughput_mbps = throughput_mbps
        desc.current_latency_ms = latency_ms
        desc.active_users = active_users

    def policy_view(self) -> Dict[str, Dict]:
        return {
            sid: {
                "priority": desc.priority,
                "latency_target_ms": desc.latency_target_ms,
                "bandwidth_mbps": desc.bandwidth_mbps,
                "max_users": desc.max_users,
                "reserved_ratio": desc.reserved_ratio,
            }
            for sid, desc in self._slices.items()
        }
