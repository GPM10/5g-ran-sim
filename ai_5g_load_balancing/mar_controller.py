from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .sdwan_controller import SdwanController


@dataclass
class AgentState:
    region_id: str
    epsilon: float = 0.1
    alpha: float = 0.2
    q_value: float = 0.0


class MarController:
    """
    Simple cooperative contextual bandit over WAN-aware policy contexts.
    Each region has one agent that decides whether to trigger "protection"
    (e.g., prioritize intents, pre-activate redundancy).
    """

    def __init__(self, sdwan_controller: SdwanController):
        self.sdwan = sdwan_controller
        self.agents: Dict[str, AgentState] = {
            region_id: AgentState(region_id=region_id)
            for region_id in self.sdwan.regions.keys()
        }

    def _extract_features(self, context: Dict) -> np.ndarray:
        f1 = list(context.get("f1", {}).values())
        avg_user_queue = np.mean([item.get("user_queue", 0.0) for item in f1]) if f1 else 0.0
        ru_load = np.mean([item.get("load", 0.0) for item in context.get("ru", {}).values()]) if context.get("ru") else 0.0
        core_load = context.get("core", {}).get("upf_load", 0.0)
        wan_edge = context.get("wan", {}).get("edge", {})
        wan_links = context.get("wan", {}).get("links", {})
        wan_latency = np.mean([link.get("latency_ms", 0.0) for link in wan_links.values()]) if wan_links else 0.0
        intents = context.get("intents", {})
        priority_avg = np.mean([intent.get("priority", 1) for intent in intents.values()]) if intents else 1.0
        return np.array([
            avg_user_queue,
            ru_load,
            core_load,
            wan_edge.get("link_utilization", 0.0),
            wan_latency / 50.0,
            priority_avg / 5.0,
        ], dtype=np.float32)

    def step(self):
        for region_id, entry in self.sdwan.regions.items():
            agent = self.agents.setdefault(region_id, AgentState(region_id=region_id))
            context = entry.env.policy_context
            features = self._extract_features(context)
            reward = self._compute_reward(entry)
            action = self._select_action(agent, features)
            self._apply_action(entry, action)
            agent.q_value = (1 - agent.alpha) * agent.q_value + agent.alpha * reward

    def _compute_reward(self, entry) -> float:
        history = entry.env.history
        throughput = history["avg_throughput"][-1] if history["avg_throughput"] else 0.0
        latency = history["avg_latency_ms"][-1] if history["avg_latency_ms"] else 0.0
        return throughput / max(latency, 1e-3)

    def _select_action(self, agent: AgentState, features: np.ndarray) -> int:
        if random.random() < agent.epsilon:
            return random.choice([0, 1])
        # simple threshold on congestion vs. priority
        congestion = features[0] + features[2] + features[3]
        priority = features[5]
        return 1 if (congestion > 1.0 or priority > 0.3) else 0

    def _apply_action(self, entry, action: int):
        if action == 1:
            entry.env.set_intents({
                **entry.env.policy_context.get("intents", {}),
                "__mar_override__": {
                    "latency_target_ms": 50,
                    "bandwidth_mbps": 1000,
                    "priority": 4,
                },
            })
        else:
            intents = entry.env.policy_context.get("intents", {}).copy()
            intents.pop("__mar_override__", None)
            entry.env.set_intents(intents)
