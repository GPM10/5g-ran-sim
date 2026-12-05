"""Pilot allocation on fixed large-scale link gains."""

import numpy as np


def assign_pilots(gain: np.ndarray, pilots: int, method: str, rng: np.random.Generator) -> np.ndarray:
    """Allocate pilot indices, using every pilot before reuse in the greedy policy."""
    users = gain.shape[1]
    if not isinstance(pilots, int) or pilots < 1:
        raise ValueError("pilot count must be a positive integer")
    if method == "orthogonal":
        if pilots < users:
            raise ValueError("orthogonal assignment needs at least one pilot per UE")
        return np.arange(users)
    if method == "round_robin":
        return np.arange(users) % pilots
    if method == "random":
        return rng.permutation(np.arange(users) % pilots)
    if method != "greedy":
        raise ValueError(f"unknown pilot assignment method {method!r}")
    profiles = gain / gain.sum(axis=0)
    overlap = profiles.T @ profiles
    assignment = np.empty(users, dtype=int)
    for user in range(users):
        if user < pilots:
            assignment[user] = user
        else:
            costs = np.bincount(assignment[:user], weights=overlap[user, :user], minlength=pilots)
            assignment[user] = np.argmin(costs)
    return assignment
