"""Validate the repository's structured profile data."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_json(relative_path: str) -> dict:
    path = ROOT / relative_path
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def validate() -> None:
    config = load_json("profile/config.json")
    projects = load_json(config["sources"]["projects"])
    skills = load_json(config["sources"]["skills"])

    entries = projects.get("projects")
    if not isinstance(entries, list) or any(not isinstance(item, dict) for item in entries):
        raise ValueError("projects must be a list of objects")
    names = []
    for item in entries:
        name, focus = item.get("name"), item.get("focus")
        if not all(isinstance(value, str) and value.strip() for value in (name, focus)):
            raise ValueError("each project must have a nonblank name and focus")
        names.append(name.strip().casefold())
    if not names:
        raise ValueError("project registry is empty")
    if len(names) != len(set(names)):
        raise ValueError("duplicate project names detected")

    for group, values in skills.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"skill group is empty: {group}")
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError(f"skill group must contain nonblank strings: {group}")
        if len(values) != len({value.strip().casefold() for value in values}):
            raise ValueError(f"duplicate skill detected in: {group}")

    print(f"validated {len(names)} projects and {len(skills)} skill groups")


if __name__ == "__main__":
    validate()
