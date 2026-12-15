"""Use the instructor's stamp helper to identify the team on every output."""

import json
from pathlib import Path

from oel_instance import stamp

TEAM_PATH = Path(__file__).resolve().parent.parent / "team.json"


def load_members(team_path=TEAM_PATH):
    with Path(team_path).open(encoding="utf-8-sig") as source:
        data = json.load(source)
    records = data.get("members") if isinstance(data, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError("team.json must contain a nonempty members list.")
    members = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each member must have full_name and cms_id fields.")
        name, cms_id = record.get("full_name"), record.get("cms_id")
        if (not isinstance(name, str) or not name.strip()
                or not isinstance(cms_id, str) or not cms_id.strip()):
            raise ValueError("Each member needs nonempty full_name and cms_id strings.")
        members.append((name.strip(), cms_id.strip()))
    if len({cms_id for _, cms_id in members}) != len(members):
        raise ValueError("Team members must have distinct CMS IDs.")
    return members


def team_stamp(team_path=TEAM_PATH):
    return stamp(load_members(team_path))
