"""
Profiles: parameter values for an industry or a typical network shape, together with where they come from.

A profile is a JSON file. Built-in profiles are in the folder profiles/; any other file can be loaded by its path.

    {
      "description": "...",
      "parameters": {"tau": {"value": 2.4, "source": ["key"], "note": "how the value was derived"}},
      "reference_data": {"name": {"value": 1, "unit": "...", "source": ["key"], "note": "..."}},
      "sources": {"key": {"citation": "...", "url": "..."}},
      "limitations": ["..."]
    }

Only "description" and "parameters" are required. Parameters that are not listed keep the defaults of the model.
"reference_data" are published figures that no parameter sets directly; they are there to compare results with.
"""

import json
from pathlib import Path

from .params import GenerationParams

_FOLDER = Path(__file__).parent / "profiles"
_KEYS = {"description", "parameters", "reference_data", "sources", "limitations"}
_ENTRY_KEYS = {"value", "unit", "source", "note"}


class Profile:
    """
    Parameter values with their sources.

        Profile.available()                 names and descriptions of the built-in profiles
        print(Profile.load("automotive"))   values, sources and limitations
        Profile.load("automotive").params   the GenerationParams
    """

    def __init__(self, name: str, data: dict):
        self.name = name
        _check_keys(name, data, _KEYS)
        for key in ("description", "parameters"):
            if key not in data:
                raise ValueError(f"Profile '{name}' has no \"{key}\".")
        self.description = data["description"]
        self.parameters = data["parameters"]
        self.reference_data = data.get("reference_data", {})
        self.sources = data.get("sources", {})
        self.limitations = data.get("limitations", [])
        for entry_name, entry in [*self.parameters.items(), *self.reference_data.items()]:
            if not isinstance(entry, dict) or "value" not in entry:
                raise ValueError(f"Profile '{name}': '{entry_name}' must be written as {{\"value\": ...}}, optionally with source and note.")
            _check_keys(f"{name}: {entry_name}", entry, _ENTRY_KEYS)
            unknown = set(entry.get("source", [])) - set(self.sources)
            if unknown:
                raise ValueError(f"Profile '{name}': '{entry_name}' refers to {sorted(unknown)}, which is not in \"sources\".")
        self.params = GenerationParams.from_dict({key: entry["value"] for key, entry in self.parameters.items()})

    @staticmethod
    def available() -> dict:
        """Returns the names and descriptions of the built-in profiles."""
        return {path.stem: Profile.load(path.stem).description for path in sorted(_FOLDER.glob("*.json"))}

    @classmethod
    def load(cls, name) -> "Profile":
        """Loads a built-in profile by its name, or a profile file by its path (ending in .json)."""
        path = Path(name) if str(name).endswith(".json") else _FOLDER / f"{name}.json"
        if not path.exists():
            names = ", ".join(sorted(p.stem for p in _FOLDER.glob("*.json")))
            raise ValueError(f"There is no profile '{name}'. Built-in profiles: {names}. Use a path ending in .json for your own.")
        with open(path, encoding="utf-8") as file:
            return cls(path.stem, json.load(file))

    def __str__(self) -> str:
        lines = [f"Profile '{self.name}': {self.description}", "", "Parameters set by this profile:"]
        lines += self._entries(self.parameters)
        lines.append("  All other parameters are the defaults of the model and not specific to this profile.")
        if self.reference_data:
            lines += ["", "Published figures to compare with (not used by the generator):", *self._entries(self.reference_data)]
        if self.limitations:
            lines += ["", "Limitations:", *(f"  - {text}" for text in self.limitations)]
        if self.sources:
            lines += ["", "Sources:", *(f"  [{key}] {s['citation']} {s.get('url', '')}".rstrip() for key, s in self.sources.items())]
        return "\n".join(lines)

    @staticmethod
    def _entries(entries: dict) -> list:
        lines = []
        for name, entry in entries.items():
            source = "[" + ", ".join(entry["source"]) + "]" if entry.get("source") else "(no source)"
            lines.append(f"  {name} = {entry['value']}{' ' + entry['unit'] if entry.get('unit') else ''}  {source}")
            if entry.get("note"):
                lines.append(f"      {entry['note']}")
        return lines


def _check_keys(where: str, data: dict, known: set) -> None:
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Profile '{where}' has unknown entries {sorted(unknown)}; possible are {sorted(known)}.")
