from __future__ import annotations
import yaml
from pathlib import Path
from typing import Dict, List


def load_yaml(path: str | Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


class SubmoduleSpec:
    def __init__(self, domain: str, submodule: str, canonical_kpis: List[str]):
        self.domain = domain
        self.submodule = submodule
        self.canonical_kpis = canonical_kpis

    def __repr__(self):
        return (
            f"SubmoduleSpec(domain={self.domain}, "
            f"submodule={self.submodule}, "
            f"kpis={self.canonical_kpis})"
        )


def load_submodule_library(
    taxonomy_path: str | Path,
    library_path: str | Path
) -> Dict[str, SubmoduleSpec]:

    taxonomy = load_yaml(taxonomy_path)
    library = load_yaml(library_path)

    submodules: Dict[str, SubmoduleSpec] = {}

    for domain, info in taxonomy.get("domains", {}).items():
        for sm in info.get("submodules", []):
            fq_name = f"{domain}.{sm}"

            kpis = library.get("submodules", {}).get(fq_name, {}).get(
                "canonical_kpis", []
            )

            submodules[fq_name] = SubmoduleSpec(
                domain=domain,
                submodule=sm,
                canonical_kpis=kpis
            )

    return submodules
