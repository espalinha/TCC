"""Leitura e validação das evidências, sem dependências de visão ou malhas."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from errors import PipelineError


@dataclass(frozen=True)
class Evidence:
    photo: Path
    condition: Path
    weights: Path
    metadata: Path


def load_evidence(filename: str) -> Dict[str, Evidence]:
    path = Path(filename)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data or set(data) - {"upper", "lower"}:
            raise ValueError("informe upper e/ou lower")
        result = {}
        for arch, fields in data.items():
            if not isinstance(fields, dict) or set(fields) != {"foto", "condicao", "pesos", "metadados"}:
                raise ValueError("cada arcada exige foto, condicao, pesos e metadados")
            paths = {}
            for key, value in fields.items():
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("caminho inválido: " + key)
                paths[key] = (path.parent / value).resolve()
            for key in ("foto", "condicao", "pesos"):
                if not paths[key].is_file():
                    raise ValueError("arquivo não encontrado: " + str(paths[key]))
            if not (paths["metadados"] / "cond.pkl").is_file():
                raise ValueError("metadados deve conter cond.pkl")
            result[arch] = Evidence(paths["foto"], paths["condicao"], paths["pesos"], paths["metadados"])
        return result
    except (OSError, ValueError, TypeError) as exc:
        raise PipelineError("Manifesto do pós-processamento inválido: {}".format(exc)) from exc
