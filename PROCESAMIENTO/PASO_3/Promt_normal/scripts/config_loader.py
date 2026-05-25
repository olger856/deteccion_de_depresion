"""
scripts/config_loader.py
========================
Módulo de carga y validación de configuración.
Lee pipeline_config.yaml y expone un objeto de configuración
accesible en todo el pipeline.
"""

import yaml
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional


# ============================================================
# Data Classes para tipado fuerte de la configuración
# ============================================================

@dataclass
class ModelConfig:
    provider: str
    name: str
    temperature: float
    top_p: float
    max_tokens: int
    seed: Optional[int]


@dataclass
class GenerationConfig:
    samples_per_class: int
    max_retries: int
    retry_delay: float
    api_delay: float


@dataclass
class ClassConfig:
    id: int
    name: str
    label: str
    prompt_file: str
    phq9_item: str


@dataclass
class ValidationConfig:
    min_samples_per_class: int
    min_sample_length: int
    max_sample_length: int
    remove_exact_duplicates: bool
    remove_near_duplicates: bool
    near_duplicate_threshold: float


@dataclass
class PipelineConfig:
    model: ModelConfig
    generation: GenerationConfig
    classes: List[ClassConfig]
    validation: ValidationConfig
    paths: dict
    experiment: dict


# ============================================================
# Función principal de carga
# ============================================================

def load_config(config_path: str = "config/pipeline_config.yaml") -> PipelineConfig:
    """
    Carga y parsea el archivo YAML de configuración.

    Args:
        config_path: Ruta al archivo YAML (relativa o absoluta).

    Returns:
        PipelineConfig: Objeto de configuración completamente tipado.

    Raises:
        FileNotFoundError: Si no se encuentra el archivo de configuración.
        ValueError: Si la configuración es inválida.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Archivo de configuración no encontrado: {config_path}\n"
            f"Asegúrate de ejecutar el notebook desde la raíz del proyecto."
        )

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    # --- Parsear secciones ---
    model = ModelConfig(**raw["model"])
    generation = GenerationConfig(**raw["generation"])
    classes = [ClassConfig(**c) for c in raw["classes"]]
    validation = ValidationConfig(**raw["validation"])

    config = PipelineConfig(
        model=model,
        generation=generation,
        classes=classes,
        validation=validation,
        paths=raw["paths"],
        experiment=raw["experiment"],
    )

    _validate_config(config)
    return config


def _validate_config(config: PipelineConfig) -> None:
    """Validaciones básicas de coherencia de configuración."""
    assert 0.0 <= config.model.temperature <= 1.0, \
        "temperature debe estar entre 0.0 y 1.0"
    assert 0.0 < config.model.top_p <= 1.0, \
        "top_p debe estar entre 0.0 y 1.0"
    assert config.generation.samples_per_class > 0, \
        "samples_per_class debe ser positivo"
    assert len(config.classes) == 9, \
        f"Se esperan 9 clases PHQ-9, se encontraron {len(config.classes)}"


def setup_directories(config: PipelineConfig, base_dir: str = ".") -> dict:
    """
    Crea las carpetas del proyecto si no existen.

    Returns:
        dict: Rutas absolutas de cada directorio.
    """
    base = Path(base_dir)
    dirs = {}
    for key, rel_path in config.paths.items():
        abs_path = base / rel_path
        abs_path.mkdir(parents=True, exist_ok=True)
        dirs[key] = abs_path
    return dirs


if __name__ == "__main__":
    # Test rápido
    cfg = load_config()
    print(f"Modelo: {cfg.model.name}")
    print(f"Clases: {len(cfg.classes)}")
    print(f"Muestras por clase: {cfg.generation.samples_per_class}")
