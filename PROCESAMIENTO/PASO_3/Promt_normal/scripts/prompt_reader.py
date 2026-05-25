"""
scripts/prompt_reader.py
=========================
Módulo de lectura y gestión de prompts desde archivos .txt.
Mantiene un registro de qué prompts se cargaron y cuándo.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
from dataclasses import dataclass, asdict

from scripts.config_loader import PipelineConfig
from scripts.logger_setup import get_logger


# ============================================================
# Estructura de un Prompt cargado
# ============================================================

@dataclass
class LoadedPrompt:
    class_id: int
    class_name: str
    class_label: str
    phq9_item: str
    prompt_file: str
    prompt_text: str
    loaded_at: str
    char_count: int


# ============================================================
# Funciones de lectura
# ============================================================

def load_all_prompts(
    config: PipelineConfig,
    prompts_dir: str = "prompts",
) -> List[LoadedPrompt]:
    """
    Lee todos los archivos de prompts definidos en la configuración.

    Args:
        config:      Configuración del pipeline.
        prompts_dir: Directorio que contiene los archivos .txt de prompts.

    Returns:
        Lista de LoadedPrompt con el contenido de cada prompt.

    Raises:
        FileNotFoundError: Si algún archivo de prompt no existe.
    """
    logger = get_logger()
    prompts_path = Path(prompts_dir)
    loaded_prompts = []

    logger.info(f"Cargando prompts desde: {prompts_path.resolve()}")

    for cls in config.classes:
        file_path = prompts_path / cls.prompt_file

        if not file_path.exists():
            raise FileNotFoundError(
                f"Archivo de prompt no encontrado:\n"
                f"  Clase: {cls.name}\n"
                f"  Ruta esperada: {file_path.resolve()}\n"
                f"  Verifica que el archivo exista en la carpeta 'prompts/'."
            )

        with open(file_path, "r", encoding="utf-8") as f:
            prompt_text = f.read().strip()

        if not prompt_text:
            raise ValueError(
                f"El archivo de prompt está vacío: {file_path}"
            )

        loaded = LoadedPrompt(
            class_id=cls.id,
            class_name=cls.name,
            class_label=cls.label,
            phq9_item=cls.phq9_item,
            prompt_file=str(file_path),
            prompt_text=prompt_text,
            loaded_at=datetime.now().isoformat(),
            char_count=len(prompt_text),
        )
        loaded_prompts.append(loaded)

        logger.info(
            f"[Clase {cls.id}] '{cls.name}' — {len(prompt_text)} caracteres"
        )

    logger.info(f"Total de prompts cargados: {len(loaded_prompts)}/9")
    return loaded_prompts


def save_prompts_manifest(
    loaded_prompts: List[LoadedPrompt],
    output_dir: str = "data/raw",
    experiment_name: str = "experiment",
) -> str:
    """
    Guarda un manifiesto JSON con los metadatos de todos los prompts cargados.
    Útil para documentar el experimento y garantizar reproducibilidad.

    Returns:
        Ruta del archivo manifiesto guardado.
    """
    logger = get_logger()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_file = output_path / f"prompts_manifest_{timestamp}.json"

    manifest = {
        "experiment": experiment_name,
        "created_at": datetime.now().isoformat(),
        "total_prompts": len(loaded_prompts),
        "prompts": [asdict(p) for p in loaded_prompts],
    }

    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    logger.info(f"Manifiesto de prompts guardado en: {manifest_file}")
    return str(manifest_file)


def display_prompts_summary(loaded_prompts: List[LoadedPrompt]) -> None:
    """Muestra un resumen formateado de los prompts cargados (para Jupyter)."""
    print("\n" + "=" * 65)
    print("  RESUMEN DE PROMPTS CARGADOS")
    print("=" * 65)
    print(f"{'ID':<4} {'Clase':<40} {'Chars':<6}")
    print("-" * 65)
    for p in loaded_prompts:
        print(f"{p.class_id:<4} {p.class_name:<40} {p.char_count:<6}")
    print("=" * 65)
    print(f"  Total: {len(loaded_prompts)} prompts listos para generar\n")
