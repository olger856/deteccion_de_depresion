"""
scripts/postprocessor.py
=========================
Módulo de postprocesamiento y construcción del dataset final.
Responsabilidades:
  1. Consolidar resultados de todos los prompts
  2. Eliminar duplicados exactos (y opcionalmente near-duplicates)
  3. Validar número de muestras por clase
  4. Construir el DataFrame final con metadatos
  5. Exportar en JSON y CSV
  6. Generar reporte de validación
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from dataclasses import asdict

from scripts.llm_generator import GenerationResult
from scripts.config_loader import PipelineConfig
from scripts.logger_setup import get_logger


# ============================================================
# Consolidación de resultados
# ============================================================

def consolidate_results(
    results: List[GenerationResult],
) -> pd.DataFrame:
    """
    Convierte la lista de GenerationResult en un DataFrame unificado.
    Cada fila es una muestra individual con sus metadatos de clase.

    Returns:
        DataFrame con columnas: text, class_id, class_name, class_label,
        phq9_item, model_name, temperature, top_p, seed, generated_at
    """
    logger = get_logger()
    rows = []

    for result in results:
        if not result.success or not result.samples:
            logger.warning(
                f"Clase {result.class_id} ({result.class_name}): "
                f"sin muestras válidas. Omitida en el dataset."
            )
            continue

        for sample_text in result.samples:
            rows.append({
                "text":          sample_text,
                "class_id":      result.class_id,
                "class_name":    result.class_name,
                "class_label":   result.class_label,
                "phq9_item":     result.phq9_item,
                "model_name":    result.model_name,
                "temperature":   result.temperature,
                "top_p":         result.top_p,
                "seed":          result.seed,
                "generated_at":  result.generated_at,
                "data_source":   "synthetic_llm",
            })

    df = pd.DataFrame(rows)
    logger.info(
        f"Dataset consolidado: {len(df)} muestras totales "
        f"en {df['class_id'].nunique()} clases"
    )
    return df


# ============================================================
# Limpieza y deduplicación
# ============================================================

def remove_duplicates(
    df: pd.DataFrame,
    config: PipelineConfig,
) -> pd.DataFrame:
    """
    Elimina duplicados según la configuración de validación.

    Paso 1: Duplicados exactos (siempre se eliminan si está activado)
    Paso 2: Duplicados por similaridad semántica (requiere sentence-transformers)

    Returns:
        DataFrame limpio sin duplicados.
    """
    logger = get_logger()
    original_count = len(df)

    # --- Paso 1: Duplicados exactos ---
    if config.validation.remove_exact_duplicates:
        # Normalizar texto: minúsculas y strip
        df["_text_normalized"] = df["text"].str.lower().str.strip()
        df = df.drop_duplicates(subset=["_text_normalized"])
        df = df.drop(columns=["_text_normalized"])
        removed = original_count - len(df)
        logger.info(f"Duplicados exactos eliminados: {removed}")

    # --- Paso 2: Near-duplicates (opcional) ---
    if config.validation.remove_near_duplicates:
        logger.info("Calculando near-duplicates (similarity threshold: "
                    f"{config.validation.near_duplicate_threshold})...")
        try:
            df = _remove_near_duplicates(
                df,
                threshold=config.validation.near_duplicate_threshold,
            )
        except ImportError:
            logger.warning(
                "sentence-transformers no instalado. "
                "Near-duplicate removal omitido. "
                "Instala con: pip install sentence-transformers"
            )

    final_count = len(df)
    logger.info(
        f"Deduplicación completa: {original_count} → {final_count} muestras "
        f"({original_count - final_count} eliminadas)"
    )
    return df.reset_index(drop=True)


def _remove_near_duplicates(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """
    Elimina muestras semánticamente similares usando embeddings.
    Requiere: pip install sentence-transformers
    """
    from sentence_transformers import SentenceTransformer, util
    logger = get_logger()

    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    texts = df["text"].tolist()
    embeddings = model.encode(texts, show_progress_bar=True)

    # Calcular similaridad coseno entre todos los pares
    cosine_matrix = util.cos_sim(embeddings, embeddings).numpy()
    np.fill_diagonal(cosine_matrix, 0)  # Ignorar auto-similaridad

    keep_mask = np.ones(len(texts), dtype=bool)
    for i in range(len(texts)):
        if keep_mask[i]:
            # Marcar como duplicados todos los j > i que sean muy similares a i
            similar_indices = np.where(cosine_matrix[i] > threshold)[0]
            for j in similar_indices:
                if j > i:
                    keep_mask[j] = False

    removed = (~keep_mask).sum()
    logger.info(f"Near-duplicates eliminados: {removed}")
    return df[keep_mask]


# ============================================================
# Validación de muestras por clase
# ============================================================

def validate_dataset(
    df: pd.DataFrame,
    config: PipelineConfig,
) -> Dict:
    """
    Valida el dataset final y genera un reporte completo.

    Comprueba:
    - Número de muestras por clase vs. mínimo requerido
    - Longitud de muestras dentro de los límites configurados
    - Cobertura de todas las clases

    Returns:
        Diccionario con el reporte de validación.
    """
    logger = get_logger()
    report = {
        "validation_timestamp": datetime.now().isoformat(),
        "total_samples": len(df),
        "total_classes": df["class_id"].nunique(),
        "expected_classes": len(config.classes),
        "samples_per_class": {},
        "length_violations": [],
        "missing_classes": [],
        "warnings": [],
        "passed": True,
    }

    expected_class_ids = {cls.id for cls in config.classes}
    found_class_ids = set(df["class_id"].unique())

    # --- Clases faltantes ---
    missing = expected_class_ids - found_class_ids
    if missing:
        report["missing_classes"] = list(missing)
        report["warnings"].append(
            f"Clases sin muestras: {missing}"
        )
        report["passed"] = False

    # --- Muestras por clase ---
    for cls in config.classes:
        cls_df = df[df["class_id"] == cls.id]
        count = len(cls_df)
        ok = count >= config.validation.min_samples_per_class

        report["samples_per_class"][cls.name] = {
            "class_id": cls.id,
            "count": count,
            "min_required": config.validation.min_samples_per_class,
            "status": "✓ OK" if ok else "✗ INSUFICIENTE",
        }

        if not ok:
            report["passed"] = False
            msg = (
                f"Clase {cls.id} ({cls.name}): "
                f"{count} muestras < mínimo requerido "
                f"({config.validation.min_samples_per_class})"
            )
            report["warnings"].append(msg)
            logger.warning(msg)
        else:
            logger.info(f"  ✓ Clase {cls.id}: {count} muestras")

    # --- Validación de longitudes ---
    short_mask = df["text"].str.len() < config.validation.min_sample_length
    long_mask  = df["text"].str.len() > config.validation.max_sample_length

    if short_mask.any():
        report["length_violations"].append(
            f"{short_mask.sum()} muestras demasiado cortas "
            f"(< {config.validation.min_sample_length} chars)"
        )
    if long_mask.any():
        report["length_violations"].append(
            f"{long_mask.sum()} muestras demasiado largas "
            f"(> {config.validation.max_sample_length} chars)"
        )

    # Resumen final
    status = "PASSED ✓" if report["passed"] else "FAILED ✗"
    logger.info(f"\nValidación del dataset: {status}")
    logger.info(f"  Total muestras: {report['total_samples']}")
    logger.info(f"  Clases cubiertas: {report['total_classes']}/{report['expected_classes']}")

    return report


# ============================================================
# Exportación del dataset final
# ============================================================

def export_dataset(
    df: pd.DataFrame,
    validation_report: Dict,
    results: List[GenerationResult],
    config: PipelineConfig,
    output_dir: str = "data/final",
) -> Dict[str, str]:
    """
    Exporta el dataset final en múltiples formatos.

    Genera:
    - dataset_final.csv          → Para modelos de ML/NLP
    - dataset_final.json         → Con metadatos completos
    - metadata_experiment.json   → Metadatos del experimento
    - validation_report.json     → Reporte de validación

    Returns:
        Diccionario con las rutas de los archivos exportados.
    """
    logger = get_logger()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exported_files = {}

    # --- CSV ---
    csv_path = output_path / f"dataset_final_{timestamp}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")  # UTF-8 BOM para Excel
    exported_files["csv"] = str(csv_path)
    logger.info(f"CSV exportado: {csv_path.name}")

    # --- JSON con metadatos ---
    json_path = output_path / f"dataset_final_{timestamp}.json"
    dataset_json = {
        "metadata": {
            "experiment_name": config.experiment["name"],
            "description": config.experiment["description"],
            "author": config.experiment["author"],
            "dataset_version": config.experiment["dataset_version"],
            "created_at": timestamp,
            "model": config.model.name,
            "temperature": config.model.temperature,
            "top_p": config.model.top_p,
            "seed": config.model.seed,
            "total_samples": len(df),
            "classes": len(config.classes),
        },
        "samples_per_class": df.groupby("class_name").size().to_dict(),
        "data": df.to_dict(orient="records"),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, ensure_ascii=False, indent=2)
    exported_files["json"] = str(json_path)
    logger.info(f"JSON exportado: {json_path.name}")

    # --- Metadatos del experimento ---
    meta_path = output_path / f"metadata_experiment_{timestamp}.json"
    metadata = {
        "experiment": dict(config.experiment),
        "model_config": {
            "provider": config.model.provider,
            "name": config.model.name,
            "temperature": config.model.temperature,
            "top_p": config.model.top_p,
            "seed": config.model.seed,
            "max_tokens": config.model.max_tokens,
        },
        "generation_summary": [
            {
                "class_id": r.class_id,
                "class_name": r.class_name,
                "samples_generated": r.samples_count,
                "api_attempts": r.api_attempts,
                "generation_time_sec": r.generation_time_sec,
                "success": r.success,
                "error": r.error_message,
            }
            for r in results
        ],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    exported_files["metadata"] = str(meta_path)

    # --- Reporte de validación ---
    val_path = output_path / f"validation_report_{timestamp}.json"
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(validation_report, f, ensure_ascii=False, indent=2)
    exported_files["validation"] = str(val_path)
    logger.info(f"Reporte de validación guardado: {val_path.name}")

    return exported_files


def print_export_summary(exported_files: Dict[str, str], df: pd.DataFrame) -> None:
    """Muestra un resumen visual de la exportación (para Jupyter)."""
    print("\n" + "=" * 65)
    print("  DATASET EXPORTADO EXITOSAMENTE")
    print("=" * 65)
    print(f"  Total muestras: {len(df):,}")
    print(f"  Clases: {df['class_id'].nunique()}")
    print()
    print("  Distribución por clase:")
    for class_name, count in df.groupby("class_name").size().items():
        bar = "█" * (count // 2)
        print(f"  {class_name:<40} {count:>3}  {bar}")
    print()
    print("  Archivos generados:")
    for fmt, path in exported_files.items():
        print(f"  [{fmt.upper():<12}] {path}")
    print("=" * 65 + "\n")
