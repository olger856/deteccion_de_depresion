"""
scripts/logger_setup.py
========================
Configuración del sistema de logging para el pipeline.
Escribe logs simultáneamente a consola (con colores) y a archivo .log.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


def setup_logger(
    name: str = "phq9_pipeline",
    log_dir: str = "logs",
    level: int = logging.INFO,
    use_color: bool = True,
) -> logging.Logger:
    """
    Crea y configura un logger con handlers de consola y archivo.

    Args:
        name:       Nombre del logger.
        log_dir:    Directorio donde se guardarán los archivos .log.
        level:      Nivel mínimo de logging (INFO, DEBUG, WARNING, ERROR).
        use_color:  Si es True, intenta usar colores en consola (colorlog).

    Returns:
        logging.Logger: Logger configurado y listo para usar.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Evitar duplicar handlers si la función se llama varias veces
    if logger.handlers:
        return logger

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"pipeline_{timestamp}.log"
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # --- Formato detallado para archivo ---
    file_fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(funcName)-25s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)   # Archivo captura TODO
    file_handler.setFormatter(file_fmt)
    logger.addHandler(file_handler)

    # --- Formato de consola (con o sin colores) ---
    try:
        if use_color:
            import colorlog
            console_fmt = colorlog.ColoredFormatter(
                fmt="%(log_color)s%(levelname)-8s%(reset)s | %(cyan)s%(funcName)-20s%(reset)s | %(message)s",
                log_colors={
                    "DEBUG":    "white",
                    "INFO":     "green",
                    "WARNING":  "yellow",
                    "ERROR":    "red",
                    "CRITICAL": "bold_red",
                },
            )
        else:
            raise ImportError
    except ImportError:
        console_fmt = logging.Formatter(
            fmt="%(levelname)-8s | %(funcName)-20s | %(message)s"
        )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)  # Consola: solo INFO+
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)

    logger.info(f"Logger inicializado. Log guardado en: {log_file}")
    return logger


def get_logger(name: str = "phq9_pipeline") -> logging.Logger:
    """Recupera un logger ya configurado por su nombre."""
    return logging.getLogger(name)
