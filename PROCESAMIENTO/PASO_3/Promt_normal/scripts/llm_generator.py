"""
scripts/llm_generator.py
=========================
Módulo de generación de texto — configurado para DeepSeek.
DeepSeek usa el mismo formato de API que OpenAI,
por eso se importa la librería openai con base_url de DeepSeek.
"""

import os
import json
import time
import re
from pathlib import Path
from datetime import datetime
from typing import List, Optional
from dataclasses import dataclass, asdict

from scripts.config_loader import PipelineConfig, ModelConfig
from scripts.prompt_reader import LoadedPrompt
from scripts.logger_setup import get_logger


# ============================================================
# Estructura de resultado de generación
# ============================================================

@dataclass
class GenerationResult:
    class_id: int
    class_name: str
    class_label: str
    phq9_item: str
    prompt_text: str
    raw_response: str
    samples: List[str]
    samples_count: int
    model_name: str
    temperature: float
    top_p: float
    seed: Optional[int]
    generated_at: str
    generation_time_sec: float
    api_attempts: int
    success: bool
    error_message: Optional[str]


# ============================================================
# Cliente LLM — DeepSeek
# ============================================================

class LLMClient:
    """
    Cliente para DeepSeek API.
    DeepSeek es compatible con el formato OpenAI,
    solo cambia la base_url y la API key.
    """

    def __init__(self, model_config: ModelConfig):
        self.config = model_config
        self.logger = get_logger()
        self._init_client()

    def _init_client(self):
        provider = self.config.provider.lower()

        if provider == "deepseek":
            try:
                from openai import OpenAI
                api_key = os.getenv("DEEPSEEK_API_KEY")
                if not api_key:
                    raise EnvironmentError(
                        "Variable DEEPSEEK_API_KEY no encontrada.\n"
                        "Agrégala a tu archivo .env:\n"
                        "  DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx"
                    )
                # DeepSeek usa el mismo cliente de OpenAI, solo cambia la URL
                self.client = OpenAI(
                    api_key=api_key,
                    base_url="https://api.deepseek.com",
                )
                self.provider = "deepseek"
                self.logger.info(
                    f"Cliente DeepSeek inicializado. Modelo: {self.config.name}"
                )
            except ImportError:
                raise ImportError(
                    "Instala openai: pip install openai\n"
                    "(DeepSeek usa el mismo cliente que OpenAI)"
                )

        elif provider == "openai":
            try:
                from openai import OpenAI
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise EnvironmentError("OPENAI_API_KEY no encontrada.")
                self.client = OpenAI(api_key=api_key)
                self.provider = "openai"
                self.logger.info(f"Cliente OpenAI inicializado.")
            except ImportError:
                raise ImportError("pip install openai")

        elif provider == "anthropic":
            try:
                import anthropic
                api_key = os.getenv("ANTHROPIC_API_KEY")
                if not api_key:
                    raise EnvironmentError("ANTHROPIC_API_KEY no encontrada.")
                self.client = anthropic.Anthropic(api_key=api_key)
                self.provider = "anthropic"
                self.logger.info(f"Cliente Anthropic inicializado.")
            except ImportError:
                raise ImportError("pip install anthropic")

        else:
            raise ValueError(
                f"Proveedor '{provider}' no soportado.\n"
                f"Opciones válidas: 'deepseek', 'openai', 'anthropic'"
            )

    def generate(self, prompt: str) -> str:
        """Envía el prompt y retorna la respuesta como texto."""
        if self.provider in ("deepseek", "openai"):
            return self._generate_openai_format(prompt)
        elif self.provider == "anthropic":
            return self._generate_anthropic(prompt)

    def _generate_openai_format(self, prompt: str) -> str:
        """Llamada en formato OpenAI (funciona para DeepSeek y OpenAI)."""
        kwargs = {
            "model": self.config.name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.seed is not None:
            kwargs["seed"] = self.config.seed

        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content

    def _generate_anthropic(self, prompt: str) -> str:
        """Llamada a la API de Anthropic (Claude)."""
        response = self.client.messages.create(
            model=self.config.name,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text


# ============================================================
# Generación con reintentos automáticos
# ============================================================

def generate_with_retry(
    client: LLMClient,
    prompt_obj: LoadedPrompt,
    gen_config,
    raw_output_dir: str = "data/raw",
) -> GenerationResult:
    """
    Genera muestras para una clase con reintentos y backoff exponencial.
    """
    logger = get_logger()
    logger.info(f"Generando Clase {prompt_obj.class_id}: '{prompt_obj.class_name}'")

    start_time = time.time()
    last_error = None

    for attempt in range(1, gen_config.max_retries + 1):
        try:
            logger.debug(f"  Intento {attempt}/{gen_config.max_retries}...")
            raw_response = client.generate(prompt_obj.prompt_text)
            elapsed = time.time() - start_time
            samples = parse_samples_from_response(raw_response)

            result = GenerationResult(
                class_id=prompt_obj.class_id,
                class_name=prompt_obj.class_name,
                class_label=prompt_obj.class_label,
                phq9_item=prompt_obj.phq9_item,
                prompt_text=prompt_obj.prompt_text,
                raw_response=raw_response,
                samples=samples,
                samples_count=len(samples),
                model_name=client.config.name,
                temperature=client.config.temperature,
                top_p=client.config.top_p,
                seed=client.config.seed,
                generated_at=datetime.now().isoformat(),
                generation_time_sec=round(elapsed, 2),
                api_attempts=attempt,
                success=True,
                error_message=None,
            )

            logger.info(
                f"  OK Clase {prompt_obj.class_id} — "
                f"{len(samples)} muestras en {elapsed:.1f}s"
            )
            _save_raw_response(result, raw_output_dir)
            return result

        except Exception as e:
            last_error = str(e)
            logger.warning(f"  Intento {attempt} fallido: {last_error}")
            if attempt < gen_config.max_retries:
                wait = gen_config.retry_delay * (2 ** (attempt - 1))
                logger.info(f"  Esperando {wait:.0f}s...")
                time.sleep(wait)

    elapsed = time.time() - start_time
    logger.error(f"  FALLO TOTAL para Clase {prompt_obj.class_id}")

    return GenerationResult(
        class_id=prompt_obj.class_id,
        class_name=prompt_obj.class_name,
        class_label=prompt_obj.class_label,
        phq9_item=prompt_obj.phq9_item,
        prompt_text=prompt_obj.prompt_text,
        raw_response="",
        samples=[],
        samples_count=0,
        model_name=client.config.name,
        temperature=client.config.temperature,
        top_p=client.config.top_p,
        seed=client.config.seed,
        generated_at=datetime.now().isoformat(),
        generation_time_sec=round(elapsed, 2),
        api_attempts=gen_config.max_retries,
        success=False,
        error_message=last_error,
    )


# ============================================================
# Parseo de respuesta
# ============================================================

def parse_samples_from_response(raw_response: str) -> List[str]:
    """Extrae oraciones individuales de la respuesta del modelo."""
    lines = raw_response.strip().split("\n")
    samples = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if re.match(r"^[\d]+[\.\)\-]?\s*$", line):
            continue
        # Quitar numeración si el modelo la incluyó igual
        line = re.sub(r"^[\d]+[\.\)]\s+", "", line)
        line = re.sub(r"^[\-\*\•]\s+", "", line)
        if len(line) < 10:
            continue
        if len(line) > 500:
            line = line[:500]
        samples.append(line)

    return samples


def _save_raw_response(result: GenerationResult, output_dir: str) -> None:
    """Guarda la respuesta cruda en JSON para auditoría."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"raw_clase{result.class_id:02d}_{result.class_name}_{timestamp}.json"
    filepath = output_path / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(asdict(result), f, ensure_ascii=False, indent=2)
    get_logger().debug(f"  Raw guardado: {filepath.name}")
