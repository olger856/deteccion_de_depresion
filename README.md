# Detección de Síntomas de Depresión en Español

Repositorio del paper: *Detección de Síntomas de Depresión en Publicaciones 
en Español mediante un Ensemble de Transformers con Explicabilidad Post-hoc*

## Entorno de Ejecución

| Componente | Versión |
|---|---|
| Python | 3.10 |
| PyTorch | 2.10.0+cu128 |
| CUDA | 12.8 |
| cuDNN | 91002 |
| HuggingFace Transformers | 4.38 |
| Google Colab GPU | NVIDIA Tesla T4 (15GB VRAM) |

## Reproducibilidad
Todos los experimentos usan `seed = 42`. Ver bloque de inicialización 
al inicio de cada notebook.

## Repositorio
- `PROCESAMIENTO/` — notebooks de preprocesamiento y augmentation
- `MEDICION_DE_BACK_TRANSLATION/` — validación semántica LaBSE + BERTScore