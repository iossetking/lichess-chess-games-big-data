# Model Card — `approach1_lora_ftuning.pt` (ChessPolicyNet · LoRA Fine-Tuning)

## 1. Detalles del modelo
- **Archivo:** `data/models/approach1_lora_ftuning.pt` (2.36 MB en `float16`, pesos LoRA fusionados al guardar, Git LFS)
- **Tipo / Arquitectura:** `ChessPolicyNet` con base congelada (`approach1_scratch.pt`) + adaptadores LoRA (`rank=8`, `alpha=16.0`, `dropout=0.05`) inyectados en las convoluciones residuales, proyecciones de la cabeza y sesgo espacial
- **Parámetros entrenados en Etapa 2:** **86,016** (~7.0 % del modelo base)
- **Entrada / Salida:** Tensor canónico `18 × 8 × 8` → Top-k jugadas legales UCI (100 % legales mediante máscara `python-chess`)
- **Script de entrenamiento:** `notebooks/02_model_scratch_and_finetune.py` (`seed=42`)
- **Licencia:** MIT

## 2. Uso previsto y usos no previstos
- **Uso previsto:** Demostrar adaptación eficiente en parámetros (PEFT) hacia evaluaciones de Stockfish con un 93 % menos de parámetros entrenables que Full-Weight FT, e integrarse en el consenso de 5 modelos del asistente educativo.
- **Usos no previstos:** Asistencia en partidas competitivas en tiempo real no permitidas por los términos de servicio de plataformas de ajedrez.

## 3. Datos de entrenamiento y evaluación
- **Base congelada:** `approach1_scratch.pt` (3.86M posiciones humanas Lichess Elo ≥ 1900).
- **Adaptación LoRA:** 10,000,000 posiciones únicas de `lichess_db_eval.jsonl.zst` (Stockfish profundidad ≥ 20), partición 80/20 sin fuga por `norm_fen`.

## 4. Métricas de evaluación (Holdout Test, n = 20,000, `seed=42`)
| Conjunto de prueba | Top-1 Accuracy | Top-3 Accuracy | Cross-Entropy Loss |
|---|---:|---:|---:|
| **Stockfish Test (profundidad ≥ 20)** | **39.23 %** (+2.11 pp vs Scratch) | **67.59 %** | **1.9339** |
| **Human Test (partidas no vistas)** | 42.97 % | 72.42 % | 1.8178 |

- **Eficiencia:** Logra más de la mitad de la ganancia de Full-Weight FT actualizando solo el **7 %** de los parámetros, con latencia de inferencia idéntica tras fusionar los adaptadores.

## 5. Limitaciones, sesgos y mitigaciones
- **Capacidad del rango:** `rank=8` limita la capacidad de reescritura en finales tácticos profundos frente a Full-Weight FT.
- **Mitigaciones:** `dropout=0.05` en adaptadores, fusión sin sobrecarga en inferencia y uso conjunto en el panel de consenso de 5 modelos.
