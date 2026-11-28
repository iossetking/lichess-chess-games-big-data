# Model Card — `approach1_weight_ftuning.pt` (ChessPolicyNet · Full-Weight Fine-Tuning)

## 1. Detalles del modelo
- **Archivo:** `data/models/approach1_weight_ftuning.pt` (2.36 MB en `float16`, Git LFS)
- **Tipo / Arquitectura:** `ChessPolicyNet` (4 bloques residuales, 128 canales, cabeza espacial factorizada `SpatialMoveHead`) inicializada desde `approach1_scratch.pt`
- **Parámetros entrenados en Etapa 2:** 1,224,448 (100 % de los pesos, `lr = 1e-4`, `CosineAnnealingLR`, 5 épocas)
- **Entrada / Salida:** Tensor canónico `18 × 8 × 8` → Top-k jugadas legales UCI (4,096 clases enmascaradas con `python-chess`)
- **Script de entrenamiento:** `notebooks/02_model_scratch_and_finetune.py` (`seed=42`)
- **Licencia:** MIT

## 2. Uso previsto y usos no previstos
- **Uso previsto:** Predicción de jugadas objetivamente más fuertes (alineadas a Stockfish) en entornos educativos, análisis post-partida y comparación de estrategias de ajuste fino (Full FT vs LoRA).
- **Usos no previstos:** Uso durante partidas en vivo con puntuación en plataformas en línea o torneos oficiales.

## 3. Datos de entrenamiento y evaluación
- **Etapa 1 (preentrenamiento):** 3,855,929 posiciones humanas de Lichess (Elo ≥ 1900).
- **Etapa 2 (ajuste fino completo):** **10,000,000 posiciones únicas** de `lichess_db_eval.jsonl.zst` (CC0 1.0) evaluadas por Stockfish con profundidad ≥ 20, deduplicadas por `norm_fen` (4 campos).
- **Partición:** 80 % desarrollo / 20 % prueba intacta (`2,000,000` posiciones Stockfish).

## 4. Métricas de evaluación (Holdout Test, n = 20,000, `seed=42`)
| Conjunto de prueba | Top-1 Accuracy | Top-3 Accuracy | Cross-Entropy Loss |
|---|---:|---:|---:|
| **Stockfish Test (profundidad ≥ 20)** | **41.14 %** (+4.02 pp vs Scratch) | **69.75 %** | **1.8540** |
| **Human Test (partidas no vistas)** | 43.67 % | 72.89 % | 1.7957 |

- **Top-3 en posición inicial:** `d2d4` (41.8 %), `e2e4` (40.0 %), `g1f3` (10.8 %).

## 5. Limitaciones, sesgos y mitigaciones
- **Olvido catastrófico moderado:** Actualizar el 100 % de los pesos hacia Stockfish reduce la exactitud humana de 46.79 % a 43.67 % (-3.12 pp).
- **Limitaciones técnicas:** Subpromociones mapeadas por defecto a dama; sin búsqueda alfa-beta/MCTS.
- **Mitigaciones:** Tasa de aprendizaje reducida (`1e-4`, 10× menor que en Etapa 1), selección del mejor checkpoint por `val_loss` y coexistencia con `approach1_lora_ftuning.pt` para conservar conocimiento base.
