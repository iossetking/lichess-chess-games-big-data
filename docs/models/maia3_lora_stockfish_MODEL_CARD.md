# Model Card — `maia3_lora_stockfish.pt` (Maia-3 + Adaptador LoRA · Stockfish)

## 1. Detalles del modelo
- **Archivo:** `data/models/maia3_lora_stockfish.pt` (0.82 MB, adaptador ligero en Git LFS)
- **Tipo / Arquitectura:** Transformer preentrenado [Maia-3](https://github.com/CSSLab/maia3) (Chessformer) congelado + adaptadores LoRA (`rank=8`, ~100k parámetros) en los bloques MLP y cabeza de jugadas (`src/lichess_pipeline/model/maia3_lora.py`)
- **Entrada / Salida:** Posición FEN + Elo objetivo configurable (2500 por defecto) → distribución legal sobre **4,352 clases** (incluyendo subpromociones)
- **Script de entrenamiento:** `notebooks/03_maia.py`
- **Licencia:** Adaptador bajo MIT; el modelo base `maia3` se rige por **AGPL-3.0**.

## 2. Uso previsto y usos no previstos
- **Uso previsto:** Alinear las representaciones preentrenadas de Maia-3 hacia las mejores jugadas de Stockfish (profundidad ≥ 20) para estudio de táctica, análisis post-partida y comparación de consenso en `app/live_chess_fen.py` (tecla `5`, flecha magenta).
- **Usos no previstos:** Uso durante partidas en vivo con puntuación en plataformas en línea o aplicaciones que violen los términos de juego limpio.

## 3. Datos de entrenamiento y evaluación
- **Fuente:** `evals_clean_sample.parquet` (`lichess_db_eval.jsonl.zst`, CC0 1.0), posiciones deduplicadas por `norm_fen` con profundidad de búsqueda Stockfish ≥ 20.
- **Entrenamiento:** Precisión mixta (`torch.autocast`) en GPU CUDA, conservando los pesos base de Maia-3 congelados.

## 4. Características clave
- Combina la atención global del Transformer Chessformer con la señal objetiva de Stockfish en un adaptador de apenas **0.82 MB**.
- Soporta las 4,352 jugadas UCI completas (incluyendo subpromociones) con 100 % legalidad garantizada.

## 5. Limitaciones, sesgos y mitigaciones
- **Dependencia de red inicial:** Descarga el modelo base de Maia-3 desde Hugging Face si no está en caché local (`data/models/maia3/`).
- **Latencia en CPU:** Superior a `ChessPolicyNet` (CNN 1.22 M) debido a los bloques Transformer, aunque se ejecuta solo cuando el FEN estabilizado cambia.
- **Mitigaciones:** `FenStabilizer` evita inferencias redundantes en cada cuadro de video; se ejecuta únicamente al detectar una posición estable nueva.
