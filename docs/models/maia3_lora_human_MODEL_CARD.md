# Model Card — `maia3_lora_human.pt` (Maia-3 + Adaptador LoRA · Humano)

## 1. Detalles del modelo
- **Archivo:** `data/models/maia3_lora_human.pt` (0.82 MB, adaptador ligero en Git LFS)
- **Tipo / Arquitectura:** Transformer de ajedrez preentrenado [Maia-3](https://github.com/CSSLab/maia3) (Chessformer 5M/23M del CSSLab, Universidad de Toronto) congelado + adaptadores LoRA (`rank=8`) en los bloques MLP y proyecciones de la cabeza de jugadas (`src/lichess_pipeline/model/maia3_lora.py`)
- **Parámetros entrenables:** ~100k parámetros (<1 MB en disco)
- **Entrada / Salida:** Posición FEN + Elo promedio de partida → distribución sobre **4,352 clases** (4,096 `origen → destino` + 256 subpromociones), enmascarada a jugadas legales con `python-chess`
- **Script de entrenamiento:** `notebooks/03_maia.py`
- **Licencia:** Adaptador bajo MIT; el modelo base `maia3` se distribuye bajo licencia **AGPL-3.0**.

## 2. Uso previsto y usos no previstos
- **Uso previsto:** Modelado de jugadas humanas de alto nivel (Elo ≥ 1900) aprovechando representaciones preentrenadas de Maia-3, incluyendo soporte completo de subpromociones, para análisis educativo y comparación en el consenso de 5 modelos.
- **Usos no previstos:** Uso prohibido en partidas clasificatorias en línea o redistribución comercial sin cumplir la licencia AGPL-3.0 de Maia-3.

## 3. Datos de entrenamiento y evaluación
- **Fuente:** `positions_games_sample.parquet` (Lichess `database.lichess.org`, CC0 1.0, Elo ≥ 1900, sin Bullet, partidas normales ≥ 10 plies).
- **Preprocesamiento:** Codificación nativa de Maia-3 condicionada al Elo promedio de cada partida y máscaras de legalidad de 4,352 clases empaquetadas en bits.

## 4. Características clave y evaluación
- Distingue promociones a dama, torre, alfil y caballo (4,352 clases frente a 4,096 de `ChessPolicyNet`).
- Tamaño de checkpoint de solo **0.82 MB** al almacenar únicamente las matrices LoRA y metadatos de configuración.
- Integrado en tiempo real en `app/live_chess_fen.py` (tecla `4`, flecha azul) y en `app/04_model_playground.py`.

## 5. Limitaciones, sesgos y mitigaciones
- **Dependencia externa:** Requiere descargar los pesos base de Maia-3 desde Hugging Face (`data/models/maia3/`) en la primera ejecución.
- **Sesgo de Elo:** Condicionado a partidas humanas de Elo alto; puede sobreestimar la complejidad táctica para principiantes si no se ajusta el Elo de consulta.
- **Mitigaciones:** Congelamiento del backbone para preservar calibración humana de Maia-3; enmascaramiento estricto de legalidad.
