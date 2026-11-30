# Model Card — `maia3_pro_elite.pt` (Maia-3 23M + LoRA Pro/Elite)

## 1. Detalles del modelo
- **Archivo:** `data/models/maia3_pro_elite.pt` (8.12 MB, adaptador LoRA sobre `maia3-23m`)
- **Arquitectura base:** Transformer preentrenado [Maia-3 23M](https://huggingface.co/UofTCSSLab/Maia3-23M) (`dim_vit=512`, 16 cabezas, Global Attention Bias por casilla, 22.94 M parámetros congelados)
- **Adaptación LoRA:** `rank=32`, `alpha=64.0`, `dropout=0.05` aplicado a **43 capas** (`linear1`, `linear2`, `proj_sq_from`, `proj_sq_to`, `promo_bias_proj`, `sm1`, `sm2`, `sm3`) → **2,121,856** parámetros entrenables (8.47 % del total)
- **Hardware de entrenamiento:** Google Colab **Tesla T4 High-RAM** (15.6 GB VRAM, 8 CPUs, 51 GB RAM), precisión mixta FP16 Tensor Cores, `AdamW` + Warmup + `CosineAnnealingLR`, destilación Multi-PV con *soft-targets*
- **Script de entrenamiento:** `scripts/train_pro_elite_colab.py` (`seed=42`)
- **Entrada / Salida:** Posición FEN + Elo objetivo (`2500.0`) → distribución legal sobre **4,352 clases** (incluyendo subpromociones), 100 % legalidad garantizada por enmascaramiento con `python-chess`
- **Latencia local (CPU):** ~7.6 ms por posición individual (~2.9 ms en lote)
- **Licencia:** Adaptador bajo MIT; el modelo base `maia3` se rige por **AGPL-3.0**.

## 2. Motivación: calidad profesional sobre volumen bruto
Los modelos previos (`approach1_*`, `maia3_lora_*`) se entrenaron con partidas de Lichess `Elo >= 1900` (incluyendo jugadas del perdedor y blunders en Blitz) y evaluaciones de Stockfish con profundidad superficial (`depth >= 20`, incluyendo posiciones ya perdidas). Al jugar contra oponentes de Elo alto, esas señales ruidosas provocaban imprecisiones tácticas.

`maia3_pro_elite.pt` reemplaza el volumen ruidoso por **1,186,669 posiciones estrictamente curadas** de tres fuentes de alta calidad (con deduplicación estricta por `norm_fen` sin fuga):
1. **Stockfish Profundo Multi-PV (`598,206` pos.):** `lichess_db_eval.jsonl.zst` con `depth >= 28`, filtrando posiciones ya perdidas (`-450 <= stm_cp <= +1200` o mate forzado a favor) y usando *soft-targets* Boltzmann (`T=40 cp`, corte a 150 cp) sobre hasta 5 variantes principales (PV).
2. **Puzzles Tácticos de Alto Nivel (`359,986` pos.):** `lichess_db_puzzle.csv.zst` con `Rating >= 1700`, `Popularity >= 75`, `NbPlays >= 100`, extrayendo cada jugada ganadora exacta de la secuencia.
3. **Partidas de Maestros / GM (`237,939` pos.):** Filtradas entre `1,264,818` partidas oficiales recientes de Lichess (`Elo >= 2350` ambos jugadores, sin Bullet, control ≥ 180 s, `Termination == "Normal"`, ≥ 20 plies), **conservando únicamente las jugadas del ganador o de partidas en tablas** (nunca las del perdedor) y omitiendo los primeros 4 plies repetitivos.

## 3. Curva de entrenamiento en Colab (Validación Pro/Elite, `n = 29,790`)
| Época | Train Loss (Soft-Target CE) | Val Loss | Val Top-1 | Val Top-3 |
|---:|---:|---:|---:|---:|
| 0 (base `maia3-23m`) | — | 1.2462 | 58.88 % | 85.24 % |
| 1 | 1.2025 | 1.0899 | 62.72 % | 87.22 % |
| **2 (guardado)** | **1.1194** | **1.0764** | **63.03 %** | **87.50 %** |

## 4. Benchmark independiente Antes vs Después (3,000 posiciones Pro/Elite 100 % disjuntas)
Conjunto de evaluación completamente disjunto del entrenamiento: `1,000` Stockfish (`depth 24–27`) + `1,000` Tácticas (`Rating >= 1850`, `Pop 60–74`) + `1,000` Maestros/GM (`Elo >= 2400`, mes `2026-06`). Reporte completo en [`data/models/maia3_pro_elite_report.json`](../../data/models/maia3_pro_elite_report.json).

| Modelo | Compuesto Top-1 | Compuesto Top-3 | Stockfish Deep | Tácticas (≥1850) | GM/Maestros (≥2400) | Loss |
|---|---:|---:|---:|---:|---:|---:|
| Old: `approach1_scratch.pt` (1.2M) | 39.60 % | 67.97 % | 36.40 % | 36.10 % | 46.30 % | 2.0516 |
| Old: `approach1_lora_ftuning.pt` (1.2M) | 39.40 % | 68.93 % | 38.00 % | 36.40 % | 43.80 % | 1.9466 |
| Old: `approach1_weight_ftuning.pt` (1.2M) | 42.27 % | 71.97 % | 41.20 % | 39.00 % | 46.60 % | 1.8588 |
| Old: `maia3_lora_human.pt` (5M) | 54.47 % | 84.17 % | 47.00 % | 56.50 % | 59.90 % | 1.3626 |
| Old: `maia3_lora_stockfish.pt` (5M) | 55.40 % | 85.30 % | 49.60 % | 60.30 % | 56.30 % | 1.3054 |
| Base: `maia3-23m` (sin ajuste) | 57.60 % | 86.03 % | 50.50 % | 61.60 % | 60.70 % | 1.2645 |
| NEW: `approach1_pro_elite.pt` (11.9M CNN) | 40.17 % | 70.27 % | 34.10 % | 46.40 % | 40.00 % | 1.9209 |
| **NEW: `maia3_pro_elite.pt` (23M Pro)** | **60.17 %** | **87.00 %** | **50.20 %** | **71.40 %** | **58.90 %** | **1.1422** |

- **Salto táctico clave:** **+32.4 pp** sobre `approach1_weight_ftuning.pt`, **+11.1 pp** sobre `maia3_lora_stockfish.pt` y **+9.8 pp** sobre `maia3-23m` base en tácticas de alto nivel (`Rating >= 1850`).

## 5. Integración en Visión por Computadora
- Cargado automáticamente como modelo **#1 (`Maia-Pro`, tecla `1`, flecha verde esmeralda)** en `app/live_chess_fen.py`, con **consenso ponderado** para que los modelos base antiguos no anulen su recomendación.
- Soporta `--pro-only` en `app/live_chess_fen.py` para mostrar únicamente la predicción Pro/Elite con la máxima claridad visual.
- Descubierto automáticamente en `app/04_model_playground.py`.
