# Model Card — `approach1_pro_elite.pt` (ChessPolicyNet 11.9M · Pro/Elite)

## 1. Detalles del modelo
- **Archivo:** `data/models/approach1_pro_elite.pt` (22.7 MB en `float16`, 100 % autocontenido sin dependencias externas)
- **Arquitectura:** Red convolucional residual profunda (`ChessPolicyNet`, **10 bloques residuales `3×3`, 256 canales**, `SpatialMoveHead` factorizada de 4,096 clases)
- **Parámetros:** **11,891,072** (~11.9 M, casi 10× la capacidad de `approach1_scratch.pt`)
- **Hardware de entrenamiento:** Google Colab **Tesla T4 High-RAM**, precisión mixta FP16, `AdamW` + `OneCycleLR` (6 épocas, mejor checkpoint seleccionado automáticamente en época 4 por `val_loss`), destilación Multi-PV *soft-targets*
- **Script de entrenamiento:** `scripts/train_pro_elite_colab.py` (`seed=42`)
- **Entrada / Salida:** Tensor canónico `18 × 8 × 8` → Top-k jugadas legales UCI (100 % legalidad garantizada con `python-chess`)
- **Licencia:** MIT

## 2. Datos de entrenamiento (1,186,617 posiciones curadas Pro/Elite)
Entrenado **desde cero** (sin preentrenamiento previo) sobre el dataset curado sin fuga:
- `598,338` posiciones Stockfish Multi-PV (`depth >= 28`, sin posiciones ya perdidas)
- `299,985` posiciones tácticas de alto nivel (`Rating >= 1700`, `Popularity >= 75`)
- `297,785` jugadas del ganador/tablas de partidas Maestros/GM (`Elo >= 2350`, sin Bullet)

## 3. Curva de entrenamiento en Colab (Validación Pro/Elite, `n = 29,776`)
| Época | Train Loss | Val Loss | Val Top-1 | Val Top-3 |
|---:|---:|---:|---:|---:|
| 1 | — | 2.0460 | 37.43 % | 64.54 % |
| 2 | 2.0174 | 1.9064 | 40.68 % | 68.27 % |
| 3 | 1.8579 | 1.8092 | 43.16 % | 71.19 % |
| **4 (guardado)** | **1.6925** | **1.7563** | **44.83 %** | **72.59 %** |
| 5 | 1.4782 | 1.7697 | 45.71 % | 73.13 % |
| 6 | 1.2555 | 1.8800 | 45.45 % | 72.64 % |

## 4. Benchmark independiente (3,000 posiciones Pro/Elite 100 % disjuntas)
- **Tácticas Pro (≥ 1850):** **46.40 %** (+7.40 pp sobre `approach1_weight_ftuning.pt` y +10.30 pp sobre `approach1_scratch.pt`, pese a entrenarse desde cero con 11× menos posiciones que `Weight-FT`).
- **Compuesto Pro/Elite:** Top-1 **40.17 %** / Top-3 **70.27 %** (`Loss = 1.9209`, 3.4 ms/pos en CPU).
- **Conclusión comparativa:** Para jugar contra rivales de Elo alto, `maia3_pro_elite.pt` (Transformer 23M preentrenado + LoRA Pro/Elite: **60.17 % Top-1 / 71.40 % Tácticas**) supera ampliamente a cualquier CNN entrenada desde cero. `approach1_pro_elite.pt` sirve como alternativa 100 % offline y comparativa de arquitectura en `app/live_chess_fen.py` (`CNN-Pro`, tecla `2`) y `app/04_model_playground.py`.
