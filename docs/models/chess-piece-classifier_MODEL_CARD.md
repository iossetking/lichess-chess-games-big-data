# Model Card — `chess-piece-classifier.pt` (YOLO11s-cls · Clasificador de Recortes Etapa 2)

## 1. Detalles del modelo
- **Archivos:** `data/models/chess-piece-classifier.pt` (alias de `chess-piece-classifier-v2.pt`, 10.53 MB, Git LFS)
- **Tipo / Arquitectura:** Ultralytics `YOLO11s-cls` (clasificador de imágenes de 6 clases: `bishop`, `king`, `knight`, `pawn`, `queen`, `rook`)
- **Entrada:** Recorte cuadrado de una pieza detectada (`imgsz=160 × 160` RGB) con margen de contexto (`crop_piece`)
- **Salida:** Vector de 6 probabilidades fusionado con la predicción del detector mediante `fuse_piece_probabilities(..., classifier_weight=1.25)`
- **Script de entrenamiento:** `scripts/train_piece_classifier.py` (`--epochs 20 --imgsz 160 --batch 64 --device mps`, `seed=42`)
- **Licencia:** MIT

## 2. Uso previsto y usos no previstos
- **Uso previsto:** Etapa 2 opcional para desambiguar confusiones finas de forma en tableros físicos 3D (por ejemplo, `knight` vs `pawn` o `queen` vs `king` cuando la corona/cruz es pequeña en el tablero completo).
- **Usos no previstos:** Clasificación de tableros completos sin un detector previo; uso directo sobre modelos de 12 clases coloreadas (se desactiva automáticamente cuando el detector ya entrega 12 clases).

## 3. Datos y balanceo de clases (`chess-piece-classifier-report.json`)
- **Fuentes de entrenamiento:** Recortes con *jitter* espacial (±10 % preservando la corona superior) extraídos de `mixed-chess-shapes-aligned` (3D + 2D) + dataset Kaggle *Chess Pieces Detection Images* (5 clases, sin reyes).
- **Validación y prueba sin fuga:** Únicamente recortes reales 3D de los splits reservados `valid` y `test` (sin 2D sintético ni Kaggle).
- **Estrategia anti-desbalance:** Como un tablero tiene 8× más peones que reyes/damas y Kaggle carece de reyes, se aplicó `CLASS_COPY_MULTIPLIER` (`king: 3.0`, `queen: 2.2`, `bishop/knight/rook: 1.1`, `pawn: 0.5`) más 20 % de probabilidad de escala de grises:

| Clase | Train (balanceado) | Val (real 3D) | Test (real 3D) |
|---|---:|---:|---:|
| `pawn` | 9,710 | 655 | 172 |
| `king` | 5,730 | 108 | 28 |
| `queen` | 4,700 | 107 | 34 |
| `bishop` | 4,240 | 211 | 67 |
| `knight` | 4,235 | 207 | 66 |
| `rook` | 4,150 | 200 | 54 |
| **Total** | **32,765** | **1,488** | **421** |

## 4. Métricas de evaluación (`chess-piece-classifier-report.json`)
| Split (solo fotos reales 3D) | Top-1 Accuracy | Top-5 Accuracy |
|---|---:|---:|
| **Validación (n = 1,488)** | **99.13 %** | **100.00 %** |
| **Prueba Holdout (n = 421)** | **99.29 %** | **100.00 %** |

## 5. Limitaciones, sesgos y mitigaciones
- **Limitaciones:** Depende de la calidad de la caja de la Etapa 1 (si el detector recorta la corona del rey, puede confundirlo con dama).
- **Mitigaciones:** Aumento de *jitter* asimétrico vertical (0.75× en eje Y) para conservar coronas/cruces, soporte opcional de Test-Time Augmentation horizontal (`--classifier-tta`) y fusión ponderada (`--classifier-weight 1.25`).
