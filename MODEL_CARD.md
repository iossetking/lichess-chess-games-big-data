# Model Cards — Índice General del Proyecto (`MODEL_CARD.md`)

Este proyecto integra **modelos de visión por computadora** (detección, segmentación y clasificación de piezas de ajedrez) con **modelos de predicción de jugadas legales** (FEN → UCI). Cada modelo cuenta con su propia ficha técnica individual en [`docs/models/`](docs/models/).

## 1. Modelos de Visión por Computadora (Núcleo del Proyecto DL)

| Modelo (`data/models/`) | Arquitectura | Tarea y clases | Métrica principal | Ficha individual |
|---|---|---|---|---|
| **`screen-chess-pieces-seg.pt`** *(principal)* | `YOLO11s-seg` (19.57 MB) | Segmentación 2D multi-estilo (12 clases) | ID: **F1 1.000 / mAP50 1.000 / Dice 0.962** · OOD: **F1 0.998** | [`screen-chess-pieces-seg_MODEL_CARD.md`](docs/models/screen-chess-pieces-seg_MODEL_CARD.md) |
| **`chess-pieces.pt`** | `YOLO11n` (5.26 MB) | Detección física 3D (12 clases) | 42.9 FPS (`imgsz=416` CPU) sobre `dopaul/chess-pieces-merged` | [`chess-pieces_MODEL_CARD.md`](docs/models/chess-pieces_MODEL_CARD.md) |
| **`chess-pieces-seg.pt`** | `YOLO11n-seg` (5.73 MB) | Segmentación ligera (12 clases) | 32.6 FPS (`imgsz=416` CPU), variante compacta | [`chess-pieces-seg_MODEL_CARD.md`](docs/models/chess-pieces-seg_MODEL_CARD.md) |
| **`chess-piece-shapes.pt`** (`v2`) | `YOLO11s` (18.29 MB) | Detección mixta 2D/3D (6 formas) | 2D **mAP50 0.995** · 3D **mAP50 0.966 / Recall 0.969** | [`chess-piece-shapes_MODEL_CARD.md`](docs/models/chess-piece-shapes_MODEL_CARD.md) |
| **`chess-piece-classifier.pt`** (`v2`) | `YOLO11s-cls` (10.53 MB) | Clasificación recortes Etapa 2 (6 formas) | Test real 3D: **Top-1 99.29 % / Top-5 100 %** | [`chess-piece-classifier_MODEL_CARD.md`](docs/models/chess-piece-classifier_MODEL_CARD.md) |

## 2. Modelos de Predicción de Jugadas (Módulo Integrado)

| Modelo (`data/models/`) | Arquitectura | Entrenamiento | Métrica principal (Holdout Test) | Ficha individual |
|---|---|---|---|---|
| **`approach1_scratch.pt`** | `ChessPolicyNet` (1.22M, 2.36 MB) | Desde cero (3.86M pos. humanas) | Human Top-1 **46.79 %** / Top-3 **74.94 %** | [`approach1_scratch_MODEL_CARD.md`](docs/models/approach1_scratch_MODEL_CARD.md) |
| **`approach1_weight_ftuning.pt`** | `ChessPolicyNet` (1.22M, 2.36 MB) | Full FT (10M pos. Stockfish) | Stockfish Top-1 **41.14 %** / Top-3 **69.75 %** | [`approach1_weight_ftuning_MODEL_CARD.md`](docs/models/approach1_weight_ftuning_MODEL_CARD.md) |
| **`maia3_lora_human.pt`** | `Maia-3 5M` + LoRA r=16 (0.82 MB) | Adaptador humano (4,352 clases) | Pro Compuesto Top-1 **54.47 %** / Top-3 **84.17 %** | [`maia3_lora_human_MODEL_CARD.md`](docs/models/maia3_lora_human_MODEL_CARD.md) |
| **`maia3_lora_stockfish.pt`** | `Maia-3 5M` + LoRA r=16 (0.82 MB) | Adaptador Stockfish depth ≥ 20 (4,352 clases) | Pro Compuesto Top-1 **55.40 %** / Tácticas ≥1850 **60.30 %** | [`maia3_lora_stockfish_MODEL_CARD.md`](docs/models/maia3_lora_stockfish_MODEL_CARD.md) |
| **`maia3_pro_elite.pt`** *(principal Pro/Elite)* | `Maia-3 23M` + LoRA r=32 (8.12 MB) | 1.19M pos. curadas Pro/Elite (SF `depth≥28` Multi-PV + Tácticas `≥1700` + GM `≥2350` ganador/tablas) | Pro Compuesto Top-1 **60.17 %** / Top-3 **87.00 %** · Tácticas ≥1850 **71.40 %** | [`maia3_pro_elite_MODEL_CARD.md`](docs/models/maia3_pro_elite_MODEL_CARD.md) |

## 3. Usos previstos, usos no previstos y ética (resumen B7)
- **Usos previstos:** Análisis educativo de ajedrez, digitalización en tiempo real de tableros físicos/2D a notación FEN, comparación académica de arquitecturas de visión y política.
- **Usos no previstos:** Asistencia no autorizada (trampa) en partidas competitivas o clasificatorias en línea o torneos presenciales.
- **Sesgos identificados y mitigaciones:** Desbalance natural 8:1 de peones mitigado con `CLASS_COPY_MULTIPLIER`; 20.1 % de etiquetas rotadas/corruptas en 3D reparadas con `best_rotation()`; procesamiento 100 % local sin recolección de PII; umbral de confianza ajustable en vivo (`+`/`-`).
- **Informe ético completo:** [`docs/informe_etico.pdf`](docs/informe_etico.pdf) ([versión Markdown](docs/informe_etico.md)).
