# Model Card — `screen-chess-pieces-seg.pt` (YOLO11s-seg · Segmentador Multi-Estilo 2D, 12 Clases)

## 1. Detalles del modelo
- **Archivo:** `data/models/screen-chess-pieces-seg.pt` (19.57 MB, Git LFS)
- **Versión exportada / optimizada:** Exportable a TorchScript (`eval/run_vision_eval.py`, `imgsz=416`: **59.33 ms / 16.86 FPS** en CPU ARM64; **2.07×** más rápido que PyTorch `640px`)
- **Tipo / Arquitectura:** Ultralytics `YOLO11s-seg` (segmentación de instancias: 113 capas fusionadas, 10,071,460 parámetros, 13.9 GFLOPs)
- **Entrada:** Tablero de ajedrez rectificado `800 × 800` RGB/BGR (redimensionado internamente a `imgsz=640` o `416`)
- **Salida:** Cajas delimitadoras, polígonos/máscaras de segmentación por pieza y clase entre **12 clases coloreadas** (`black-bishop`..`black-rook`, `white-bishop`..`white-rook`)
- **Script de entrenamiento:** `scripts/train_screen_chess_yoloseg.py` (`--epochs 15 --imgsz 640 --batch 16 --base-model yolo11s-seg.pt`, `seed=2026`, `patience=12`, `cos_lr=True`, `close_mosaic=5`)
- **Licencia:** MIT

## 2. Uso previsto y usos no previstos
- **Uso previsto:** Modelo principal de visión de `app/live_chess_fen.py --source screen` para segmentar piezas en tableros digitales 2D (Chess.com Neo y Lichess `cburnett` en 8 temas de color), construir un FEN estable y alimentar los modelos educativos de sugerencia de jugadas.
- **Usos no previstos:** Trampa en partidas clasificatorias en línea (Chess.com / Lichess); tampoco es el modelo recomendado para tableros físicos 3D vistos en ángulo lateral (para 3D usar `chess-pieces.pt` o `chess-piece-shapes-v2.pt`).

## 3. Datos de entrenamiento y evaluación
- **Dataset:** `screen-chess-seg` (2,000 tableros sintéticos multi-estilo: `1,600` train / `200` valid / `200` test, semillas independientes `2026+split_index`).
- **Composición:** Sprites Chess.com Neo extraídos sin halo mediante *alpha matting* de doble fondo + sprites Lichess `cburnett` sobre 8 temas de tablero, resaltados de última jugada/jaque, coordenadas y artefactos simulados de cámara/pantalla.

## 4. Métricas cuantitativas verificadas (`eval/vision_eval_metrics.json`)
| Conjunto de evaluación | Tableros / Piezas | Precision | Recall | F1 Macro | mAP@0.5 | mAP@0.5:0.95 | Mask IoU | Mask Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **In-Distribution (`seed=9001`)** | 50 / 1,193 | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.9989** | **0.9261** | **0.9616** |
| **Out-of-Distribution (`seed=9002`, 4 subgrupos)** | 60 / 1,604 | **0.9988** | **0.9975** | **0.9982** | **0.9968** | **0.9960** | **0.9275** | **0.9622** |

- **Subgrupos OOD (`F1`):** `unseen_theme` = 1.0000, `low_light_noise` = 1.0000, `blur_jpeg` = 1.0000, `occlusion_glare` = **0.9923** (4 omisiones y 2 falsos positivos cuando una oclusión sólida cubre parcialmente una pieza).
- **Subgrupos por color (OOD):** Negras F1 = **0.9994**, Blancas F1 = **0.9969** (brecha < 0.003).

## 5. Limitaciones, sesgos y mitigaciones
- **Limitaciones:** Sensible a oclusiones opacas directas (cursores grandes, ventanas superpuestas) o conjuntos de sprites 2D muy estilizados distintos de Neo/`cburnett`.
- **Mitigaciones:** Auto-colocación de la ventana del asistente fuera del tablero (`compute_assistant_window_pos`), suavizado temporal (`PieceLabelSmoother`), retención `--hold-missing 3`, estabilizador `FenStabilizer`, umbral de confianza ajustable en vivo (`+`/`-`) y opción `--imgsz 416` para superar los 16 FPS incluso en CPU.
