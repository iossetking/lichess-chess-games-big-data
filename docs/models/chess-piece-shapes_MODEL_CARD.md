# Model Card — `chess-piece-shapes.pt` / `chess-piece-shapes-v2.pt` (YOLO11s · Detector Mixto 2D/3D de 6 Formas)

## 1. Detalles del modelo
- **Archivos:** `data/models/chess-piece-shapes.pt` (alias de `chess-piece-shapes-v2.pt`, 18.29 MB, Git LFS); versión anterior `chess-piece-shapes-v1.pt` (5.23 MB, `YOLO11n`)
- **Tipo / Arquitectura:** Ultralytics `YOLO11s` (detección de objetos, 6 clases agnósticas al color: `bishop`, `king`, `knight`, `pawn`, `queen`, `rook`)
- **Entrada:** Imagen de tablero 2D o 3D (`imgsz=640`, escala máxima 1280 px)
- **Salida:** Cajas delimitadoras + forma de pieza (diseñado para operar solo o en arquitectura de 2 etapas junto con `chess-piece-classifier.pt`)
- **Script de entrenamiento:** `scripts/train_piece_shapes_v2.py` (`--epochs 80 --imgsz 640 --batch 16 --device mps`, `cls=1.0`, `seed=42`, tiempo de entrenamiento: 49.04 min en Apple Silicon MPS)
- **Licencia:** MIT

## 2. Uso previsto y usos no previstos
- **Uso previsto:** Detección robusta de siluetas de piezas independiente del color (útil cuando piezas de colores inusuales o madera oscura confunden el color, o como Etapa 1 antes del clasificador de recortes `chess-piece-classifier.pt`).
- **Usos no previstos:** Generación directa de FEN completo sin etapa adicional de determinación de color (el FEN exige distinguir piezas blancas y negras).

## 3. Datos y limpieza aplicada (`chess-piece-shapes-v2-report.json`)
- **Fuentes combinadas:** `dopaul/chess-pieces-merged` (3D) + `screen-chess-seg` (2D), deduplicadas con hash SHA-256 (`0` duplicados exactos).
- **Fuente excluida:** `chess-pieces-roboflow` (descartada tras auditoría porque sus archivos de etiquetas locales estaban vacíos pese a contener piezas visibles).
- **Reparación automática de orientación:** Se detectaron y corrigieron **64 imágenes rotadas 90°** (`47` CCW, `17` CW) y se descartaron **9 imágenes con etiquetas irrecuperables** (alineación IoU < 0.5).
- **Particiones finales:** Train = 523 (273 3D + 250 2D), Valid = 111 (61 3D + 50 2D), Test = 70 (20 3D + 50 2D).

## 4. Métricas de evaluación (comparación v1 YOLO11n vs v2 YOLO11s)
| Modelo | Dominio | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Latencia mediana (MPS) |
|---|---|---:|---:|---:|---:|---:|
| `v1` (`YOLO11n`, `512px`, sin reparar orientación) | 2D | 0.9995 | 1.0000 | 0.9950 | 0.9941 | 7.42 ms |
| `v1` (`YOLO11n`, `512px`, sin reparar orientación) | 3D | 0.9145 | 0.6391 | 0.7253 | 0.5446 | 7.42 ms |
| **`v2` (`YOLO11s`, `640px`, etiquetas reparadas)** | **2D** | **0.9996** | **1.0000** | **0.9950** | **0.9950** | **43.83 ms** |
| **`v2` (`YOLO11s`, `640px`, etiquetas reparadas)** | **3D** | **0.9215** | **0.9691** | **0.9665** | **0.7550** | **43.83 ms** |

- **Evidencia experimental clave:** Reparar las 64 etiquetas rotadas + escalar de `YOLO11n (512)` a `YOLO11s (640)` disparó el recall 3D de **63.9 % → 96.9 % (+33.0 pp)** y el mAP@0.5 3D de **0.725 → 0.966 (+24.1 pp)**, manteniendo ~22.8 FPS en MPS (43.8 ms mediana, 45.8 ms p95).

## 5. Limitaciones, sesgos y mitigaciones
- **Limitaciones:** No predice el color de la pieza (6 clases); el split de prueba 3D es reducido (20 imágenes).
- **Mitigaciones:** Fusión con `chess-piece-classifier.pt` (`--classifier-weight 1.25`) y pruebas de invariancia de color (`chess-piece-shapes-appearance-report.json`: escala de grises y desplazamiento de tono).
