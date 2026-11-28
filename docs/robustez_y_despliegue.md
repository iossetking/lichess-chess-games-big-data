# Robustez, Optimización y Despliegue en Tiempo Real (`robustez_y_despliegue.md`)

Este documento documenta la evaluación de robustez fuera de distribución (**B6**), la exportación/optimización del modelo con tabla de latencia antes y después (**C5**), y el manejo de casos límite en la aplicación en tiempo real (`app/live_chess_fen.py`, **C2 y C4**).

---

## 1. Optimización y exportación del modelo (Criterio C5)

Para garantizar una latencia inferior a **100 ms por cuadro (≥ 10 FPS)** incluso en equipos sin GPU dedicada, se exportó el modelo principal `screen-chess-pieces-seg.pt` (`YOLO11s-seg`, 10.07 M parámetros) a **TorchScript** (`eval/run_vision_eval.py`) y se comparó frente a la reducción de resolución de inferencia (`--imgsz 416`) y las variantes ligeras (`YOLO11n-seg` y `YOLO11n`).

### Tabla de latencia antes y después (Apple M1 · CPU ARM64, 15 cuadros tras calentamiento)

| Configuración / Variante | Formato | Tamaño (MB) | `imgsz` | Dispositivo | Latencia Mediana (ms) | Latencia p95 (ms) | FPS | Aceleración vs base |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **Antes:** `screen-chess-pieces-seg.pt` (`YOLO11s-seg`) | PyTorch FP32 | 19.57 | 640 | CPU (M1) | 123.03 | 123.91 | 8.13 | 1.00× |
| **Después (Resolución):** `screen-chess-pieces-seg.pt` | PyTorch FP32 | 19.57 | 416 | CPU (M1) | 60.40 | 62.26 | **16.56** | **2.04×** |
| **Después (Exportado):** `screen-chess-pieces-seg.torchscript` | **TorchScript** | 38.96 | 416 | CPU (M1) | **59.33** | **59.90** | **16.86** | **2.07×** |
| **Variante ligera (Seg):** `chess-pieces-seg.pt` (`YOLO11n-seg`) | PyTorch FP32 | 5.73 | 416 | CPU (M1) | **30.72** | **31.71** | **32.55** | **4.00×** |
| **Variante ligera (Det):** `chess-pieces.pt` (`YOLO11n`) | PyTorch FP32 | 5.26 | 416 | CPU (M1) | **23.30** | **23.71** | **42.93** | **5.28×** |

> **Referencia con aceleración Apple Silicon MPS:** En pruebas locales previas sobre GPU integrada Apple Silicon (`data/models/chess-piece-shapes-v2-report.json` y `chess-piece-shapes-v1-report.json`), `YOLO11s` a `640px` alcanzó **43.83 ms mediana (22.8 FPS)** y `YOLO11n` a `512px` alcanzó **7.42 ms mediana (134.8 FPS)**. Con `--imgsz 416` o TorchScript se cumple holgadamente la meta de **≥ 10 FPS (≤ 100 ms)** incluso en CPU puro.

![Comparación de latencia y FPS antes y después de la optimización](figuras/latency_benchmark.png)

### Comando para reproducir la exportación y el benchmark
```bash
uv run python eval/run_vision_eval.py
```

---

## 2. Evaluación de robustez fuera de distribución (OOD · B6)

Se evaluó `screen-chess-pieces-seg.pt` sobre **60 tableros OOD (1,604 piezas)** repartidos en 4 perturbaciones nunca vistas en entrenamiento, comparando contra **50 tableros In-Distribution (1,193 piezas)**:

| Conjunto / Subgrupo | Tableros | Piezas | Precision | Recall | F1 Macro / Subgrupo | mAP@0.5 | mAP@0.5:0.95 | Mask Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **In-Distribution (referencia)** | 50 | 1,193 | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 0.9989 | 0.9616 |
| **OOD Total (60 tableros)** | 60 | 1,604 | 0.9988 | 0.9975 | **0.9982** | 0.9968 | 0.9960 | 0.9622 |
| ↳ `unseen_theme` (paletas oscuras/neón/sepia) | 15 | 413 | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| ↳ `low_light_noise` (gamma 1.9–2.6 + ruido) | 15 | 387 | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| ↳ `blur_jpeg` (desenfoque + JPEG Q=18) | 15 | 414 | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| ↳ `occlusion_glare` (oclusión sólida + reflejo) | 15 | 390 | 0.9948 | 0.9897 | **0.9923** | — | — | — |

![Comparación de robustez ID vs OOD por subgrupo](figuras/ood_robustness_comparison.png)

---

## 3. Manejo de casos límite en la aplicación en tiempo real (`app/live_chess_fen.py` · C4)

| Caso límite | Comportamiento definido en `app/live_chess_fen.py` | Verificación |
|---|---|---|
| **Umbral de confianza ajustable** | Flag `--confidence` al inicio (default `0.25`) y ajuste en vivo con teclas **`+` / `-`** en pasos de `0.05` (acotado en `[0.05, 0.95]`), visible en la barra de estado junto con FPS y latencia. | `test_runtime_confidence_adjustment_and_zero_detection_handling` |
| **Sin detecciones o confianza baja** | No crashea ni emite un FEN vacío inválido; muestra el estado explícito `"Sin detecciones (conf>=X.XX; usa +/- para ajustar)"` y limpia las flechas hasta recuperar detecciones válidas. | `test_runtime_confidence_adjustment_and_zero_detection_handling` |
| **Tablero no encontrado o tapado** | En `--source screen`, muestra tarjeta discreta *"Buscando tablero en tu pantalla..."* reintentando cada `0.65 s` y permite selección manual con `c`. En webcam, permite marcar las 4 esquinas con `c`. | `test_pieces_are_displayed_without_finding_board` |
| **Fotograma vacío / corrupto** | `LiveInference._run()` verifica `frame is None`, `frame.size == 0` y `frame.ndim < 2` antes de inferir, evitando excepciones de OpenCV/PyTorch. | `app/live_chess_fen.py` |
| **FEN ilegal o turno invertido** | `sanitize_fen_castling()` depura enroques imposibles y `validate_fen_position()` muestra un aviso en español sin detener el flujo de video. | `tests/test_chess_vision.py` |
| **Parpadeo de una pieza (1–3 frames)** | `PieceLabelSmoother` + `--hold-missing 3` + `FenStabilizer` evitan parpadeos y recalculan jugadas solo ante posiciones estables. | `tests/test_live_vision.py` |
