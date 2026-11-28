# Model Card — `chess-pieces.pt` (YOLO11n · Detector de Piezas Físicas 3D, 12 Clases)

## 1. Detalles del modelo
- **Archivo:** `data/models/chess-pieces.pt` (5.26 MB, Git LFS)
- **Tipo / Arquitectura:** Ultralytics `YOLO11n` (detección de objetos, variante nano ligera, ~2.6 M parámetros)
- **Entrada:** Imagen RGB/BGR de tablero físico (`imgsz=640` por defecto; configurable hasta `416` para mayor FPS)
- **Salida:** Cajas delimitadoras `(x1, y1, x2, y2)`, confianza y clase entre **12 clases coloreadas**: `black-bishop`, `black-king`, `black-knight`, `black-pawn`, `black-queen`, `black-rook`, `white-bishop`, `white-king`, `white-knight`, `white-pawn`, `white-queen`, `white-rook`
- **Script de entrenamiento:** `scripts/train_chess_piece_yolo.py` (`--epochs 50 --imgsz 640 --batch 16`, `seed=42`, `patience=10`)
- **Licencia:** MIT (entrenado sobre dataset CC BY 4.0)

## 2. Uso previsto y usos no previstos
- **Uso previsto:** Detección en tiempo real de piezas físicas de ajedrez (3D) capturadas mediante webcam o cámara de teléfono en `app/live_chess_fen.py --mode physical`, para digitalizar partidas presenciales a notación FEN.
- **Usos no previstos:** No sustituye a `screen-chess-pieces-seg.pt` en tableros 2D digitales de pantalla; no debe utilizarse para asistencia prohibida en torneos presenciales oficiales.

## 3. Datos de entrenamiento y evaluación
- **Fuente:** `dopaul/chess-pieces-merged` (Hugging Face, licencia **CC BY 4.0**), con particiones oficiales `train`, `valid` y `test`.
- **Respaldo geométrico:** En modo físico (`scene="3d"`), la proyección a casilla usa la base de la caja delimitadora (`y2`) para compensar la altura en perspectiva de piezas altas (rey, dama, torre).

## 4. Desempeño y eficiencia
- **Peso en disco:** 5.26 MB (alta portabilidad).
- **Latencia:** Variante nano (`YOLO11n`), la más rápida de la familia de visión del proyecto (>15 FPS incluso en CPU con `imgsz=416` y >40 FPS en Apple Silicon MPS).

## 5. Limitaciones, sesgos y mitigaciones
- **Sesgos identificados:** El dataset `chess-pieces-merged` contiene predominantemente juegos estilo Staunton en tableros de madera/vinilo; piezas artísticas no convencionales, manos ocluyendo el tablero o reflejos intensos degradan el recall. Además, se detectaron defectos de orientación de etiquetas en fotos rotadas (documentados en `docs/datasheet.md`).
- **Mitigaciones:** Suavizado temporal de etiquetas (`PieceLabelSmoother`), retención ante parpadeos (`--hold-missing 3`), estabilización de FEN (`FenStabilizer`), umbral de confianza ajustable en vivo (`+/-`) y respaldo de calibración manual de 4 esquinas (`c`).
