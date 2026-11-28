# Model Card — `chess-pieces-seg.pt` (YOLO11n-seg · Segmentador Ligero de Piezas, 12 Clases)

## 1. Detalles del modelo
- **Archivo:** `data/models/chess-pieces-seg.pt` (5.73 MB, Git LFS)
- **Tipo / Arquitectura:** Ultralytics `YOLO11n-seg` (segmentación de instancias ligera, ~2.8 M parámetros)
- **Entrada:** Tablero de ajedrez rectificado o en vista cenital (`imgsz=640` / `416`)
- **Salida:** Cajas delimitadoras, polígonos/máscaras de segmentación por pieza y etiqueta entre las **12 clases coloreadas** (`black-*` / `white-*`)
- **Licencia:** MIT

## 2. Uso previsto y usos no previstos
- **Uso previsto:** Variante ligera de segmentación de instancias para equipos sin GPU dedicada o pruebas en modo `--require-segmentation` cuando se prioriza latencia mínima y tamaño reducido (5.73 MB frente a 19.57 MB de `screen-chess-pieces-seg.pt`).
- **Usos no previstos:** Escenarios multi-tema de pantalla donde se requiere la máxima precisión sobre Chess.com Neo + Lichess `cburnett` (en ese caso usar `screen-chess-pieces-seg.pt`).

## 3. Comparación arquitectónica (alternativa ligera)
- `YOLO11n-seg` (5.73 MB) reduce ~70 % el tamaño en disco y reduce significativamente la latencia en CPU respecto a `YOLO11s-seg` (`screen-chess-pieces-seg.pt`, 19.57 MB), a cambio de menor capacidad representacional bajo múltiples temas visuales y degradaciones severas.

## 4. Limitaciones, sesgos y mitigaciones
- **Limitaciones:** Requiere anotaciones poligonales reales para reentrenamiento (no entrenar YOLO-seg solo con cajas delimitadoras).
- **Mitigaciones:** En `app/live_chess_fen.py`, puede activarse/desactivarse el relleno de máscaras en vivo con la tecla `m` y ajustar el umbral de confianza con `+/-`.
