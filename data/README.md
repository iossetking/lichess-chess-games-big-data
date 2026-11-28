# Datos del proyecto (`data/`)

Por buenas prácticas de reproducibilidad y control de versiones, **los conjuntos de datos crudos y procesados no se suben a Git** (están excluidos en `.gitignore`). Únicamente los pesos entrenados en `data/models/` se versionan mediante **Git LFS**.

## Conjuntos de datos de Visión por Computadora

1. **Tableros 2D multi-estilo sintéticos (`screen-chess-seg`)**
   - **Origen:** Generado localmente de forma determinista (`seed=2026`) a partir de `data/vision/screen-template.png` (Chess.com Neo) y sprites SVG `cburnett` de `python-chess` (`chess.svg.PIECES`), sobre 8 temas de tablero con aumentos de cámara/pantalla.
   - **Comando de generación:**
     ```bash
     uv run python scripts/generate_screen_template.py
     uv run python scripts/train_screen_chess_yoloseg.py --generate-only
     ```

2. **Piezas físicas 3D (`dopaul/chess-pieces-merged`, CC BY 4.0)**
   - **Origen:** Hugging Face Datasets (`dopaul/chess-pieces-merged`).
   - **Comando de descarga y exportación a formato YOLO:**
     ```bash
     uv run python scripts/train_chess_piece_yolo.py --download-only
     ```

3. **Dataset mixto 2D/3D de 6 formas (`mixed-chess-shapes-aligned`)**
   - **Origen:** Combinación deduplicada (SHA-256) y con corrección automática de orientación de `chess-pieces-merged` + `screen-chess-seg`.
   - **Comando de preparación:**
     ```bash
     uv run python scripts/train_piece_shapes_v2.py --prepare-only
     ```

## Datos de Predicción de Jugadas (Lichess)

- **Origen:** Streaming HTTP directo desde [database.lichess.org](https://database.lichess.org/) (licencia CC0 1.0) sin descargar meses completos.
- **Comando de descarga y limpieza:**
  ```bash
  uv run python notebooks/01_eda_and_cleaning.py
  ```

Para el análisis completo de fuentes, licencias, particiones, distribución de clases y auditoría manual de etiquetas, consulta [`docs/datasheet.md`](../docs/datasheet.md).
