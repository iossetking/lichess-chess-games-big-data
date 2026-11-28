# Datasheet del Conjunto de Datos — Visión por Computadora para Ajedrez

Este documento sigue la estructura de *Datasheets for Datasets* (Gebru et al.) y cubre los requisitos **B1, B2, B3 y B5** del proyecto de visión por computadora.

---

## 1. Motivación y selección justificada (B1)

### Problema y usuario real
Jugadores aficionados, estudiantes de ajedrez y clubes universitarios necesitan digitalizar en tiempo real posiciones desde **tableros 2D en pantalla** (Chess.com, Lichess) y **tableros físicos 3D** vistos por cámara, obteniendo notación **FEN** válida y sugerencias explicables de jugadas sin intervención manual.

### Conjuntos de datos seleccionados y justificación
No existe un único dataset público con anotaciones poligonales de 12 clases coloreadas que cubra tanto plataformas digitales multi-tema como tableros físicos 3D con perspectiva real. Por ello el proyecto integra **tres fuentes complementarias y verificables**:

| Conjunto de datos | Origen y URL | Licencia | Imágenes / Instancias | Clases | Por qué representa al problema y usuario |
|---|---|---|---:|---:|---|
| **1. `screen-chess-seg` (Sintético multi-estilo 2D)** | Generado deterministamente (`scripts/train_screen_chess_yoloseg.py`, `seed=2026`) a partir de `data/vision/screen-template.png` (Chess.com Neo) + sprites `cburnett` de `chess.svg.PIECES` | MIT / BSD (sprites `python-chess`) | **2,000 tableros** (~51,500 instancias con polígonos) | **12** (6 tipos × 2 colores) | Cubre los 2 estilos de piezas y 8 temas de tablero más usados por usuarios reales en Chess.com y Lichess, incluyendo resaltados de última jugada, jaque, coordenadas y artefactos de cámara/pantalla. |
| **2. `dopaul/chess-pieces-merged` (Físico 3D)** | Hugging Face Datasets (`dopaul/chess-pieces-merged`) | **CC BY 4.0** | **363 fotos reales** (354 válidas tras auditoría) | **12** (o **6** formas en modo agnóstico al color) | Representa tableros físicos reales con piezas 3D tipo Staunton, ángulos inclinados, oclusión parcial e iluminación natural. |
| **3. Kaggle *Chess Pieces Detection Images* (Recortes individuales)** | Kaggle (subconjunto de 5 clases: alfil, caballo, peón, dama, torre) | CC0 / Uso académico | Recortes aumentados dentro de **32,765** muestras de `piece-crops` | **5** (sin rey) | Refuerza la Etapa 2 (`chess-piece-classifier.pt`) con variedad adicional de diseños físicos de piezas individuales. |

> **Fuente evaluada y descartada explícitamente:** `chess-pieces-roboflow` fue excluida tras comprobar en auditoría local que sus archivos de etiquetas estaban vacíos pese a contener piezas visibles (`excluded_source` en `data/models/chess-piece-shapes-report.json`).

---

## 2. Composición, origen y proceso de etiquetado (B2)

### 2.1 Proceso de etiquetado
- **`screen-chess-seg` (polígonos de segmentación 12 clases):**
  1. Extracción sin halo de sprites RGBA (`100×100×4`) mediante *alpha matting* de doble fondo en forma cerrada (`extract_rgba_sprites_from_template`) para piezas en casillas claras y oscuras, más renderización vectorial de sprites `cburnett`.
  2. Generación de posiciones legales aleatorias (`random_legal_board`) con `python-chess`, compuestas sobre 8 paletas de tablero ponderadas (Chess.com Green 32 %, Lichess Brown 22 %, Chess.com Blue 12 %, Lichess Blue 8 %, Tournament Green 8 %, Walnut Wood 7 %, Slate Gray 6 %, Lichess Purple 5 %).
  3. Extracción automática de contornos poligonales exactos (`cv2.findContours`) desde el canal alfa de cada pieza → etiquetas YOLO-seg libres de error humano de trazado.
- **`dopaul/chess-pieces-merged` (cajas 3D 12 clases):**
  - Etiquetado manual comunitario en formato bounding box YOLO (normalizado `[0, 1]`). Exportado mediante `scripts/train_chess_piece_yolo.py`.
- **Datos personales (PII):** Ninguno de los conjuntos de datos de visión contiene rostros ni datos personales identificables; únicamente tableros y piezas de ajedrez.

### 2.2 Distribución de clases y desbalance detectado
En partidas reales de ajedrez existe un **desbalance estructural natural de hasta 8:1** entre peones (hasta 16 en el tablero) y reyes/damas (2 por tablero). En los recortes reales 3D de validación (`data/models/chess-piece-classifier-report.json`), se midió una relación **6.1:1** (`655` peones frente a `108` reyes y `107` damas).

- **Estrategia para atender el desbalance:**
  - En `scripts/train_piece_classifier.py`: sobremuestreo controlado con *jitter* (`CLASS_COPY_MULTIPLIER`: `king: 3.0`, `queen: 2.2`, `bishop/knight/rook: 1.1`, `pawn: 0.5`), logrando una distribución de entrenamiento mucho más equilibrada (`9,710` peones, `5,730` reyes, `4,700` damas, `4,240` alfiles, `4,235` caballos, `4,150` torres).
  - En `scripts/train_screen_chess_yoloseg.py`: generación de posiciones con distribución variada de fases (apertura, medio juego, finales) y peso de pérdida de clasificación `cls=1.0`.
  - Gráfica completa en [`docs/figuras/class_distribution.png`](figuras/class_distribution.png) y análisis ejecutable en [`notebooks/vision_eda_and_training.ipynb`](../notebooks/vision_eda_and_training.ipynb).

### 2.3 Representación por subgrupos
- **Por color:** Equilibrado (~50 % piezas blancas, ~50 % piezas negras) tanto en tableros sintéticos 2D como en fotos físicas 3D.
- **Por dominio:** 2D pantalla (`screen-chess-seg`: 2 estilos de sprites × 8 temas) vs 3D físico (`chess-pieces-merged`: múltiples ángulos e iluminaciones).
- **Por perturbaciones (evaluación OOD en `eval/`):** 4 subgrupos fuera de distribución nunca vistos en entrenamiento (`unseen_theme`, `low_light_noise`, `blur_jpeg`, `occlusion_glare`).

---

## 3. Particiones sin fuga de información (B3)

| Dataset | Train | Valid | Test (Intacto) | Cómo se evita fuga de información |
|---|---:|---:|---:|---|
| `screen-chess-seg` (2D) | 1,600 | 200 | 200 | Cada split usa su propia semilla independiente (`2026 + split_index`) generando tableros y secuencias de jugadas legales distintas; el split `test` jamás se usa para seleccionar hiperparámetros ni *early stopping*. |
| `mixed-chess-shapes-aligned` (2D+3D) | 523 (273 3D + 250 2D) | 111 (61 3D + 50 2D) | 70 (20 3D + 50 2D) | Respeta estrictamente los splits originales `train`/`valid`/`test` de cada fuente y aplica deduplicación global por hash criptográfico **SHA-256** (`scripts/train_piece_shapes_v2.py`) sobre los bytes de cada imagen antes de copiarla. |
| `piece-crops` (Clasificador Etapa 2) | 32,765 | 1,488 | 421 | Los recortes de `valid` y `test` provienen **exclusivamente** de fotos reales 3D de los splits `valid` y `test` originales; ningún tablero presente en `train` (ni muestras de Kaggle) aparece en `valid` o `test`. |

---

## 4. Auditoría manual de calidad de etiquetas (B5)

### Metodología
Se realizó una inspección sistemática sobre el conjunto de datos físico `dopaul/chess-pieces-merged` (363 imágenes en total, incluyendo revisión manual detallada de una muestra de **30 imágenes** de resoluciones `960×1280` y `4032×3024` + verificación automatizada de alineación de cajas en todo el conjunto mediante `scripts/train_piece_shapes_v2.py`), así como inspección visual de **20 tableros generados** de `screen-chess-seg`.

### Hallazgos y porcentaje de errores encontrados
1. **En `dopaul/chess-pieces-merged` (3D físico, 363 imágenes auditadas):**
   - **Errores de orientación EXIF/etiqueta detectados:** **64 imágenes** (`47` rotadas 90° antihorario `ccw` y `17` rotadas 90° horario `cw`) tenían las cajas delimitadoras desplazadas sobre casillas vacías debido a que las etiquetas se anotaron sobre una copia rotada de la foto original (**17.6 %** del conjunto).
   - **Etiquetas irrecuperables detectadas:** **9 imágenes** (`valid/000017`, `train/000052`, `000060`, `000114`, `000128`, `000203`, `000230`, `000262`, `000263`) presentaron alineación IoU < 0.50 en las 4 rotaciones posibles (**2.5 %** del conjunto).
   - **Tasa total de defectos en 3D:** **73 / 363 = 20.1 %** de imágenes con defectos graves de etiquetado antes de la limpieza.
2. **En `screen-chess-seg` (2D sintético, 20 tableros revisados manualmente):**
   - **0 % de errores de clase o caja** (0/520 piezas revisadas), tras corregir previamente en código el halo verde alrededor de los sprites mediante *alpha matting* de doble fondo.

### Corrección aplicada y efecto medido
- Se implementó `best_rotation()` en `scripts/train_piece_shapes_v2.py` para realinear las 64 imágenes rotadas y descartar las 9 etiquetas irrecuperables.
- **Impacto directo en desempeño 3D (`data/models/chess-piece-shapes-v2-report.json`):** el Recall en el split de prueba 3D subió de **63.9 % → 96.9 % (+33.0 pp)** y el mAP@0.5 de **0.725 → 0.966 (+24.1 pp)**.

---

## 5. Mantenimiento y distribución
- Los scripts de descarga y generación determinista residen en `scripts/` y se documentan en `data/README.md`.
- Los datos crudos no se almacenan en Git; cualquier usuario puede regenerar `screen-chess-seg` y descargar `dopaul/chess-pieces-merged` en menos de 2 minutos.
