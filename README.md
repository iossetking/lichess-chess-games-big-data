# lichess-chess-games-big-data

Pipeline de Big Data, Deep Learning y Visión por Computadora sobre datos oficiales de [Lichess](https://database.lichess.org/):

```text
cámara / pantalla / foto ──▶ rectificación (OpenCV) ──▶ piezas (YOLO-seg) ──▶ FEN ──▶ mejor jugada (UCI)
```

> **Inicio rápido (demo en un comando sin volver a entrenar):**
> ```bash
> uv sync
> git lfs pull
> uv run python app/live_chess_fen.py --source screen
> ```
> Abre una partida o tablero de análisis en **Chess.com** o **Lichess** en un lado de tu pantalla y ejecuta el comando: detecta el tablero en automático (sin clics ni recuadros manuales), muestra cada pieza con su caja, máscara, nombre y porcentaje de confianza, mide FPS/latencia en pantalla y sugiere la mejor siguiente jugada comparando los 5 modelos entrenados.
>
> **Nota sobre dependencias:** Este repositorio **no incluye `requirements.txt`** porque [`uv`](https://docs.astral.sh/uv/) gestiona el entorno y las versiones fijas directamente mediante [`pyproject.toml`](pyproject.toml) y [`uv.lock`](uv.lock) (`uv sync`).

## Contenido

- [1. Descripción general, problema, usuario e integrantes](#1-descripción-general-problema-usuario-e-integrantes)
  - [Problema y usuario](#problema-y-usuario)
  - [Integrantes](#integrantes)
  - [Conjunto de datos](#conjunto-de-datos)
- [2. Arquitectura, justificación, resultados y estructura del repositorio](#2-arquitectura-justificación-resultados-y-estructura-del-repositorio)
  - [Justificación de la arquitectura](#justificación-de-la-arquitectura)
  - [Resultados principales y rendimiento en tiempo real](#resultados-principales-y-rendimiento-en-tiempo-real)
  - [Reproducción en 5 comandos o menos y video de respaldo](#reproducción-en-5-comandos-o-menos-y-video-de-respaldo)
- [3. Requisitos e instalación](#3-requisitos-e-instalación)
- [4. Entrenamiento y obtención de modelos (3 rutas)](#4-entrenamiento-y-obtención-de-modelos-3-rutas)
  - [Ruta A · Usar los modelos ya guardados (rápida)](#ruta-a--usar-los-modelos-ya-guardados-rápida)
  - [Ruta B · Entrenar todo en local](#ruta-b--entrenar-todo-en-local)
  - [Ruta C · Entrenar en Google Colab con `colab-cli`](#ruta-c--entrenar-en-google-colab-con-colab-cli)
  - [Variables de entorno de los cuadernos](#variables-de-entorno-de-los-cuadernos)
- [5. Ejecución local](#5-ejecución-local)
  - [5.1 Cuadernos interactivos (Marimo)](#51-cuadernos-interactivos-marimo)
  - [5.2 Visión en vivo (cámara / pantalla → tablero → FEN → jugada)](#52-visión-en-vivo-cámara--pantalla--tablero--fen--jugada)
  - [5.3 Demos heredadas (ArUco y fotos sin ArUco)](#53-demos-heredadas-aruco-y-fotos-sin-aruco)
- [6. Explicación técnica del proyecto](#6-explicación-técnica-del-proyecto)
- [7. Limitaciones y ética](#7-limitaciones-y-ética)
- [8. Uso de IA generativa y créditos](#8-uso-de-ia-generativa-y-créditos)

---

## 1. Descripción general, problema, usuario e integrantes

### Problema y usuario

Estudiantes de ajedrez, jugadores aficionados y clubes universitarios necesitan digitalizar en tiempo real posiciones desde **tableros físicos 3D** (vistos por webcam o celular) o **tableros digitales 2D** (Chess.com / Lichess) a notación estándar **FEN** para analizarlas y estudiar mejores jugadas sin depender de tableros electrónicos costosos (DGT, USD $600–$1,000).

El proyecto une dos módulos independientes que se integran en tiempo real:

1. **Visión por computadora (núcleo del proyecto DL)**: localiza automáticamente el tablero en cámara o pantalla, corrige la perspectiva por homografía, detecta/segmenta las 12 clases de piezas con **YOLO11**, estabiliza el **FEN** y muestra en vivo cajas, máscaras, confianza, FPS y latencia.
2. **Predicción de jugadas**: recibe el **FEN** y devuelve las mejores jugadas legales en notación **UCI** con su probabilidad comparando cinco modelos entrenados con datos oficiales de `database.lichess.org` (partidas estándar Elo ≥ 1900 y evaluaciones Stockfish profundidad ≥ 20).

> **Uso exclusivamente educativo:** Este sistema está diseñado para estudio, entrenamiento y digitalización de partidas; no debe usarse como asistencia en partidas competitivas o clasificatorias en línea. Ver [`docs/caso_sector.pdf`](docs/caso_sector.pdf) y [`docs/informe_etico.pdf`](docs/informe_etico.pdf).

### Integrantes

- Iosset Sandoval
- Rodrigo Castillo
- Sebastian Espinosa

### Conjunto de datos

- **Visión 2D multi-estilo (`screen-chess-seg`):** 2,000 tableros sintéticos deterministas (`1,600` train / `200` valid / `200` test, semillas independientes `2026+split_index`) combinando Chess.com Neo (*alpha matting* de doble fondo) y Lichess `cburnett` sobre 8 temas de tablero con resaltados y degradaciones de cámara/pantalla (~51,500 instancias con polígonos en 12 clases).
- **Visión 3D física (`dopaul/chess-pieces-merged`, CC BY 4.0):** 363 fotos reales de tableros físicos (354 válidas tras auditoría manual/automática que reparó 64 etiquetas rotadas 90° y descartó 9 irrecuperables), deduplicadas con SHA-256 por split sin fuga de información, más recortes balanceados (`CLASS_COPY_MULTIPLIER`) para el clasificador Etapa 2.
- **Predicción de jugadas — Partidas humanas de Lichess (`positions_games_sample.parquet`, CC0 1.0):** Streaming HTTP desde `database.lichess.org` a lo largo de 36 meses (`2023-01` a `2025-12`, ambos jugadores Elo ≥ 1900, sin Bullet/UltraBullet, terminación normal y ≥ 10 plies): **58,122 partidas limpias → 3,855,929 posiciones humanas** (`48.58 MB`), particionadas 80/20 agrupando por `game_id` (`46,498` partidas dev / `11,624` test intacto) para evitar fuga de información.
- **Predicción de jugadas — Evaluaciones Stockfish de Lichess (`evals_clean_sample.parquet`, CC0 1.0):** Streaming desde `lichess_db_eval.jsonl.zst` con profundidad Stockfish ≥ 20 (mediana 27): **10,000,000 posiciones únicas** (`340.72 MB`, `8.40 M` evaluaciones en centipeones + `1.60 M` en mate), deduplicadas por `norm_fen` (4 campos) y particionadas 80/20 (`8 M` dev / `2 M` test intacto). En conjunto suman **13,855,929 posiciones etiquetadas** (`396.73 MB` en Parquet).
- **Documentación completa:** Consulta el datasheet con fuentes, licencias, particiones sin fuga, distribución de clases y auditoría manual de etiquetas en [`docs/datasheet.md`](docs/datasheet.md) y [`data/README.md`](data/README.md).

---

## 2. Arquitectura, justificación, resultados y estructura del repositorio

```text
cámara / pantalla / foto
        │
        ▼
[OpenCV Homografía 8×8]  (geometría determinista, 800×800 px)
        │
        ▼
[YOLO11s-seg / YOLO11n]  (12 clases coloreadas · cajas + máscaras + confianza)
        │
        ▼
[PieceLabelSmoother + FenStabilizer + sanitize_fen_castling]  (estabilización temporal)
        │  FEN legal verificado
        ▼
[5 Modelos de Jugadas (data/models/*.pt)]  ──▶  [app/live_chess_fen.py] (AR en vivo · FPS/ms · +/- conf)
  • ChessPolicyNet (18×8×8 · CNN 4 resblocks · 1.22M · 4,096 clases)
  • Maia-3 + LoRA (Chessformer · 0.82 MB · 4,352 clases + subpromociones)
  • Máscara legal determinista (python-chess, -1e9 antes de softmax)
                                           ──▶  [app/04_model_playground.py] (Inspección FEN)
```

### Justificación de la arquitectura

1. **Separación geometría determinista (OpenCV) + percepción neuronal (YOLO):** Una vez halladas las 4 esquinas del tablero, las 64 casillas se calculan exactamente por homografía (`0` entrenamiento extra, explicable y veloz). Rectificar el tablero a `800×800` antes de YOLO normaliza escala y perspectiva.
2. **Elección de `YOLO11s-seg` (`screen-chess-pieces-seg.pt`) frente a alternativas (evidencia propia):**
   - **Vs `YOLO11n` (`v1`, `512px`) en 3D (`data/models/chess-piece-shapes-v2-report.json`):** Escalar a `YOLO11s` (`640px`) + reparar las 64 etiquetas rotadas elevó el recall 3D de **63.9 % → 96.9 % (+33.0 pp)** y mAP@0.5 de **0.725 → 0.966 (+24.1 pp)**.
   - **Vs `YOLO11n-seg` (`chess-pieces-seg.pt`, 5.73 MB) y exportación TorchScript (`eval/vision_eval_metrics.json`):** `YOLO11s-seg` alcanza **F1 macro = 1.000** (ID) y **0.9982** (OOD) con **Mask Dice = 0.962**. Al optimizarlo a `TorchScript` (`imgsz=416`), la latencia en CPU Apple M1 baja de **123.0 ms (8.1 FPS)** a **59.3 ms (16.9 FPS, 2.07× más rápido)**, superando la meta de ≥10 FPS incluso sin GPU. Para hardware limitado se conserva `YOLO11n-seg` (**30.7 ms / 32.6 FPS**).
3. **Codificación canónica `18×8×8` + `ChessPolicyNet` con cabeza espacial factorizada (`1.22 M` parámetros, `2.36 MB` en `float16`):**
   - Reflejar tablero y jugada cuando mueven negras permite que la red aprenda una única representación invariante al color; la cabeza espacial factorizada (`SpatialMoveHead`, `4,096` clases `origen → destino`) reduce el tamaño frente a una capa densa directa (`~33.8 M → 1.22 M` parámetros).
   - Antes de `softmax`, `python-chess` enmascara todas las jugadas ilegales con `-1e9`, garantizando **100 % jugadas legales** por construcción sin búsqueda de árbol.
4. **Entrenamiento en dos etapas (`ChessPolicyNet`) + `Maia-3` (`4,352` clases) + curación Pro/Elite:**
   - Preentrenar `ChessPolicyNet` en **3.86 M** posiciones humanas (`approach1_scratch.pt`) y luego especializar sobre **10 M** evaluaciones Stockfish (`approach1_weight_ftuning.pt`) aporta **+4.02 pp** en Stockfish Top-1. En evaluación sobre posiciones de alto nivel, `approach1_lora_ftuning.pt` (archivado en `data/models/backup/`) quedó dominado por `Weight-FT` (`39.40 %` vs `42.27 %`), por lo que fue reemplazado en los 5 modelos activos por **`maia3_pro_elite.pt`**.
   - Los adaptadores **Maia-3 + LoRA** (`maia3_lora_human.pt` y `maia3_lora_stockfish.pt` sobre `maia3-5m`, `0.82 MB` c/u; y **`maia3_pro_elite.pt`** sobre **`maia3-23m`** con LoRA `r=32` en 43 capas, `8.12 MB`) aprovechan la atención global del Transformer **Chessformer** (CSSLab) con **4,352 clases** (incluyendo subpromociones). Curar **1.19 M** posiciones de alta calidad (Stockfish Multi-PV `depth ≥ 28`, tácticas `≥ 1700` y partidas de maestros `Elo ≥ 2350` solo del ganador/tablas) eleva la precisión táctica en posiciones difíciles (`≥ 1850`) hasta **71.40 %** (+11.1 pp sobre `Maia-SF 5M` y +32.4 pp sobre `Weight-FT`).

### Resultados principales y rendimiento en tiempo real

#### Visión por computadora

*Hardware de medición:* Mac Apple Silicon (Apple M1 ARM64, macOS, PyTorch 2.15.0; inferencia medida en CPU y referencia MPS). Ver evaluación completa en [`eval/robustez.ipynb`](eval/robustez.ipynb), [`eval/auditoria_subgrupos.ipynb`](eval/auditoria_subgrupos.ipynb), [`docs/robustez_y_despliegue.md`](docs/robustez_y_despliegue.md) y [`MODEL_CARD.md`](MODEL_CARD.md).

| Modelo / Evaluación | Conjunto | Precision | Recall | F1 Macro | mAP@0.5 | mAP@0.5:0.95 | Mask IoU / Dice | Latencia mediana (FPS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`screen-chess-pieces-seg.pt`** (`YOLO11s-seg`) | Test ID (50 tab., 1,193 pzs) | 1.0000 | 1.0000 | **1.0000** | **1.0000** | **0.9989** | 0.9261 / **0.9616** | 123.0 ms (8.1 FPS · CPU 640px) |
| **`screen-chess-pieces-seg.torchscript`** (Opt.) | Test OOD (60 tab., 1,604 pzs) | 0.9988 | 0.9975 | **0.9982** | **0.9968** | **0.9960** | 0.9275 / **0.9622** | **59.3 ms (16.9 FPS · CPU 416px)** |
| **`chess-pieces-seg.pt`** (`YOLO11n-seg` ligero) | Variante compacta (5.73 MB) | — | — | — | — | — | Segmentación | **30.7 ms (32.6 FPS · CPU 416px)** |
| **`chess-piece-shapes-v2.pt`** (`YOLO11s`, 6 formas) | Test 3D real / Test 2D | 0.9215 / 0.9996 | 0.9691 / 1.0000 | — | **0.9665** / **0.9950** | 0.7550 / 0.9950 | Detección | **43.8 ms (22.8 FPS · MPS 640px)** |
| **`chess-piece-classifier.pt`** (`YOLO11s-cls`) | Test real 3D (421 recortes) | — | — | Top-1: **99.29 %** | Top-5: **100.0 %** | — | Clasificación | Etapa 2 (`160px`) |

#### Predicción de jugadas (Holdout Test, `n = 20,000`, `seed=42`)

Evaluados sobre muestras deterministas de los splits de prueba intactos (20 %: `774,867` posiciones de `11,624` partidas humanas no vistas y `2,000,000` posiciones Stockfish deduplicadas). En un medio juego típico (~30–40 jugadas legales), el azar equivale a ~2.5–3 % Top-1. Ver fichas individuales en [`docs/models/`](docs/models/).

| Modelo (`data/models/`) | Arquitectura / Tamaño | Entrenamiento (Parám. entrenados) | Human / GM Test Top-1 / Top-3 (Loss) | Stockfish / Pro Test Top-1 / Top-3 (Loss) | Notas clave |
|---|---|---|---|---|---|
| **`approach1_scratch.pt`** | `ChessPolicyNet` (1.22 M · 2.36 MB) | Etapa 1: 3.86 M humanas (100 %) | **46.79 %** / **74.94 %** (**1.6902**) | 37.12 % / 65.30 % (2.1096) | Base humana; en pos. inicial prefiere `e2e4` (54.7 %), `d2d4` (29.0 %) |
| **`approach1_weight_ftuning.pt`** | `ChessPolicyNet` (1.22 M · 2.36 MB) | Etapa 2 Full FT: 10 M Stockfish (100 %) | 43.67 % / 72.89 % (1.7957) | **41.14 %** / **69.75 %** (**1.8540**) | **+4.02 pp** vs Scratch en Stockfish; pos. inicial `d2d4` (41.8 %), `e2e4` (40.0 %) |
| **`maia3_lora_human.pt`** | `Maia-3 5M` + LoRA `r=16` (0.82 MB) | Adaptador sobre humanas (~100k parám.) | GM ≥2400: 59.90 % (Pro 3k) | Pro Compuesto: 54.47 % / 84.17 % (1.3626) | 4,352 clases (soporte completo de subpromociones) |
| **`maia3_lora_stockfish.pt`** | `Maia-3 5M` + LoRA `r=16` (0.82 MB) | Adaptador sobre Stockfish `depth ≥ 20` | GM ≥2400: 56.30 % (Pro 3k) | Pro Compuesto: 55.40 % / 85.30 % (1.3054) | 4,352 clases (subpromociones) · Tácticas ≥1850: 60.30 % |
| **`maia3_pro_elite.pt`** *(Pro/Elite)* | `Maia-3 23M` + LoRA `r=32` (8.12 MB) | 1.19 M curadas Pro/Elite (2.12 M · 8.5 %) | GM ≥2400: 58.90 % (Pro 3k) | **Pro Compuesto: 60.17 % / 87.00 % (1.1422)** | **Tácticas ≥1850: 71.40 %** (+11.1 pp vs `Maia-SF 5M`, +32.4 pp vs `Weight-FT`) · 43 capas LoRA |

### Reproducción en 5 comandos o menos y video de respaldo

> **Por qué no existe `requirements.txt`:** `uv` administra el entorno virtual y las versiones exactas de todas las dependencias a través de [`pyproject.toml`](pyproject.toml) y [`uv.lock`](uv.lock) (semillas fijadas `seed=42` y `seed=2026`).

```bash
# 1. Instalar entorno reproducible (reemplaza pip install -r requirements.txt)
uv sync
# 2. Descargar pesos versionados en Git LFS
git lfs pull
# 3. Verificar suite de pruebas unitarias (149 pruebas)
uv run pytest -q
# 4. Reproducir evaluación cuantitativa, OOD, exportación TorchScript y gráficas
uv run python eval/run_vision_eval.py
# 5. Correr la demo en tiempo real (un comando)
uv run python app/live_chess_fen.py --source screen --imgsz 416
```

- **Video de respaldo (Plan B, 1–2 min):** [`demo.mov`](demo.mov) (versionado con Git LFS)
- **Presentación de defensa:** [`docs/defensa.pptx`](docs/defensa.pptx)

### Estructura principal del repositorio

- `app/`: aplicaciones locales en tiempo real — [`app/live_chess_fen.py`](app/live_chess_fen.py) (visión en vivo + 5 modelos + FPS/ms + umbral `+/-`) y [`app/04_model_playground.py`](app/04_model_playground.py) (playground Marimo).
- `src/lichess_pipeline/`: lógica modular de visión (`chess_vision.py`), ingesta, parseo, codificación y modelos.
- `scripts/`: entrenamiento reproducible de visión (`train_screen_chess_yoloseg.py`, `train_chess_piece_yolo.py`, `train_piece_shapes_v2.py`, `train_piece_classifier.py`) y utilidades.
- `eval/`: evaluación reproducible ([`eval/run_vision_eval.py`](eval/run_vision_eval.py), [`eval/robustez.ipynb`](eval/robustez.ipynb), [`eval/auditoria_subgrupos.ipynb`](eval/auditoria_subgrupos.ipynb), [`eval/vision_eval_metrics.json`](eval/vision_eval_metrics.json)).
- `notebooks/`: EDA y entrenamiento ([`notebooks/vision_eda_and_training.ipynb`](notebooks/vision_eda_and_training.ipynb) + cuadernos `01`–`03` de predicción de jugadas).
- `docs/`: [`datasheet.md`](docs/datasheet.md), [`costos.md`](docs/costos.md), [`robustez_y_despliegue.md`](docs/robustez_y_despliegue.md), [`interpretabilidad.md`](docs/interpretabilidad.md), [`informe_etico.pdf`](docs/informe_etico.pdf), [`caso_sector.pdf`](docs/caso_sector.pdf), [`models/`](docs/models/) (una `MODEL_CARD.md` por cada modelo) y [`figuras/`](docs/figuras/).
- `MODEL_CARD.md` y `LICENSE`: índice general de fichas de modelos y licencia MIT.

### Cuadernos (`notebooks/`) y Aplicaciones (`app/`)

| Archivo | Función | Hardware ideal | Salidas |
|---|---|---|---|
| `notebooks/vision_eda_and_training.ipynb` | EDA de visión (distribución de clases, desbalance y curvas de entrenamiento/validación) | **Local (CPU)** | Gráficas en `docs/figuras/` |
| `notebooks/01_eda_and_cleaning.py` | Streaming, exploración y limpieza de partidas `.pgn.zst` y evaluaciones `lichess_db_eval.jsonl.zst` | **CPU** | `data/processed/*.parquet` |
| `notebooks/02_model_scratch_and_finetune.py` | **Enfoque 1**: CNN residual desde cero (humanos) + Full FT y LoRA (Stockfish) con CV | **GPU** | `data/models/approach1_*.pt` |
| `notebooks/03_maia.py` | **Enfoque 3**: Maia-3 preentrenado + dos adaptadores LoRA (humano y Stockfish) | **GPU** | `data/models/maia3_lora_*.pt` |
| `app/04_model_playground.py` | **Prueba visual (local)**: detecta todos los `.pt`/`.pth` en `data/models/` y compara sus jugadas en un FEN | **Local (CPU)** | Interfaz Marimo |
| `app/live_chess_fen.py` | **Demo en tiempo real (local)**: webcam / pantalla / foto → rectificación → YOLO-seg → FEN → 5 modelos | **Local** | Ventana OpenCV (FPS, ms, conf) |

### Scripts de entrenamiento y evaluación (`scripts/`)

| Script | Función | Hardware ideal | Salida principal |
|---|---|---|---|
| `scripts/train_chess_piece_yolo.py` | Exporta `dopaul/chess-pieces-merged` (CC BY 4.0) y entrena `yolo11n` para las 12 clases físicas | **GPU** (`mps` / CUDA `0`) | `data/models/chess-pieces.pt` |
| `scripts/generate_screen_template.py` | Genera la plantilla 2D de posición inicial (`800×800`) para el modelo de pantalla | **Local (CPU)** | `data/vision/screen-template.png` |
| `scripts/train_screen_chess_yoloseg.py` | Genera 2,000 tableros sintéticos multi-estilo (Chess.com Neo + Lichess `cburnett`, 8 temas) y entrena `yolo11s-seg` | **GPU** (`mps` / CUDA `0`) | `data/models/screen-chess-pieces-seg.pt` |
| `scripts/train_piece_shapes_v2.py` | Repara 64 etiquetas rotadas 90°, deduplica (SHA-256) y entrena detector mixto 2D/3D `yolo11s` | **GPU** (`mps` / CUDA `0`) | `data/models/chess-piece-shapes-v2.pt` |
| `scripts/train_piece_classifier.py` | Entrena clasificador Etapa 2 (`yolo11s-cls`, 160 px) balanceado con `CLASS_COPY_MULTIPLIER` | **GPU** (`mps` / CUDA `0`) | `data/models/chess-piece-classifier.pt` |
| `scripts/compact_checkpoints.py` | Convierte checkpoints antiguos a media precisión (`float16`); `--dry-run` solo informa el ahorro | **Local (CPU)** | Checkpoints compactados |
| `scripts/chessboard_camera_demo.py` / `chessboard_photo_demo.py` / `generate_aruco_markers.py` | Demos heredadas de calibración con ArUco o esquinas manuales | **Local** | Tablero rectificado |

---

## 3. Requisitos e instalación

```bash
uv sync
git lfs pull   # descarga los checkpoints ya versionados en data/models/
```

- **Entorno Python**: gestionado con [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml` incluye `torch`, `polars`, `marimo`, `chess`, `ultralytics`, `maia3`, `datasets`, `opencv-contrib-python`).
- **Pesos (`data/models/`)**: versionados con **Git LFS** (ver `.gitattributes`). Tras clonar, `git lfs pull` descarga los checkpoints de jugadas y visión disponibles.
- **Datos procesados (`data/processed/`)**: **no** se versionan en Git; los genera el cuaderno `01` y solo hacen falta para reentrenar o explorar datos.
- **Google Colab CLI (opcional, solo para la Ruta C)**:
  ```bash
  uv tool install google-colab-cli
  ```

---

## 4. Entrenamiento y obtención de modelos (3 rutas)

Elige la ruta según lo que necesites hacer:

| Ruta | Cuándo usarla | Requiere entrenar | Requiere Colab |
|---|---|---|---|
| **Ruta A · Modelos guardados** | Quieres probar el playground (`04`) y la visión en vivo de inmediato | No | No |
| **Ruta B · Entrenar en local** | Quieres reconstruir datos y modelos en tu propia máquina (ej. Mac con Apple Silicon `mps` o PC con GPU) | Sí | No |
| **Ruta C · Entrenar en Colab** | Quieres acelerar `01`–`03` y YOLO en Google Colab y traer los `.parquet` y `.pt` a local | Sí | Sí |

### Ruta A · Usar los modelos ya guardados (rápida)

Descarga los checkpoints versionados en Git LFS y comprueba que estén presentes:

```bash
uv sync
git lfs pull
ls data/models/approach1_scratch.pt data/models/approach1_weight_ftuning.pt \
   data/models/maia3_lora_human.pt data/models/maia3_lora_stockfish.pt \
   data/models/maia3_pro_elite.pt
```

Si los pesos de visión (`data/models/chess-pieces.pt`, `data/models/chess-pieces-seg.pt`, `data/models/screen-chess-pieces-seg.pt`) también están publicados en LFS, quedan listos tras `git lfs pull`. Con esto puedes ir directamente a la sección [5. Ejecución local](#5-ejecución-local) sin ejecutar los cuadernos `01`–`03`.

---

### Ruta B · Entrenar todo en local

Los cuadernos se ejecutan sin interfaz y leen sus parámetros desde variables de entorno. Ajusta los tamaños a la memoria de tu equipo:

1. **Datos limpios (`01_eda_and_cleaning.py` · CPU)**:
   ```bash
   LICHESS_YEAR_FROM=2024 LICHESS_YEAR_TO=2025 LICHESS_MAX_GAMES=20000 \
   LICHESS_MAX_POSITIONS=500000 LICHESS_MAX_EVALS=500000 \
   uv run python notebooks/01_eda_and_cleaning.py
   ```
   Genera `games_clean_sample.parquet`, `positions_games_sample.parquet` y `evals_clean_sample.parquet` en `data/processed/`.

2. **Tres modelos de jugadas desde cero + ajustes (`02_model_scratch_and_finetune.py`)**:
   ```bash
   LICHESS_MAX_HUMAN=500000 LICHESS_MAX_EVAL=500000 \
   LICHESS_EPOCHS_STAGE1=8 LICHESS_EPOCHS_STAGE2=5 LICHESS_EPOCHS_LORA=5 \
   LICHESS_LORA_RANK=8 LICHESS_N_FOLDS=5 \
   uv run python notebooks/02_model_scratch_and_finetune.py
   ```

3. **Dos adaptadores Maia-3 + LoRA (`03_maia.py` · GPU recomendada)**:
   ```bash
   LICHESS_MAIA_MODEL=maia3-5m LICHESS_MAIA_MAX_TRAIN=500000 \
   LICHESS_MAIA_EPOCHS=5 LICHESS_MAIA_RANK=8 LICHESS_MAIA_LR=2e-4 \
   uv run python notebooks/03_maia.py
   ```

4. **Detector de piezas YOLO para visión**:
   ```bash
   # Tablero físico (12 clases coloreadas, descarga dopaul/chess-pieces-merged)
   uv run python scripts/train_chess_piece_yolo.py \
     --epochs 50 --device mps --imgsz 640 --batch 16

   # Opcional · tablero 2D en pantalla (multi-estilo Chess.com Neo + Lichess cburnett -> screen-chess-pieces-seg.pt)
   uv run python scripts/train_screen_chess_yoloseg.py \
     --epochs 15 --device mps --imgsz 640 --batch 16 --base-model yolo11s-seg.pt --force
   ```
   *(Cambia `--device mps` por `--device 0` en GPU NVIDIA o `--device cpu` si no tienes GPU. El script combina automáticamente `data/vision/screen-template.png` —p. ej. Chess.com Neo— con los sprites `cburnett` de `chess.svg.PIECES` sobre 8 temas de tablero. Si no tienes `screen-template.png`, genéralo antes con `scripts/generate_screen_template.py`).*

> Los cuadernos `02` y `03` reutilizan `data/processed/*.parquet` y, si faltan, generan una muestra pequeña por su cuenta. Al terminar, pasa a [5. Ejecución local](#5-ejecución-local).

---

### Ruta C · Entrenar en Google Colab con `colab-cli`

En Colab **no se puede cambiar el tipo de runtime (CPU ↔ T4 ↔ L4 ↔ A100) dentro de una sesión ya creada** sin recrear la máquina (lo que borra `/content`). Por eso esta ruta separa el trabajo en **dos sesiones cortas** y guarda los resultados en tu equipo local:

1. **Sesión 1 (CPU)**: ejecuta `01_eda_and_cleaning.py`, descarga los `.parquet` a tu carpeta local `data/processed/` y cierra la sesión (sin gastar GPU).
2. **Sesión 2 (GPU — T4 / L4 / A100)**: sube tus `.parquet` locales, entrena `02_model_scratch_and_finetune.py`, `03_maia.py` y (si lo necesitas) los pesos YOLO de visión, descarga todos los `.pt` a tu carpeta local `data/models/` y cierra la sesión.
3. **Paso 3 (Local, sin Colab)**: ejecuta `04_model_playground.py` y las demos de visión en vivo directamente en tu equipo.

> **Elección de GPU y límite de RAM en Colab:**
> - **T4** (16 GB VRAM, ~12.7 GB RAM del sistema): ideal para corridas pequeñas/medianas (hasta ~500k posiciones en el cuaderno `02` gracias a tensores `uint8` + máscaras empaquetadas en bits y particiones CV sin duplicar tensores; `maia3-5m` y YOLO).
> - **L4** (24 GB VRAM, ~53 GB RAM): recomendada para 500k–1M posiciones y `maia3-23m`.
> - **A100** (40/80 GB VRAM, ~83 GB RAM): recomendada si subes a 2M posiciones con validación cruzada de 5 particiones en el cuaderno `02` y `maia3-23m` en el `03`.

> **Importante antes de lanzar:** `colab exec -f <cuaderno>` envía tu archivo local del cuaderno, pero `src/` y `scripts/` salen del `git clone` dentro de la sesión. Haz `git push` antes de iniciar para que el código del repositorio remoto coincida con tu copia local.

#### Paso 1 · Sesión CPU: descargar y limpiar datos (`01_eda_and_cleaning.py`)

```bash
# 1. Crea una sesión solo con CPU (sin --gpu)
colab new -s lichess-data

# 2. Clona el repositorio e instala únicamente las dependencias de datos
colab exec -s lichess-data --timeout 0 <<'PY'
!GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 -b develop https://github.com/iossetking/lichess-chess-games-big-data.git /content/lichess-chess-games-big-data
!pip install -q marimo polars matplotlib zstandard chess
PY

# 3. Ejecuta el cuaderno 01 (ajusta MAX_POSITIONS / MAX_EVALS según la GPU del paso 2)
colab exec -s lichess-data -f notebooks/01_eda_and_cleaning.py --timeout 0 \
  --env LICHESS_YEAR_FROM=2024 --env LICHESS_YEAR_TO=2025 \
  --env LICHESS_MONTH_FROM=1 --env LICHESS_MONTH_TO=12 \
  --env LICHESS_MAX_GAMES=20000 --env LICHESS_MAX_POSITIONS=250000 \
  --env LICHESS_MAX_EVALS=250000 \
  --env LICHESS_MIN_ELO=1900 --env LICHESS_MIN_DEPTH=20

# 4. Guarda los Parquet limpios en tu equipo local (data/processed/)
mkdir -p data/processed
for name in games_clean_sample positions_games_sample evals_clean_sample; do
  colab download -s lichess-data \
    "/content/lichess-chess-games-big-data/data/processed/${name}.parquet" \
    "data/processed/${name}.parquet"
done

# 5. Cierra la sesión CPU
colab stop -s lichess-data
```

#### Paso 2 · Sesión GPU (T4 / L4 / A100): entrenar modelos de jugadas (`02` y `03`) y visión (`YOLO`)

```bash
# 1. Crea una sesión con GPU (usa T4 para <=250k posiciones, o L4 / A100 para 500k–2M)
colab new -s lichess-train --gpu T4

# 2. Clona el repositorio e instala dependencias de entrenamiento (jugadas + visión)
colab exec -s lichess-train --timeout 0 <<'PY'
!GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 -b develop https://github.com/iossetking/lichess-chess-games-big-data.git /content/lichess-chess-games-big-data
!mkdir -p /content/lichess-chess-games-big-data/data/processed /content/lichess-chess-games-big-data/data/models
!pip install -q marimo polars matplotlib zstandard chess datasets ultralytics "git+https://github.com/CSSLab/maia3.git"
PY

# 3. Sube los Parquet procesados localmente a la sesión GPU
for name in games_clean_sample positions_games_sample evals_clean_sample; do
  colab upload -s lichess-train \
    "data/processed/${name}.parquet" \
    "/content/lichess-chess-games-big-data/data/processed/${name}.parquet"
done

# 4. Entrena los tres modelos de jugadas (cuaderno 02)
colab exec -s lichess-train -f notebooks/02_model_scratch_and_finetune.py --timeout 0 \
  --env LICHESS_MAX_HUMAN=250000 --env LICHESS_MAX_EVAL=250000 \
  --env LICHESS_EPOCHS_STAGE1=8 --env LICHESS_EPOCHS_STAGE2=5 \
  --env LICHESS_EPOCHS_LORA=5 --env LICHESS_N_FOLDS=5

# 5. Entrena los dos adaptadores Maia-3 + LoRA (cuaderno 03)
#    En T4 usa maia3-5m; en L4/A100 puedes cambiar a maia3-23m y subir MAX_TRAIN
colab exec -s lichess-train -f notebooks/03_maia.py --timeout 0 \
  --env LICHESS_MAIA_MODEL=maia3-5m --env LICHESS_MAIA_MAX_TRAIN=250000 \
  --env LICHESS_MAIA_EPOCHS=5

# 6. Descarga los cinco modelos de jugadas a data/models/ local
mkdir -p data/models
for model in approach1_scratch approach1_weight_ftuning \
             maia3_lora_human maia3_lora_stockfish maia3_pro_elite; do
  colab download -s lichess-train \
    "/content/lichess-chess-games-big-data/data/models/${model}.pt" \
    "data/models/${model}.pt"
done
```

##### Entrenar también los modelos de Visión (YOLO) en la misma sesión GPU

Antes de cerrar `lichess-train` (o en una sesión `--gpu T4` aparte si solo quieres entrenar visión), puedes entrenar el detector de piezas en CUDA con `--device 0` y `--base-model yolo11n.pt` (así Ultralytics descarga el checkpoint base sin depender de Git LFS):

```bash
# 7a. Detector YOLO de piezas físicas (dopaul/chess-pieces-merged -> chess-pieces.pt)
colab exec -s lichess-train --timeout 0 <<'PY'
!python /content/lichess-chess-games-big-data/scripts/train_chess_piece_yolo.py \
  --epochs 50 --device 0 --imgsz 640 --batch 16 --base-model yolo11n.pt
PY

colab download -s lichess-train \
  /content/lichess-chess-games-big-data/data/models/chess-pieces.pt \
  data/models/chess-pieces.pt
```

Si además necesitas reentrenar el modelo YOLO-seg para tablero 2D en pantalla (`screen-chess-pieces-seg.pt`, ya incluido en Git LFS con mAP50 = 1.000 sobre Chess.com Neo y Lichess cburnett), sube tu `data/vision/screen-template.png` (o genéralo antes) y entrena con `yolo11s-seg.pt`:

```bash
# 7b. Opcional · YOLO-seg multi-estilo para pantalla (-> screen-chess-pieces-seg.pt)
colab exec -s lichess-train --timeout 0 <<'PY'
!mkdir -p /content/lichess-chess-games-big-data/data/vision
PY
colab upload -s lichess-train \
  data/vision/screen-template.png \
  /content/lichess-chess-games-big-data/data/vision/screen-template.png

colab exec -s lichess-train --timeout 0 <<'PY'
!python /content/lichess-chess-games-big-data/scripts/train_screen_chess_yoloseg.py \
  --epochs 15 --device 0 --imgsz 640 --batch 16 --base-model yolo11s-seg.pt --force
PY

colab download -s lichess-train \
  /content/lichess-chess-games-big-data/data/models/screen-chess-pieces-seg.pt \
  data/models/screen-chess-pieces-seg.pt
```

Finalmente, **cierra la sesión GPU** para dejar de consumir unidades de cómputo:

```bash
colab stop -s lichess-train
```

*(Comandos útiles de control: `colab sessions`, `colab status -s lichess-train`, `colab stop --all`.)*

#### Paso 3 · Ejecutar el cuaderno 04 y la visión en vivo en local (sin Colab)

Con los modelos ya guardados en `data/models/` y los Parquet en `data/processed/`, **no necesitas Colab para inferencia ni demos**. Continúa en la sección [5. Ejecución local](#5-ejecución-local).

---

### Variables de entorno de los cuadernos

Al ejecutarse como scripts (`python notebooks/...`), los cuadernos leen tamaños, épocas y rutas desde estas variables (todas son opcionales):

| Cuaderno | Variables |
|---|---|
| `01_eda_and_cleaning.py` | `LICHESS_YEAR_FROM`, `LICHESS_YEAR_TO`, `LICHESS_MONTH_FROM`, `LICHESS_MONTH_TO`, `LICHESS_MAX_GAMES`, `LICHESS_MIN_ELO`, `LICHESS_MAX_POSITIONS`, `LICHESS_MAX_EVALS`, `LICHESS_MIN_DEPTH` |
| `02_model_scratch_and_finetune.py` | `LICHESS_MAX_HUMAN`, `LICHESS_MAX_EVAL`, `LICHESS_EPOCHS_STAGE1`, `LICHESS_EPOCHS_STAGE2`, `LICHESS_EPOCHS_LORA`, `LICHESS_LORA_RANK`, `LICHESS_N_FOLDS`, `LICHESS_CV_WEIGHT`, `LICHESS_CV_LORA` |
| `03_maia.py` | `LICHESS_MAIA_MODEL`, `LICHESS_MAIA_MAX_TRAIN`, `LICHESS_MAIA_EPOCHS`, `LICHESS_MAIA_RANK`, `LICHESS_MAIA_LR`, `LICHESS_MAIA_ELO` |
| Todos | `LICHESS_PROJECT_DIR`, `LICHESS_DATA_DIR`, `LICHESS_PROCESSED_DIR`, `LICHESS_MODELS_DIR` |

`LICHESS_PROJECT_DIR` solo hace falta si ejecutas un cuaderno fuera del repositorio (p. ej. otro directorio en Colab). `LICHESS_DATA_DIR` cambia la raíz de datos; `LICHESS_PROCESSED_DIR` y `LICHESS_MODELS_DIR` cambian solo una de las dos carpetas.

Ejemplo de prueba local mínima (unos segundos):

```bash
LICHESS_MAX_HUMAN=2000 LICHESS_MAX_EVAL=2000 LICHESS_EPOCHS_STAGE1=1 \
LICHESS_EPOCHS_STAGE2=1 LICHESS_EPOCHS_LORA=1 LICHESS_N_FOLDS=3 \
LICHESS_CV_WEIGHT=0 LICHESS_CV_LORA=0 \
uv run python notebooks/02_model_scratch_and_finetune.py
```

---

## 5. Ejecución local

Todo lo de esta sección corre localmente (sin Colab) una vez tengas los pesos en `data/models/`.

### 5.1 Cuadernos interactivos (Marimo)

Para comparar todos los checkpoints guardados en `data/models/` (incluidas subcarpetas) sobre cualquier FEN o partida guardada del cuaderno `01`:

```bash
uv run marimo edit notebooks/04_model_playground.py
```

*(Nota: las posiciones de partidas guardadas en `data/processed/positions_games_sample.parquet` pueden haber participado en el entrenamiento; úsalas para inspección visual, no como métrica independiente).*

También puedes abrir los cuadernos de datos y entrenamiento con interfaz interactiva:

```bash
uv run marimo edit notebooks/01_eda_and_cleaning.py
uv run marimo edit notebooks/02_model_scratch_and_finetune.py
uv run marimo edit notebooks/03_maia.py
```

---

### 5.2 Visión en vivo (cámara / pantalla → tablero → FEN → jugada)

El script principal para probar visión + predicción de jugadas al mismo tiempo es [`scripts/live_chess_fen.py`](scripts/live_chess_fen.py). Si ya clonaste el repo y bajaste los pesos con `uv sync` y `git lfs pull`, no necesitas volver a entrenar nada: el script carga solos el modelo de visión (`data/models/screen-chess-pieces-seg.pt`) y los 5 modelos de jugadas entrenados en `data/models/`.

Sobre cada pieza detectada dibuja una **caja con el nombre en español y el porcentaje de confianza** (`peon 97%`, `caballo 97%`, `dama 98%`, etc.; en **cian** las blancas y en **naranja** las negras), opcionalmente su máscara de segmentación, y encima proyecta las flechas con la mejor siguiente jugada según los 5 modelos.

#### Cómo correrlo (comandos listos para usar)

```bash
# 1. Captura directa de tu pantalla (sin webcam, ideal para jugar en Chess.com o Lichess)
uv run python scripts/live_chess_fen.py --source screen

# 2. Webcam apuntando a un celular o a otro monitor
uv run python scripts/live_chess_fen.py

# 3. Probar con una sola captura de pantalla o foto
uv run python scripts/live_chess_fen.py --image ruta/a/captura.png

# 4. Tablero físico 3D con webcam (usa chess-pieces.pt)
uv run python scripts/live_chess_fen.py --mode physical
```

*(Para tablero físico con segmentación: `uv run python scripts/live_chess_fen.py --mode physical --weights data/models/chess-pieces-seg.pt --require-segmentation`.)*

#### Guía rápida para captura directa en pantalla (`--source screen` · 100 % automático)

1. Abre tu partida de **Chess.com** o **Lichess** en un lado de tu pantalla (por ejemplo, en la mitad izquierda) y corre en tu terminal:
   ```bash
   uv run python scripts/live_chess_fen.py --source screen
   ```
2. **Detección automática sin clics ni recuadro verde:**
   - Si tu tablero ya está visible en pantalla, lo detecta solo al instante y abre directamente la ventana compacta **`Chess Assistant | 5 Modelos`** colocada al costado libre (sin tapar tu partida).
   - Si lanzaste el comando desde la terminal tapando el navegador, aparece una tarjetita discreta en la esquina superior derecha (*«Buscando tablero en tu pantalla...»*). En cuanto te cambias a **Chess.com** o **Lichess**, engancha el tablero automáticamente y empieza a mostrar las cajas con porcentaje de cada pieza y las flechas de los 5 modelos.
3. **Mientras juegas:**
   - Si mueves o cambias de tamaño tu navegador, solo pulsa **`r`** para que vuelva a detectar el tablero en automático (o **`c`** si prefieres marcarlo manualmente con un arrastre).
   - **Tip importante:** no pongas la ventana del asistente encima del tablero del navegador para no tapar la captura.
   - **Permiso en macOS:** si la captura sale negra o falla, dale permiso de *Grabación de pantalla* a tu terminal en *Ajustes del Sistema → Privacidad y seguridad*.

#### Usar la cámara del celular en cualquiera de los modelos (Mac + iPhone o Mac + Samsung)

`--camera` funciona con **todos** los modelos y acepta tanto un índice numérico como una URL de video:

- **Mac + iPhone (Continuity Camera) o webcam virtual (Camo / Iriun / DroidCam):**
  ```bash
  uv run python scripts/live_chess_fen.py --list-cameras
  uv run python scripts/live_chess_fen.py --weights data/models/chess-pieces.pt --camera 1 --turn w --castling KQkq
  ```
- **Mac + Samsung / Android (sin drivers en Mac):** macOS no trae Continuity Camera para Android, pero puedes instalar *IP Webcam* o *DroidCam* en el teléfono y pasar la URL directamente:
  ```bash
  uv run python scripts/live_chess_fen.py \
    --weights data/models/chess-pieces.pt \
    --camera http://192.168.1.50:8080/video \
    --turn w --castling KQkq
  ```

#### Modelos dibujados sobre el tablero y teclas de control

Cada modelo encontrado en `data/models/` dibuja su mejor jugada con flecha estilo SeeMate (en L para caballos, con notación algebraica y probabilidad) y aparece en el panel de resultados:

| Modelo | Archivo en `data/models/` | Color de flecha | Tecla |
|---|---|---|---|
| Desde cero | `approach1_scratch.pt` | cian | `1` |
| Ajuste de pesos | `approach1_weight_ftuning.pt` | naranja | `2` |
| Maia-3 humano | `maia3_lora_human.pt` | azul | `3` |
| Maia-3 Stockfish | `maia3_lora_stockfish.pt` | magenta | `4` |
| **Maia-3 Pro/Elite** *(principal)* | `maia3_pro_elite.pt` | verde esmeralda | `5` |

- **Controles con el teclado (dentro de la ventana):**
  - `r`: volver a detectar el tablero automáticamente (tanto en `--source screen` como en webcam).
  - `c`: elegir la zona del tablero manualmente con el mouse (respaldo en `--source screen`) o marcar las 4 esquinas con clic `a8 → h8 → h1 → a1` (en webcam).
  - `v`: cambiar entre vista compacta vertical y vista ancha (en `--source screen`).
  - `t`: cambiar de turno (blancas / negras).
  - `f`: girar el tablero 180° si estás jugando con negras abajo.
  - `k`: cambiar derechos de enroque (`KQkq → KQ → kq → -`; los enroques imposibles se quitan solos si ya se movió el rey o la torre).
  - `m`: prender o apagar el relleno de máscaras de segmentación (las cajas y porcentajes se mantienen visibles).
  - `0` o `1`–`5`: mostrar los 5 modelos al mismo tiempo (`0`) o ver solo un modelo (`1`–`5`).
  - `s`: guardar una imagen con el análisis actual en `data/snapshots/`.
  - `q` o `Esc`: cerrar el programa.
- **Opciones extra de consola:**
  - `--manual-select`: abre el selector manual de arrastre desde el inicio en `--source screen`.
  - `--screen-region x,y,w,h`: fija las coordenadas exactas del tablero sin buscarlo.
  - `--screen-capture` / `--select-region` / `--monitor` / `--region left,top,width,height`: modo alternativo de captura continua de pantalla con `mss`.
  - `--camera <índice o URL>` y `--list-cameras`: elige webcam local, Continuity Camera o stream IP.
  - `--hold-missing 3`: mantiene piezas ya detectadas hasta 3 frames si parpadean (`0` lo desactiva).
  - `--single-window`: muestra una sola ventana en modo cámara.
  - `--image <ruta>` y `--save-output <ruta>`: analiza una sola captura y guarda el resultado.
  - `--move-models <archivos...>`, `--pro-only` o `--no-move-models`: elige qué modelos de jugadas cargar (`--pro-only` usa únicamente `maia3_pro_elite.pt`).
  - `--board-weights`: YOLO-seg opcional con clase `board`/`chessboard` como respaldo.
  - `--imgsz 416`: baja la resolución de inferencia si necesitas más FPS.

> **Notas sobre pesos de visión:**
> - Los pesos deben entrenarse con las 12 clases coloreadas (`w-pawn`/`b-king`, `white_pawn`/`black_king` o equivalentes). Un checkpoint COCO genérico (`yolo*.pt`) **no sirve**.
> - No entrenes YOLO-seg con un dataset solo de cajas: la segmentación requiere polígonos/máscaras por pieza. Para mejorar precisión con tus piezas reales (manos, oclusiones, iluminación), añade fotos anotadas de tu propia cámara o parte de datasets como [Chess Piece Detect en Roboflow Universe](https://universe.roboflow.com/chess-ynmuj/chess-piece-detect).
> - Si te falta `chess-pieces.pt` o `screen-chess-pieces-seg.pt`, entrénalos con la **Ruta B** (local) o la **Ruta C** (Colab) en la sección [4](#4-entrenamiento-y-obtención-de-modelos-3-rutas).

---

### 5.3 Demos heredadas (ArUco y fotos sin ArUco)

Estas utilidades solo localizan y rectifican el tablero (no predicen jugadas; el punto de integración para un clasificador por casilla es `classify_square` en `src/lichess_pipeline/chess_vision.py`). Consulta la documentación detallada en [docs/vision_tecnica_tablero.md](docs/vision_tecnica_tablero.md) o [docs/Documento_Tecnico_Vision_Tablero_Ajedrez.docx](docs/Documento_Tecnico_Vision_Tablero_Ajedrez.docx).

- **Calibración con 4 marcadores ArUco** (`DICT_4X4_50`, IDs 10, 11, 12 y 13 colocados fuera del tablero en orden arriba-izquierda, arriba-derecha, abajo-derecha, abajo-izquierda vistos desde blancas):
  ```bash
  uv run python scripts/generate_aruco_markers.py            # genera PNG en data/aruco_markers/
  uv run python scripts/chessboard_camera_demo.py            # usa --camera 1 --size 800 si aplica
  ```
- **Foto tomada con celular sin ArUco** (clic en las 4 esquinas internas `a8`, `h8`, `h1`, `a1`, Enter para guardar el PNG rectificado, `r` para repetir):
  ```bash
  uv run python scripts/chessboard_photo_demo.py --image /ruta/a/tablero.jpg
  ```
- **Webcam viendo una foto del tablero en un iPhone sin ArUco** (pulsa `c`, haz clic en `a8`, `h8`, `h1`, `a1` y Enter):
  ```bash
  uv run python scripts/chessboard_camera_demo.py --manual-corners
  ```

---

## 6. Explicación técnica del proyecto

El sistema separa de forma modular la **percepción visual** de la **predicción de jugadas**, conectados mediante un contrato único y verificable (una cadena **FEN** válida):

- **Visión por computadora (`src/lichess_pipeline/chess_vision.py`, `app/live_chess_fen.py`):**
  - Localiza automáticamente el tablero (en pantalla o cámara) y aplica una homografía OpenCV para obtener una vista cenital cuadrada (`800×800`) antes de inferir con **YOLO11s-seg** (`screen-chess-pieces-seg.pt`) o **YOLO11n** (`chess-pieces.pt`).
  - La captura e inferencia corren en hilos separados con suavizado temporal (`PieceLabelSmoother`), estabilización de FEN (`FenStabilizer`), saneamiento de enroques (`sanitize_fen_castling`), control de umbral de confianza en vivo (`+`/`-`) y optimización a **TorchScript** (`imgsz=416`, 16.9 FPS en CPU).
- **Predicción de jugadas (`src/lichess_pipeline/model/`, `notebooks/02` y `03`):**
  - Codifica el tablero en tensores `18×8×8` desde la perspectiva del bando al turno y compara cinco modelos: dos basados en `ChessPolicyNet` (~1.22 M parámetros, guardados en `float16` de 2.36 MB: desde cero y ajuste completo) y tres adaptadores LoRA sobre **Maia-3** (`5M` humano, `5M` Stockfish y **`23M` Pro/Elite curado** con Stockfish Multi-PV `depth ≥ 28`, tácticas `≥ 1700` y partidas `Elo ≥ 2350` solo del ganador/tablas).
  - Todas las jugadas ilegales se enmascaran con `python-chess` antes del `softmax`, garantizando salidas 100 % legales.
- **Documentación detallada:** Consulta [`docs/datasheet.md`](docs/datasheet.md), [`docs/interpretabilidad.md`](docs/interpretabilidad.md), [`docs/robustez_y_despliegue.md`](docs/robustez_y_despliegue.md), [`docs/costos.md`](docs/costos.md) y las fichas individuales en [`docs/models/`](docs/models/).

---

## 7. Limitaciones y ética

- **Limitaciones técnicas:**
  - En visión 2D/3D, oclusiones opacas directas (manos, cursores o ventanas encima del tablero) y reflejos intensos pueden provocar omisiones puntuales (6 errores de 1,604 piezas en la prueba OOD; mitigados con `--hold-missing 3`, `FenStabilizer` y ajuste interactivo `+/-`).
  - La visión no puede inferir derechos históricos de enroque ni captura al paso a partir de un solo cuadro (se gestionan con la tecla `k` y `sanitize_fen_castling`).
  - Los modelos `ChessPolicyNet` (`64×64`) promocionan peones por defecto a dama; solo los adaptadores Maia-3 (4,352 clases) distinguen subpromociones.
- **Uso ético y privacidad:**
  - Todo el procesamiento de cámara y pantalla ocurre **100 % en local** sin enviar imágenes a servidores externos ni almacenar datos personales (PII).
  - La herramienta es estrictamente educativa y no debe emplearse para hacer trampa en partidas competitivas en línea. Detalles completos en [`MODEL_CARD.md`](MODEL_CARD.md) y [`docs/informe_etico.pdf`](docs/informe_etico.pdf).

---

## 8. Uso de IA generativa y créditos

- **Uso de IA generativa:** Se utilizaron asistentes de codificación basados en LLM (Claude Code / GitHub Copilot / Antigravity) como apoyo para estructuración de código auxiliar, pruebas unitarias (`pytest`), automatización de scripts de evaluación y redacción/organización de documentación técnica. Todo el diseño experimental, entrenamientos, métricas y verificación final fueron ejecutados y validados por el equipo.
- **Créditos y licencias de terceros:**
  - [Lichess Open Database](https://database.lichess.org/) (CC0 1.0)
  - [`dopaul/chess-pieces-merged`](https://huggingface.co/datasets/dopaul/chess-pieces-merged) (CC BY 4.0)
  - [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), [OpenCV](https://opencv.org/), [PyTorch](https://pytorch.org/), [`python-chess`](https://python-chess.readthedocs.io/) y [Maia-3](https://github.com/CSSLab/maia3) (CSSLab, Universidad de Toronto, AGPL-3.0).
  - Código propio bajo licencia MIT ([`LICENSE`](LICENSE)).
