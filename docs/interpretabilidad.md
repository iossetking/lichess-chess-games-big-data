# Interpretabilidad y Análisis de Errores (`interpretabilidad.md`)

Este documento presenta el análisis de interpretabilidad del modelo principal de segmentación (`screen-chess-pieces-seg.pt`) y el análisis de errores reales en el conjunto fuera de distribución (criterio **D3**).

---

## 1. Interpretabilidad del modelo de visión

Para verificar que `screen-chess-pieces-seg.pt` (`YOLO11s-seg`) basa sus decisiones en la **geometría real de las piezas** y no en artefactos del color de la casilla o fondo, aplicamos dos técnicas complementarias (reproducibles mediante `eval/run_vision_eval.py`):

1. **Inspección de máscaras de segmentación por instancia:** Las máscaras predichas ajustan con precisión la silueta real de cada pieza sobre tableros de distintos temas (**Mask IoU = 0.9261**, **Mask Dice = 0.9616** en ID; **Mask IoU = 0.9275**, **Mask Dice = 0.9622** en OOD), demostrando que la red separa el objeto del fondo de la casilla.
2. **Mapa de sensibilidad a oclusión (Occlusion Sensitivity):** Deslizamos un parche neutro `7 × 7` sobre la caja de una pieza de alta confianza y medimos la caída de probabilidad (`Δ Confianza`) para la clase correcta. Los picos de sensibilidad se concentran sobre rasgos diagnósticos clave (la corona/cruz del rey, las almenas de la torre o el perfil del caballo) y son mínimos sobre los píxeles de fondo de la casilla.

![Interpretabilidad: máscaras de segmentación y sensibilidad a oclusión](figuras/interpretability_overlays.png)

Además, el pipeline separa deliberadamente la **geometría determinista** (homografía OpenCV y partición exacta `8×8` en `src/lichess_pipeline/chess_vision.py`) de la **percepción neuronal** (YOLO), y expone en vivo la caja, etiqueta y porcentaje de confianza de cada pieza (`app/live_chess_fen.py`) junto con el FEN resultante.

---

## 2. Análisis de errores reales (Criterio D3 · 6 errores agrupados por tipo)

Al evaluar `screen-chess-pieces-seg.pt` sobre **60 tableros fuera de distribución (1,604 piezas)** repartidos en 4 perturbaciones extremas (`unseen_theme`, `low_light_noise`, `blur_jpeg`, `occlusion_glare`), el modelo obtuvo **0 errores** en temas nuevos, baja luz/ruido y compresión JPEG/blur, y concentró sus **6 errores totales** en el subgrupo `occlusion_glare` (oclusión sólida superpuesta + reflejo especular diagonal):

![Análisis de 6 errores reales en conjunto OOD](figuras/error_analysis_grid.png)

### Tabla de errores reales agrupados por tipo e hipótesis de causa

| # | Tipo de error | Subgrupo OOD | Clase real | Predicción | Confianza | Hipótesis de causa raíz | Mitigación implementada / propuesta |
|---|---|---|---|---|---:|---|---|
| **1** | **Omisión por oclusión directa** | `occlusion_glare` | `black-knight` | `ninguna` | 0 % | Un bloque opaco (simulando cursor o ventana superpuesta) cubre la mayor parte de la silueta del caballo, rompiendo el contorno distintivo. | Auto-colocación de la ventana asistente fuera del tablero (`compute_assistant_window_pos`) y retención temporal `--hold-missing 3`. |
| **2** | **Falso positivo en borde de oclusión** | `occlusion_glare` | `vacio` | `white-pawn` | 90.7 % | El contraste abrupto entre el parche oscuro de oclusión y el brillo especular adyacente crea una silueta redondeada parecida a un peón blanco. | Subir el umbral de confianza en vivo con `+` y usar `FenStabilizer` (exige 2+ frames estables) para filtrar falsos positivos transitorios. |
| **3** | **Omisión de pieza clave (rey)** | `occlusion_glare` | `white-king` | `ninguna` | 0 % | El reflejo especular intenso sobre casilla clara lava los bordes blancos del rey, reduciendo el contraste de su corona por debajo del umbral `conf=0.25`. | `validate_fen_position()` detecta inmediatamente la falta del rey blanco y bloquea sugerencias inválidas; el usuario puede bajar umbral con `-`. |
| **4** | **Omisión parcial de peón** | `occlusion_glare` | `white-pawn` | `ninguna` | 0 % | Combinación de oclusión en la base y reflejo en la parte superior del peón blanco. | `--hold-missing 3` mantiene la pieza durante oclusiones breves (p. ej. paso del mouse o mano). |
| **5** | **Omisión de caballo blanco** | `occlusion_glare` | `white-knight` | `ninguna` | 0 % | Oclusión parcial que elimina la cabeza del caballo, principal rasgo discriminativo según el mapa de sensibilidad. | Aumentar el dataset sintético con parches de oclusión parcial (*Cutout / Random Erasing*) en una futura versión. |
| **6** | **Falso positivo de confianza media** | `occlusion_glare` | `vacio` | `white-pawn` | 55.8 % | Borde del oclusor recortando una esquina de casilla clara bajo deslumbramiento, generando una detección espuria de confianza moderada. | Ajustar el umbral interactivo (`+`) a `0.60–0.65` elimina inmediatamente este falso positivo sin afectar piezas limpias (>95 %). |

### Resumen de hallazgos en 3D físico (`data/models/chess-piece-shapes-report.json`)
En tableros físicos 3D, el análisis previo de errores reveló que el principal origen de omisiones (**36.1 %** de piezas perdidas en `v1`) no era la red sino **64 imágenes con etiquetas rotadas 90°** en `dopaul/chess-pieces-merged`. Tras reparar la orientación (`v2`), el recall subió a **96.9 %**, quedando como error residual principal la confusión ocasional `queen ↔ king` en ángulos muy bajos, mitigada con el clasificador de recortes Etapa 2 (`chess-piece-classifier.pt`, Top-1 **99.29 %**).
