# Model Card — `approach1_scratch.pt` (ChessPolicyNet · Entrenado desde cero)

## 1. Detalles del modelo
- **Archivo:** `data/models/approach1_scratch.pt` (2.36 MB en `float16`, versionado con Git LFS)
- **Tipo / Arquitectura:** Red convolucional residual (`ChessPolicyNet`, 4 bloques residuales `3×3`, 128 canales) con cabeza espacial factorizada (`SpatialMoveHead`, 4,096 clases `origen → destino`)
- **Parámetros:** 1,224,448 (~1.22 M)
- **Entrada:** Posición FEN codificada en tensor canónico `18 × 8 × 8` desde la perspectiva del jugador al turno (si mueven negras, se refleja tablero y jugada)
- **Salida:** Distribución de probabilidad sobre jugadas legales en formato UCI (enmascaramiento estricto con `python-chess`, `-1e9` antes de `softmax` → 100 % jugadas legales por construcción)
- **Script de entrenamiento:** `notebooks/02_model_scratch_and_finetune.py`
- **Semilla:** `42`
- **Licencia:** MIT

## 2. Uso previsto y usos no previstos
- **Uso previsto:** Sugerencia educativa de jugadas humanas de nivel club/maestro (Elo ≥ 1900) a partir de posiciones FEN detectadas por el módulo de visión o ingresadas en `app/04_model_playground.py`.
- **Usos no previstos:** Asistencia no autorizada durante partidas competitivas o clasificatorias en línea (trampa en Chess.com / Lichess), ni análisis de profundidad táctica equivalente a un motor de fuerza Gran Maestro.

## 3. Datos de entrenamiento y evaluación
- **Fuente:** Partidas estándar clasificatorias de Lichess (`database.lichess.org`, CC0 1.0), 36 meses (`2023-01` a `2025-12`).
- **Filtrado:** Ambos jugadores Elo ≥ 1900, sin Bullet/UltraBullet, `Termination == "Normal"`, `num_plies >= 10`.
- **Volumen:** 58,122 partidas limpias → **3,855,929 posiciones humanas**.
- **Partición sin fuga:** 80 % desarrollo / 20 % prueba intacta (`774,867` posiciones de `11,624` partidas no vistas), agrupada estrictamente por `game_id` + validación cruzada de 5 particiones.

## 4. Métricas de evaluación (Holdout Test, n = 20,000, `seed=42`)
| Conjunto de prueba | Top-1 Accuracy | Top-3 Accuracy | Cross-Entropy Loss |
|---|---:|---:|---:|
| **Human Test (partidas no vistas)** | **46.79 %** | **74.94 %** | **1.6902** |
| **Stockfish Test (profundidad ≥ 20)** | 37.12 % | 65.30 % | 2.1096 |

- **Top-3 en posición inicial:** `e2e4` (54.7 %), `d2d4` (29.0 %), `c2c4` (5.3 %).

## 5. Limitaciones, sesgos y mitigaciones
- **Sesgos identificados:** Sesgo hacia aperturas populares en ajedrez rápido/blitz en línea (`180+0`, `300+0`) y jugadores de 1900–2200 Elo.
- **Limitaciones técnicas:** La codificación `64 × 64` no distingue subpromociones (promociona automáticamente a dama `"q"`); no realiza búsqueda de árbol (solo política de 1 paso).
- **Mitigaciones:** Enmascaramiento determinista de legalidad con `python-chess`; comparación lado a lado con los modelos ajustados a Stockfish y Maia-3 para reducir sesgo de un solo estilo.
