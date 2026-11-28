# Informe Ético, Limitaciones y Uso Responsable (`informe_etico`)

**Proyecto:** Sistema de Visión por Computadora y Análisis de Ajedrez en Tiempo Real  
**Institución:** Universidad de Guadalajara — Centro Universitario de Guadalajara (CUGDL)  
**Licenciatura en Inteligencia Artificial y Ciencia de los Datos (LIACD)**

---

## 1. Propósito y usos previstos
El sistema está diseñado como una **herramienta educativa, de accesibilidad y digitalización de partidas**:
- Permitir a estudiantes y clubes de ajedrez convertir un tablero físico o digital en notación estándar **FEN** en tiempo real.
- Visualizar y comparar cómo distintos modelos de inteligencia artificial (entrenamiento desde cero, ajuste completo, LoRA y Maia-3) evalúan una misma posición.
- Facilitar el registro automático de partidas presenciales (OTB) para análisis posterior sin requerir tableros electrónicos costosos (DGT, ~$600–$1,000 USD).

## 2. Usos no previstos y riesgos éticos principales

### 2.1 Riesgo de trampa en ajedrez competitivo (Fair Play)
- **Riesgo:** Dado que `app/live_chess_fen.py --source screen` puede capturar un tablero en pantalla y proyectar la mejor jugada sugerida, un usuario malintencionado podría emplearlo durante partidas clasificatorias en Chess.com, Lichess o torneos en línea, violando los términos de servicio y el espíritu deportivo.
- **Mitigaciones concretas implementadas:**
  1. **Declaración explícita de uso educativo y no competitivo** en el `README.md`, en `MODEL_CARD.md` y en cada ficha individual en `docs/models/`.
  2. **Diseño orientado a aprendizaje y transparencia:** la aplicación no oculta su ventana ni automatiza clics/jugadas (no existe ningún módulo de *auto-move* ni interacción con el navegador); muestra múltiples modelos en desacuerdo/consenso para fomentar la comprensión conceptual en lugar de obediencia ciega.
  3. **Recomendación operativa:** utilizar `--source screen` exclusivamente sobre tableros de análisis, estudios, partidas ya finalizadas o contra bots locales.

### 2.2 Privacidad y datos personales (PII)
- **Evaluación:** Los conjuntos de datos de entrenamiento (`screen-chess-seg`, `dopaul/chess-pieces-merged`) contienen únicamente tableros y piezas de ajedrez, sin rostros ni datos personales identificables.
- **Riesgo en ejecución en vivo:** Al usar `--source screen` o webcam, la captura podría contener incidentalmente otras ventanas o personas en el entorno.
- **Mitigaciones concretas implementadas:**
  1. **Procesamiento 100 % local (en memoria):** ningún fotograma de pantalla ni de cámara se envía a servidores externos ni se almacena automáticamente en disco (solo se guarda un recorte del tablero si el usuario pulsa explícitamente la tecla `s`).
  2. **Recorte inmediato al tablero:** el pipeline localiza la región 8×8 y descarta el resto de la pantalla antes de la inferencia.

### 2.3 Sesgos identificados en datos y modelos
1. **Sesgo de diseño de piezas y temas visuales:** Los modelos 2D están optimizados para Chess.com Neo y Lichess `cburnett` (8 temas); tableros con paletas oscuras extremas, alto contraste o sprites no estándar sufren caída de desempeño (cuantificada en `eval/auditoria_subgrupos.ipynb`).
2. **Sesgo en piezas físicas 3D:** `dopaul/chess-pieces-merged` está dominado por piezas estilo Staunton; juegos decorativos o iluminación con reflejos especulares incrementan omisiones y confusiones rey/dama.
3. **Sesgo de nivel de juego (Elo ≥ 1900):** Los modelos de jugadas reflejan decisiones de jugadores avanzados, que pueden resultar difíciles de interpretar para principiantes.
4. **Mitigaciones concretas:**
   - Aumento de datos multi-tema y *alpha matting* sin halo en 2D; reparación de 64 etiquetas rotadas y balanceo de clases (`CLASS_COPY_MULTIPLIER`) en 3D.
   - Control de umbral de confianza en tiempo real (`+`/`-`), calibración manual de respaldo (`c`) y aviso explícito en español cuando el FEN no es válido o no hay detecciones.

## 3. Licencias y propiedad intelectual
- El código propio se publica bajo licencia **MIT** (`LICENSE`).
- Los datasets de terceros conservan sus licencias originales y atribución: Lichess (`CC0 1.0`), `dopaul/chess-pieces-merged` (`CC BY 4.0`) y la dependencia opcional `maia3` (`AGPL-3.0`).
