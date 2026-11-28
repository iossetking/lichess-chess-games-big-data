# Análisis de Costos de Entrenamiento, Almacenamiento y Despliegue (`costos.md`)

Este documento resume los costos reales de cómputo, almacenamiento y operación del sistema de visión por computadora (y su integración local con los modelos de predicción de jugadas).

## 1. Costo de entrenamiento (Modelos de Visión)

| Modelo | Hardware usado | Tiempo de entrenamiento | Costo estimado (USD) | Notas |
|---|---|---:|---:|---|
| `screen-chess-pieces-seg.pt` (`YOLO11s-seg`, 15 épocas, 2,000 tableros) | Google Colab GPU T4 (nivel gratuito / Pro) | ~12 min | **$0.00** (tier gratuito) / ~$0.08 USD equiv. | Generación sintética local en CPU < 1 min |
| `chess-pieces.pt` (`YOLO11n`, 50 épocas, 363 fotos) | Apple Silicon MPS local / Colab T4 | ~10 min | **$0.00** (hardware local) | Consumo eléctrico < 0.01 kWh |
| `chess-piece-shapes-v2.pt` (`YOLO11s`, 80 épocas, 634 imgs) | Apple Silicon MPS local | **49.04 min** (medido en reporte JSON) | **$0.00** (hardware local) | Incluye preparación y reparación de orientación |
| `chess-piece-classifier.pt` (`YOLO11s-cls`, 20 épocas, 32,765 recortes) | Apple Silicon MPS local | ~18 min | **$0.00** (hardware local) | Clasificador ligero Etapa 2 |
| **Total Visión por Computadora** | Local (Mac Apple Silicon) + Colab T4 | **~1.5 horas** | **$0.00 USD directos** | 100 % reproducible sin infraestructura de nube paga |

## 2. Costo de almacenamiento y transferencia

| Recurso | Tamaño en disco | Estrategia de versionado | Costo |
|---|---:|---|---|
| Pesos de visión (`screen-chess-pieces-seg.pt`, `chess-pieces.pt`, etc.) | ~59.4 MB (modelos activos) | Git LFS (incluido en cuota gratuita de GitHub) | $0.00 |
| Pesos de predicción de jugadas (5 modelos `.pt` en `float16` / LoRA) | **8.72 MB** totales | Git LFS | $0.00 |
| Datasets crudos/sintéticos (`data/vision/`, `data/processed/`) | ~400–600 MB locales | Excluidos de Git (`.gitignore`); regenerables por script | $0.00 |

## 3. Costo de inferencia y despliegue en tiempo real
- **Arquitectura elegida:** Inferencia **100 % local (edge / laptop)** mediante Python + OpenCV + PyTorch/Ultralytics (`app/live_chess_fen.py`).
- **Costo operativo mensual (API / servidores):** **$0.00 USD/mes**. No depende de APIs pagas ni envío de video a servidores externos, eliminando costos de ancho de banda y riesgos de privacidad.
- **Comparación frente a alternativa en nube:** Enviar flujo de video a 15 FPS a una instancia GPU dedicada (`g4dn.xlarge` en AWS ≈ $0.526/h) costaría ~$380 USD/mes por usuario activo 24/7 y añadiría 80–200 ms de latencia de red. La ejecución local ofrece menor latencia y costo marginal cero.
