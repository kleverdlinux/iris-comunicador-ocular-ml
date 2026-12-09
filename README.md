# IRIS · Sistema de Rastreo Ocular y Comunicación Asistida con la Mirada (`PIAD-528`)

Proyecto final para **SENATI – CFP Arequipa–Puno (Semestre V)**  
**Carrera:** Ingeniería de Software con Inteligencia Artificial  
**Curso:** `PIAD-528` – Taller de Desarrollo de Aplicaciones con Machine Learning

### Integrantes del Grupo
| N.° | Apellidos y Nombres |
| :---: | :--- |
| 01 | Apaza Quispe, Kleverd Gabriel |
| 02 | Apaza Yanqui, Gustavo Edwar |
| 03 | Cansaya Mamani, Luis Fernando |
| 04 | Mamani Qquelcca, Vladimir Pedro |
| 05 | Tejada Fernández, Michel Enrique |

---

## Resultados Oficiales Entrenados en Google Colab (`modelos/metricas_entrenamiento.json`)
- **Dataset Propio:** `2,527` muestras capturadas (`486` rasgos faciales 3D, `25` objetivos `5×5` en `1920×1080`) → **`2,393` muestras limpias** tras filtrar nulos y el `5%` más atípico por punto (partición estratificada `70 / 15 / 15`).
- **Modelo Ganador:** **Ensamble Híbrido** (`35% Regresión Ridge L2 + 65% Red Neuronal Keras Sequential`)
- **$R^2$ Promedio (Test):** **`0.9959`** (`R² X = 0.9940`, `R² Y = 0.9978`)
- **MSE / RMSE / MAE:** `0.000360` / `0.01897` / `0.01313`
- **Error Espacial en `1920×1080`:** **`35.35 px`** (mediana `26.85 px`, `1.60%` de la pantalla)
- **Acierto en Botón Accesible (`160 px`):** **`99.72%`** | **Simulador Comunicador 6 Botones:** **`97.57%`**
- **Explicabilidad Anatómica (XAI · 486 rasgos):** Ojos explican **`96.3%`** del eje X (`OD 50.3%`, `OI 46.0%`) y **`95.9%`** del eje Y (`OD 48.1%`, `OI 47.8%`).
- **Latencia Edge TensorFlow Lite (`.tflite`):** **`0.158 ms/inferencia`**

---

## Cómo iniciar la aplicación en Windows

- **Opción rápida (1 doble clic):** ejecuta `INICIAR_COMUNICADOR.bat`.
- **Desde PowerShell:**
  ```powershell
  .\.venv\Scripts\python.exe app_comunicador_ocular.py
  ```
Se abrirá automáticamente la aplicación local (`http://127.0.0.1:8765`). Pulsa **`F11`** para pantalla completa (`1920×1080`). Durante la cuenta regresiva inicial de **10 segundos**, acomoda tu postura frente a la cámara o pulsa **`Calibrar 20 s`** (`C`).

---

## Instalación reproducible en otra PC (Windows + Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Luego inicia `INICIAR_COMUNICADOR.bat`, pulsa **`F11`** y ejecuta **`Calibrar 20 s`** (`C`) para adaptar el cursor al usuario y a la iluminación actual (`modelos/calibracion_en_vivo.pkl`).

---

## Características de la Interfaz (`4×2`) y Atajos

- **6 Tableros Temáticos / 42 Frases con Voz Neuronal Offline (`web/audio/`):** *Necesidades Básicas*, *Salud y Bienestar*, *Familia y Emociones*, *Entorno y Confort*, *Conversación y Respuestas* y *Saludos y Ocio* (7 frases por vista + tarjeta **`MÁS FRASES`**, voz `es-ES-AlvaroNeural`, tasa `-5%`, tono `-7 Hz`).
- **Control Biométrico EAR sin "Toque de Midas":** parpadeo natural (~`0.15 s`) ignorado; cierre ocular firme (**`≥ 0.42 s`**) dispara clic + audio; **doble parpadeo rápido** (`0.14–1.05 s`, enfriamiento `1.60 s`) pausa o reanuda el seguimiento congelando la inercia de Kalman.
- **Motor HD y Filtro Espacial:** `CameraEnhancer` (`1280×720 → 960×720`, Gamma adaptativa `< 115`, `CLAHE` en canal `L` de `LAB`, `Unsharp Mask`) + `PixelKalmanEMASmoother` (mediana `5` cuadros, límite `210 px`, zona muerta `≤ 16 px`).
- **Privacidad 100% Local:** procesa video exclusivamente en memoria RAM (`127.0.0.1`) sin subir ni almacenar imágenes faciales (cumple **Ley N.° 29733**).
- **Atajos de teclado:**
  - **`F11`**: Pantalla completa.
  - **`C`**: Calibración adaptativa en vivo (`13` puntos en `~20 s` con `GroupKFold` y descarte del `25%` atípico).
  - **`Tab`**: Cambiar entre los `6` tableros de frases.
  - **`Espacio`**: Pausar / reanudar seguimiento ocular.
  - **`H`**: Mostrar u ocultar mapa de calor de mirada en vivo.
  - **`M`**: Abrir panel de métricas de Colab, selector de cámara (`0–5`), suavizado `Kalman/EMA` y botón **Borrar calibración guardada**.
  - **`T`**: Activar / desactivar modo simulación con mouse.

---

## Estructura del Proyecto
- `colab/entrenamiento_rastreo_ocular.ipynb` — Pipeline completo en Google Colab (`HT-01` a `HT-04`): limpieza, `PCA`/`K-Means`, `5` modelos ML, `XAI` y exportación portable.
- `core/motor_ocular.py` — `CameraEnhancer`, `ColabHybridPredictor`, `LiveCalibrationPredictor` (`13` puntos), `PixelKalmanEMASmoother` y `DoubleBlinkTracker` (`EAR`).
- `tools/capturar_dataset_ocular.py` — Capturador guiado de `25` puntos (`5×5`) para generar `dataset/dataset_ocular.csv` con validación local `5-Fold CV`.
- `app_comunicador_ocular.py` — Servidor local `FastAPI` + `WebSocket /ws/gaze` (`30 Hz`) + `MJPEG` (`/api/video_feed`) + `/api/tts` offline.
- `web/` (`index.html`, `styles.css`, `app.js`, `audio/`) — Interfaz accesible `4×2`, franja central segura, panel `M`, mapa de calor `H` y `42` audios `.mp3` offline.
- `modelos/` — Artefactos entrenados (`modelo_mirada.keras`, `modelo_mirada.tflite`, `modelo_ridge_iris.pkl`, `modelo_ridge_pesos.json`, `scaler_params.json`, `tfjs_mirada_weights.json`, `metricas_entrenamiento.json`, `calibracion_en_vivo.pkl`, `dashboard_interactivo.html`).
- `graficas/informe_comparativa_y_espacial.png` — Figura comparativa de `R²` y precisión espacial 2D (`300 dpi`).
- `INICIAR_COMUNICADOR.bat` y `requirements.txt` — Lanzador rápido en Windows y dependencias `Python 3.12`.
