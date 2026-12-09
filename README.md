# IRIS · Sistema de Rastreo Ocular y Comunicación Asistida con Machine Learning (`PIAD-528`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kleverdlinux/iris-comunicador-ocular-ml/blob/main/colab/entrenamiento_rastreo_ocular.ipynb)

Proyecto final desarrollado para **SENATI – CFP Arequipa–Puno (Semestre V)**  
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

## 1. ¿Qué es IRIS?
**IRIS** es una aplicación local de **comunicación aumentativa y alternativa (CAA)** basada en **Visión Artificial y Machine Learning** que permite a personas con discapacidad motora severa o pérdida del habla (como pacientes con ELA, parálisis cerebral o secuelas de ACV) seleccionar frases y expresarse con voz clara en español usando **únicamente la mirada y una cámara web HD estándar**, sin hardware infrarrojo costoso ni conexión a internet durante su uso diario.

### Objetivo General
Diseñar, entrenar e implementar una plataforma de rastreo ocular de bajo costo, alta precisión espacial y ejecución 100% local en PC/laptop (entrenada en **Python + Google Colab** y desplegada con **FastAPI + WebSocket a 30 Hz**), eliminando los falsos clics (*Toque de Midas*) y protegiendo la privacidad biométrica del usuario.

### Logros Principales
- **Precisión sub-botón validada:** modelo **Ensamble Híbrido** (`35% Ridge L2 + 65% Keras Sequential`) con **$R^2 = 0.9959$**, error medio de **`35.35 px`** en pantalla `1920×1080` y **`99.72%`** de acierto dentro de radio `160 px`.
- **Inferencia Edge en tiempo real:** exportación portable a TensorFlow Lite (`.tflite`) con **`0.158 ms`** por inferencia y transmisión WebSocket estable a **`30 Hz`** (`33.3 ms`).
- **Control biométrico sin falsos clics:** separación por apertura ocular (`EAR`) entre parpadeo natural ignorado (`~0.15 s`), cierre firme de selección (`≥ 0.42 s`) y doble parpadeo para pausar/reanudar sin manos.
- **Adaptabilidad y privacidad total:** mejora visual en baja luz (`CameraEnhancer`), calibración personal de `13` puntos en `~20 s` (`GroupKFold`), **`42` audios MP3 offline** (`es-ES-AlvaroNeural`) y procesamiento exclusivamente en memoria RAM (`127.0.0.1`, conforme a la **Ley N.° 29733**).

---

## 2. Resultados Oficiales (Google Colab)

### Resumen del Modelo Ganador (`modelos/metricas_entrenamiento.json`)
| Indicador | Resultado Oficial | Detalle Técnico |
| :--- | :---: | :--- |
| **Dataset Propio** | `2,527 → 2,393` muestras | `486` rasgos faciales 3D · `25` objetivos (`5×5`) · limpieza `5%` atípicos · split `70/15/15` |
| **Modelo Ganador** | **Ensamble Híbrido** | Fusión óptima `35% Ridge L2 + 65% Keras Sequential` |
| **$R^2$ Promedio (Test)** | **`0.9959`** | `R² X = 0.9940` · `R² Y = 0.9978` |
| **MSE / RMSE / MAE** | `0.000360` / `0.01897` / `0.01313` | Evaluado sobre coordenadas normalizadas `[0, 1]` |
| **Error Espacial (`1920×1080`)** | **`35.35 px`** | Mediana `26.85 px` (`1.60%` de la diagonal de pantalla) |
| **Acierto en Botón (`160 px`)** | **`99.72%`** | Exactitud en simulador de comunicador de 6 botones: **`97.57%`** |
| **Latencia Edge (`.tflite`)** | **`0.158 ms`** | Equivalencia numérica frente a Keras (`diff max ~10⁻⁷`) |

### Comparativa de los 5 Modelos Evaluados
| Ranking / Modelo | $R^2$ Promedio | RMSE | Error Medio (px) | Acierto Botón 160 px |
| :--- | :---: | :---: | :---: | :---: |
| **1. Ensamble Híbrido (Ridge 35% + Sequential 65%)** | **`0.9959`** | **`0.01897`** | **`35.35 px`** | **`99.72%`** |
| 2. Red Neuronal Keras Sequential (`128/64 + BN + Dropout`) | `0.9951` | `0.02085` | `37.84 px` | `98.33%` |
| 3. Regresión Lineal Múltiple | `0.9942` | `0.02272` | `45.32 px` | `99.72%` |
| 4. Regresión Ridge L2 (`α = 0.1`, `5-Fold CV`) | `0.9937` | `0.02362` | `47.32 px` | `98.61%` |
| 5. Red Neuronal Keras Functional (`Wide & Deep`) | `0.9904` | `0.02911` | `54.33 px` | `96.66%` |

### Explicabilidad Anatómica XAI (`modelos/modelo_ridge_pesos.json` · 486 Rasgos)
| Región Anatómica | Rasgos | Contribución Eje X | Contribución Eje Y |
| :--- | :---: | :---: | :---: |
| **Ojo Derecho** | `228` | `50.3%` | `48.1%` |
| **Ojo Izquierdo** | `228` | `46.0%` | `47.8%` |
| **Anclas Faciales** | `27` | `3.6%` | `3.9%` |
| **Pose de Cabeza (Yaw/Pitch/Roll)** | `3` | `0.1%` | `0.2%` |
| **Dominancia Ocular Total (OI + OD)** | **`456`** | **`96.3%`** | **`95.9%`** |

![Comparativa de Modelos y Precisión Espacial 2D](graficas/informe_comparativa_y_espacial.png)

---

## 3. Arquitectura del Sistema (3 Capas)

IRIS desacopla el entrenamiento científico en la nube de la inferencia asistiva local en tiempo real:

```text
[CAPA 1: ADQUISICIÓN Y ENTRENAMIENTO ML (Python + Google Colab)]
  tools/capturar_dataset_ocular.py (25 pts, 486 rasgos) -> dataset/dataset_ocular.csv
  colab/entrenamiento_rastreo_ocular.ipynb (PCA/K-Means, 5 modelos, XAI) -> modelos/ (.keras, .tflite, JSON)
                                            │
                                            ▼
[CAPA 2: MOTOR OCULAR EN VIVO Y BACKEND LOCAL (Python + FastAPI)]
  core/motor_ocular.py: CameraEnhancer (960×720, Gamma+CLAHE) -> MediaPipe (486 rasgos)
                        -> Ensamble Híbrido / LiveCalibration (13 pts, GroupKFold)
                        -> PixelKalmanEMASmoother (≤16 px) + DoubleBlinkTracker (EAR 0.42 s)
  app_comunicador_ocular.py: FastAPI + WebSocket /ws/gaze (30 Hz) + MJPEG + /api/tts
                                            │
                                            ▼
[CAPA 3: INTERFAZ WEB ACCESIBLE Y VOZ OFFLINE (HTML5 / CSS3 / JS)]
  web/: Comunicador 4×2 (6 tableros · 42 audios MP3 offline) + Franja central segura
        + Calibración guiada (C) + Mapa de calor (H) + Panel de métricas Colab y ajustes (M)
```

---

## 4. Estructura del Proyecto

```text
iris-comunicador-ocular-ml/
├── colab/
│   └── entrenamiento_rastreo_ocular.ipynb   # Pipeline Colab: limpieza, PCA/K-Means, 5 modelos ML y XAI
├── core/
│   ├── __init__.py                          # Inicialización del paquete del motor ocular
│   └── motor_ocular.py                      # MediaPipe 486 rasgos, Ensamble, Kalman/EMA, EAR y Calibración 13p
├── dataset/
│   └── dataset_ocular.csv                   # Dataset propio: 2,527 filas brutas / 2,393 limpias (486 rasgos)
├── graficas/
│   └── informe_comparativa_y_espacial.png   # Gráfica comparativa de R² y dispersión espacial 2D (300 dpi)
├── modelos/
│   ├── calibracion_en_vivo.pkl              # Perfil adaptativo personal de 13 puntos guardado en disco
│   ├── dashboard_interactivo.html           # Dashboard interactivo Plotly (XAI, radar, matriz de confusión)
│   ├── metricas_entrenamiento.json          # Ranking oficial de los 5 modelos (R² 0.9959, 35.35 px, 99.72%)
│   ├── modelo_mirada.keras                  # Red Neuronal Keras Sequential entrenada en Google Colab
│   ├── modelo_mirada.tflite                 # Modelo cuantizado Edge TensorFlow Lite (latencia 0.158 ms)
│   ├── modelo_ridge_iris.pkl                # Modelo Regresión Ridge L2 serializado (Scikit-learn)
│   ├── modelo_ridge_pesos.json              # Coeficientes e interceptos Ridge + peso del ensamble (35%)
│   ├── scaler_params.json                   # Parámetros StandardScaler (mean y scale de los 486 rasgos)
│   └── tfjs_mirada_weights.json             # Pesos portables de capas Dense/BatchNorm de la red neuronal
├── tools/
│   └── capturar_dataset_ocular.py           # Capturador guiado 25 puntos (5×5) y validación local 5-Fold CV
├── web/
│   ├── audio/                               # 42 archivos .mp3 offline (voz neuronal es-ES-AlvaroNeural)
│   ├── app.js                               # Cliente WebSocket 30 Hz, 6 tableros, cierre 0.42 s y mapa de calor
│   ├── index.html                           # Interfaz accesible 4×2, franja central segura y panel Métricas (M)
│   └── styles.css                           # Estilos de alto contraste (claro/oscuro), animaciones SVG y modales
├── app_comunicador_ocular.py                # Servidor backend FastAPI + WebSocket /ws/gaze + MJPEG + /api/tts
├── INICIAR_COMUNICADOR.bat                  # Lanzador rápido de 1 doble clic en Windows (app escritorio local)
├── README.md                                # Documentación técnica, resultados y guía de uso
└── requirements.txt                         # Dependencias Python 3.12 (numpy<2, mediapipe, eyetrax, fastapi)
```

---

## 5. Instalación y Ejecución Rápida (Windows · Python 3.12)

### Instalación reproducible
```powershell
git clone https://github.com/kleverdlinux/iris-comunicador-ocular-ml.git
cd iris-comunicador-ocular-ml
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Inicio de la aplicación
- **Modo rápido:** doble clic en `INICIAR_COMUNICADOR.bat`.
- **Desde PowerShell:** `.\.venv\Scripts\python.exe app_comunicador_ocular.py`

### Controles y Atajos de Teclado
| Tecla / Control | Función |
| :---: | :--- |
| **`F11`** | Activar / salir de pantalla completa (`1920×1080`) |
| **`C`** | Iniciar calibración adaptativa de `13` puntos (`~20 s`, `GroupKFold`) |
| **`Tab`** | Cambiar entre los `6` tableros temáticos (`42` frases con voz MP3 offline) |
| **`Espacio`** | Pausar / reanudar seguimiento ocular (equivalente a **doble parpadeo rápido**) |
| **`H`** | Mostrar u ocultar el mapa de calor de mirada en tiempo real |
| **`M`** | Abrir panel de métricas de Colab, selector de cámara (`0–5`), suavizado `Kalman/EMA` y borrado de perfil |
| **`T`** | Activar / desactivar modo simulación con mouse |
