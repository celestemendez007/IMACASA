# Inspección Visual de Defectos Asistida por IA en Línea de Producción de Machetes IMACASA

**Instituto Kriete de Ingeniería y Ciencias · Ingeniería de la IA (2026.12.03)**  
**Documento Técnico de Implementación y Plan de Desarrollo (Entrega 2) — Equipo Camisas · Estación PC12 Inyectado**

---

| Campo | Detalle |
| :--- | :--- |
| **Equipo y Estación** | Equipo Camisas — Estación **PC12: Inyectado** (integrado en la plataforma **VisIA** junto a **PC08 Enderezado** y **PC10 Montaje**) |
| **Integrantes** | Arlette Catalán, Eduardo Torruella, Keylen Méndez y Fabiola Guardado |
| **Repositorio Git** | https://github.com/celestemendez007/IMACASA |
| **URL Pública del Túnel** | https://advised-contracting-heavily-country.trycloudflare.com *(Cloudflare Quick Tunnel HTTPS; Interfaz en `/ui`, `/health` público, `/info`, `/predict` y `/history` con Basic Auth)* |
| **Modelo de Producción** | `YOLOv8s-seg` a `800 × 800 px` exportado a ONNX (`weights/best_pc12_800.onnx`, `45.27 MB`) y respaldo PyTorch (`weights/best_pc12_800.pt`, `22.77 MB`) |
| **API, Persistencia y Seguridad** | FastAPI + ONNX Runtime (`api.py` + `inference_service.py`) + SQLite (`data/visia_history.db`) en Docker, expuesto vía Cloudflare Tunnel (`cloudflared`, HTTPS/TLS) con HTTP Basic Auth (`imacasa:Camisas2026`) |

---

## Matriz de Cumplimiento de la Rúbrica (Entrega 2 — 100 pts)

| Componente de Rúbrica | Pts | Evidencia en este README y en el Repositorio |
| :--- | :---: | :--- |
| **Servicio de inferencia en Docker (API)** | **20** | [Sección 3](#3-servicio-de-inferencia-api-fastapi-docker-y-túnel-público) + [Anexos A, B, D](#anexo-a-guía-de-reproducción) · `api.py`, `inference_service.py`, `Dockerfile`, `.dockerignore`, contrato modo `c`, HTTP Basic Auth, SQLite persistente y Cloudflare Tunnel probado en vivo. |
| **Demo del modelo de visión** | **15** | [Secciones 1–2](#1-alcance-del-detector-modelo-y-pipeline-de-inferencia) y [4](#4-interfaz-de-usuario-web-visia) + [Anexos F–I](#anexo-f-construcción-del-dataset-adquisición-curación-y-eda) · Alcance modo `(c)` justificado técnica e industrialmente, pipeline de 5 pasos, casos reales `OK`/`Defecto` con JSON y máscaras, y análisis honesto de fallas y brecha `val→test`. |
| **Prácticas MLOps (CI/CD + reentrenamiento)** | **20** | [Sección 7](#7-prácticas-de-mlops) · `.github/workflows/ci.yml` en GitHub Actions (`ruff` + **19 pruebas** `pytest` + build/smoke test Docker + publicación GHCR), `model_sha256`/`build`, SQLite + `logs/predicciones.jsonl`, DVC/MLflow, política de reentrenamiento *champion/challenger*, análisis de deriva y *blue/green* + rollback. |
| **Plan de desarrollo a 6 meses** | **15** | [Sección 8](#8-plan-de-desarrollo-a-6-meses) · Hoja de ruta mes a mes con compuertas G1–G3, hardware de bajo costo cotizado (`≈ USD 700–1,000` por estación) con plan B industrial, CAPEX/OPEX, necesidades de IMACASA, evolución técnica, riesgos y paso demo → piloto en sombra → producción asistida. |
| **Esquema de implementación en planta** | **10** | [Sección 6](#6-esquema-de-implementación-en-planta) · Bosquejo lateral de cabina PC12, tabla operativa, ergonomía, cálculo óptico (`~0.09 mm/px` en la foto y su límite al reducir a `800 px`) y comparativa frente a app móvil y banda transportadora. |
| **Estimación de datos para producción** | **10** | [Sección 9](#9-datos-cuántas-imágenes-para-producción) · Referencias Ultralytics/MVTec AD, cálculo estadístico de `test`, Tabla 8 por defecto, conversión a ~1,650 machetes físicos + 50 de calibración, división por machete y estrategia de *Active Learning* contra desbalance. |
| **Arquitectura e integración de las 3 estaciones** | **5** | [Sección 5](#5-arquitectura-e-integración-de-las-tres-estaciones) · Flujo completo PC12 + PC10 + PC08 en nodos *edge*, servidor central, esquema SQLite → PostgreSQL, clase compartida `desfase` y UI VisIA multi-estación con tablero interactivo. |
| **Calidad del reporte y repositorio** | **5** | Tabla de contenidos navegable, 31 figuras verificadas, glosario técnico exacto, guía de reproducción, estructura del repo y 12 referencias IEEE. |

---

## Tabla de Contenidos

1. [Alcance del Detector, Modelo y Pipeline de Inferencia](#1-alcance-del-detector-modelo-y-pipeline-de-inferencia)
2. [Demo del Modelo: Métricas, Ejemplos y Fallas](#2-demo-del-modelo-métricas-ejemplos-y-fallas)
3. [Servicio de Inferencia, API FastAPI, Docker y Túnel Público](#3-servicio-de-inferencia-api-fastapi-docker-y-túnel-público)
4. [Interfaz de Usuario Web (VisIA)](#4-interfaz-de-usuario-web-visia)
5. [Arquitectura e Integración de las Tres Estaciones](#5-arquitectura-e-integración-de-las-tres-estaciones)
6. [Esquema de Implementación en Planta](#6-esquema-de-implementación-en-planta)
7. [Prácticas de MLOps](#7-prácticas-de-mlops)
8. [Plan de Desarrollo a 6 Meses](#8-plan-de-desarrollo-a-6-meses)
9. [Datos: ¿Cuántas Imágenes para Producción?](#9-datos-cuántas-imágenes-para-producción)
10. [Conclusiones y Trabajo Futuro](#10-conclusiones-y-trabajo-futuro)
- [Referencias](#referencias)
- [Anexo A. Guía de Reproducción](#anexo-a-guía-de-reproducción)
- [Anexo B. Ejemplo de Respuesta del Contrato](#anexo-b-ejemplo-de-respuesta-del-contrato)
- [Anexo C. Estructura del Repositorio](#anexo-c-estructura-del-repositorio)
- [Anexo D. Validación Inicial del Router Base sobre el Túnel](#anexo-d-validación-inicial-del-router-base-sobre-el-túnel)
- [Anexo E. Vistas Adicionales de la Interfaz VisIA](#anexo-e-vistas-adicionales-de-la-interfaz-visia)
- [Anexo F. Construcción del Dataset: Adquisición, Curación y EDA](#anexo-f-construcción-del-dataset-adquisición-curación-y-eda)
- [Anexo G. Segmentación en Roboflow, Descarga de Coordenadas y Corrección EXIF](#anexo-g-segmentación-en-roboflow-descarga-de-coordenadas-y-corrección-exif)
- [Anexo H. División del Dataset y Entrenamiento](#anexo-h-división-del-dataset-y-entrenamiento)
- [Anexo I. Comparativa de Resolución y Selección del Modelo](#anexo-i-comparativa-de-resolución-y-selección-del-modelo)

---

## 1. Alcance del Detector, Modelo y Pipeline de Inferencia

El proceso completo de construcción del dataset (inventario, auditoría, EDA, etiquetado en Roboflow y corrección EXIF), la división 70/15/15, el entrenamiento y la comparativa de resolución están documentados en los [Anexos F a I](#anexo-f-construcción-del-dataset-adquisición-curación-y-eda). Esta sección resume lo que responde el demo.

### 1.1. Alcance del Detector: Modo `(c)` y Pipeline de Inferencia

Declaramos el alcance **`(c)` detección, clasificación y localización**: por cada pieza el servicio devuelve el veredicto y, por cada defecto encontrado, su clase y su caja delimitadora (además de su máscara poligonal). Lo elegimos frente a `(a)` y `(b)` por tres razones:

- **Tenemos las etiquetas que `(c)` exige:** 332 polígonos en 250 imágenes con defecto, separados en tres clases ([Tabla 12](#anexo-h-división-del-dataset-y-entrenamiento)). El modelo aprende clase y posición, no solo que la pieza falla.
- **La clase dice qué corregir en la inyectora:** una rebaba (`mal_desbarbado`) apunta al desbarbado o al desgaste del molde; una abolladura o marca de flujo (`abolladura_mal_inyectado`) a parámetros de inyección y temperatura; un desfase (`desfase`) al cierre del molde. Con `(a)` o `(b)` QA sabría que la pieza falla, pero no por qué.
- **El veredicto binario sigue siendo robusto:** la pieza se rechaza si existe *alguna* región sospechosa, aunque el modelo confunda la clase.

> **Limitación honesta:** `desfase` cuenta únicamente con **22 imágenes** totales y **3 instancias en `test`**, por lo que su métrica por clase todavía no es confiable; el plan de datos ([Sección 9](#9-datos-cuántas-imágenes-para-producción)) le da prioridad de captura.

**Pipeline de inferencia:** Cada petición a `POST /predict` sigue cinco pasos:
1. Recepción de la imagen con **HTTP Basic Auth**.
2. Corrección de orientación **EXIF** y *letterbox* a `800 × 800 px`.
3. Inferencia **ONNX** en CPU (`CPUExecutionProvider`).
4. Filtrado de máscaras menores a `150 px` con asignación del estado de la pieza (`OK` / `Por revisar` / `Defecto`).
5. Respuesta JSON según el contrato oficial (detallado en la [Sección 3.1](#31-arquitectura-del-backend-inference_servicepy-y-apipy)).

### 1.2. Modelo Elegido: `YOLOv8s-seg` (Justificación Técnica y Contexto IMACASA)

Se seleccionó **YOLOv8s-seg** (Ultralytics `8.4.177`, **11.78M parámetros**, 85 capas fusionadas, `62.4 GFLOPs` a `800 × 800 px`) como modelo unificado de segmentación de instancias multi-clase [1, 2]:

#### ¿Por qué es el modelo correcto técnicamente?
- **Segmentación de instancias (`-seg`) frente a clasificación binaria o solo cajas (`bbox`):** Un clasificador `Pass/Fail` no indica qué defecto es ni dónde está, y una caja rectangular encierra demasiado fondo alrededor de defectos curvos o delgados (rebabas en el borde o líneas de desfase). **`YOLOv8s-seg`** entrega el **polígono exacto del defecto**, permitiendo medir el **área real en píxeles (`area_px`)** y aplicar un filtro geométrico (`>= 150 px`) contra falsos positivos diminutos en polvo, brillos o el relieve del logotipo `IMACASA`.
- **Tamaño `s` (*small*, 11.78M parámetros) como punto óptimo:** Un modelo menor (`yolov8n-seg`) pierde sensibilidad en defectos sutiles negro-sobre-negro; modelos pesados (`m/l/x`, Mask R-CNN o Transformers) sobreajustan (*overfit*) con 571 imágenes y resultan lentos en CPU. Por su parte, los modelos *open-vocabulary* (`YOLO-World + MobileSAM`) fallaron en nuestro piloto (`0/3` en `Abolladura` y `Mal desbarbado`, encerrando el mango completo o la mano). `YOLOv8s-seg` entrenó cómodamente en 4 GB VRAM (`2.1 GB` pico) y pesa solo **`45.27 MB`** en ONNX.
- **Un solo modelo unificado frente a tres redes separadas:** En una sola pasada (*single-stage*) predice cajas, clases, confidencias y máscaras para las 3 clases de defecto, evitando triplicar latencia, RAM y complejidad operativa.
- **Resolución `800 × 800` validada frente a `640 × 640`:** Subir a `800 px` aportó **+19.6 pts** en `Box mAP@50` de `mal_desbarbado` y **+15.6 pts** en `Mask mAP@50` de `abolladura_mal_inyectado`, pasando de `0.333` a `0.425` en `test` (`0.585` a `0.673` en `val`) con `331.5 ms` en CPU.
- **Clase `OK` como *background* (no etiquetada):** Las 321 fotos sanas (319 originales + 2 que quedaron sin polígono válido, ver [Anexo H](#anexo-h-división-del-dataset-y-entrenamiento)) entran con `.txt` vacío para enseñar a la red a ignorar texturas normales (rombos, remaches sanos, mangos negros y rojos), manteniendo solo `2.08%` de falsos positivos en rechazo automático (`conf >= 0.35`).

#### ¿Por qué es el modelo correcto para el contexto de IMACASA (Estación PC12)?
- **Diagnóstico accionable en la inyectora (no solo separar piezas malas):** Cada clase apunta directamente a una corrección en máquina: `mal_desbarbado` → ajustar desbarbado o desgaste de molde; `abolladura_mal_inyectado` → corregir presión, temperatura o enfriamiento de la inyectora; `desfase` → revisar cierre y alineación del molde.
- **Se adapta al costo asimétrico de errores en manufactura:** En IMACASA es mucho más crítico un **Falso Negativo** (despachar un machete con rebaba cortante o remache dañado) que revisar una pieza dudosa. La confianza continua por región permite calibrar el **doble umbral (`0.12` / `0.35`)**: captura el **82.1%** de defectos mientras el **87.5%** de las piezas `OK` pasan automáticamente sin frenar la línea.
- **Ejecución *Edge* / *offline* económica:** Exportado a **ONNX (`CPUExecutionProvider`)**, corre dentro de Docker en una mini PC i5 reacondicionada (`≈ USD 265–295`) en la LAN local sin depender de internet ni GPUs costosas, respondiendo en **`~0.33 s`** (`~3 piezas/s`), más rápido que la inspección manual en mesa de QA.
- **Explicabilidad y mejora continua (*human-in-the-loop*):** Proyectar la máscara exacta sobre la foto en VisIA da confianza al inspector de QA y permite confirmar o corregir piezas `Por revisar` con un clic, guardando las etiquetas en la base de datos para reentrenamiento.
- **Escalable a las 3 estaciones (PC12, PC10 y PC08):** La misma arquitectura `YOLOv8s-seg` + contrato `/predict` se replica en PC10 (reutilizando `desfase`) y PC08 sin cambiar VisIA ni el esquema de base de datos.

---

## 2. Demo del Modelo: Métricas, Ejemplos y Fallas

Los ejemplos reales del servicio en funcionamiento —un caso con defecto y uno `OK` con su respuesta JSON y las máscaras y cajas dibujadas— están en las [Figuras 7 y 8](#42-módulos-funcionales-implementados). Los casos en que el demo falla se analizan en la [Sección 2.3](#23-análisis-visual-de-errores-error-analysis).

### 2.1. Selección de Métricas para una Empresa Manufacturera (IMACASA)

En un entorno industrial real como IMACASA, evaluar un modelo solo con `mAP@50` o *Accuracy* resulta insuficiente porque no refleja el costo asimétrico de los errores en planta. Por ello seleccionamos cuatro métricas orientadas a decisión de negocio:

1. **Tasa de Falsos Negativos (`FNR`) y Captura de Defectos (*Recall* por pieza):** Es la métrica más crítica para IMACASA. Un falso negativo implica despachar al cliente un machete con rebaba cortante, remache dañado o desfase de cacha, generando riesgos de seguridad, reclamos y pérdida de reputación.
2. **Tasa de Falsos Positivos sobre piezas `OK` (`FPR` / *False Alarm Rate*):** Mide qué fracción de machetes sanos es rechazada erróneamente. Un `FPR` alto provoca retrabajos innecesarios, frena la estación PC12 y hace que los operadores desconfíen de la herramienta.
3. **`Mask mAP@50` y `Mask mAP@50-95` + Filtro de área mínima (`150 px`):** Verifica que la red segmenta el defecto real (y no ruido del fondo o relieves del logotipo `IMACASA`) con contornos útiles para el operador.
4. **Latencia de inferencia por pieza (`P50` / `P95` en CPU ONNX y GPU):** Valida que el tiempo de respuesta en hardware local acompañe el ritmo de inspección de la cabina de calidad.

### 2.2. Resultados en las Métricas Empresariales con Doble Umbral (VisIA)

Para resolver el compromiso clásico entre `FPR` y `FNR` sin sacrificar calidad ni eficiencia, se realizó un barrido de umbrales sobre las **87 fotos de `test`** (`48 OK` + `39 defectos`) y se configuró un esquema de **3 estados operativos** en VisIA:

**Tabla 1:** Resultados del barrido de umbrales del modelo `best_pc12_800` sobre el conjunto `test` (`min_mask_area=150 px`).

| Umbral (`conf`) | FPR en `OK` (`n = 48`) | FNR defectos (`n = 39`) | Captura (Recall) | Función en el Sistema VisIA |
| :---: | :---: | :---: | :---: | :--- |
| **`>= 0.12`** | `6/48 (12.50%)` | **`7/39 (17.95%)`** | **`82.1%`** | **`review_conf` → "Por revisar"** *(minimiza escapes)* |
| `>= 0.15` | `6/48 (12.50%)` | `9/39 (23.08%)` | `76.9%` | Alternativa conservadora de revisión |
| `>= 0.25` | `4/48 (8.33%)` | `13/39 (33.33%)` | `66.7%` | Punto estándar de evaluación |
| **`>= 0.35`** | **`1/48 (2.08%)`** | `15/39 (38.46%)` | `61.5%` | **`defect_conf` → "Defecto"** *(rechazo automático)* |
| `>= 0.45` | **`0/48 (0.00%)`** | `21/39 (53.85%)` | `46.2%` | Rechazo estricto con 0% falsas alarmas |

**Lectura ejecutiva del desempeño:**
- **Bajo sobre-rechazo automático:** En `defect_conf = 0.35`, el sistema rechaza automáticamente el **61.5%** de los defectos con apenas **2.08% de FPR** (1 de 48 piezas `OK`; `0.00%` en `0.45`).
- **Alta captura combinada:** Con la banda intermedia **"Por revisar"** (`0.12 <= conf < 0.35`), el **FNR se redujo de 33.33% a 17.95%**, elevando la **captura total de defectos a 82.1%** mientras el **87.5% de las piezas buenas (42/48)** pasan de forma completamente automática como `OK`.
- **Latencia en borde:** **39.5 ms** promedio en GPU RTX 3050 Ti (`P50: 39.6 ms`, `P95: 54.3 ms`) y **331.5 ms** en CPU i5 con ONNX Runtime (`P50: 313.5 ms`, `P95: 425.0 ms`, `~3 piezas/s`).

> **Nota metodológica (honestidad sobre los umbrales):** los umbrales `0.12` y `0.35` se eligieron con el barrido de la Tabla 1, que se hizo sobre `test`, el mismo conjunto en el que se reportan. Por eso el `82.1%` de captura y el `2.08%` de FPR pueden ser algo optimistas: el umbral quedó ajustado a esas 87 fotos y con fotos nuevas el resultado puede bajar un poco. El efecto es acotado (solo se eligieron 2 valores entre 5 candidatos), pero el procedimiento correcto es otro, y es el que adopta la versión 2: **los umbrales se calibran sobre `val`** y **`test` queda congelado solo para la medición final** y para la compuerta *champion/challenger* ([Sección 7.3](#73-política-de-reentrenamiento)).

| (a) Curva Precision-Recall de máscaras por clase (`val`) | (b) Matriz de confusión normalizada (`val`) |
| :---: | :---: |
| ![Curva PR de máscaras](docs/figuras/MaskPR_curve.png) | ![Matriz de confusión normalizada](docs/figuras/confusion_matrix_normalized.png) |

*Figura 1: Evaluación de segmentación por clase y matriz de confusión del modelo final `best_pc12_800`.*

### 2.3. Análisis Visual de Errores (*Error Analysis*)

Al inspeccionar los fallos guardados por `evaluar_modelo.py` en `errores_visuales_800_test/` (Figura 2), se confirmaron dos causas físicas claras de la brecha entre `val` (`0.673`) y `test` (`0.425`):

- **(a) Residuos o etiquetas sueltas en la mesa metálica de fondo:** provocan falsos positivos fuera del mango (`IMG_2189.jpg`), eliminables con un fondo mate controlado en cabina.
- **(b) Micro-abolladuras de muy bajo contraste negro-sobre-negro (`IMG_2681`):** requieren iluminación LED lateral rasante (`15°–20°`) y ampliar muestras de `desfase` (solo 22 fotos totales) en la siguiente iteración.

| (a) Falso Positivo en `OK` (`IMG_2189.jpg`): detección sobre un residuo en el borde superior de la mesa, no sobre el mango | (b) Falso Negativo en defecto (`IMG_2681`): marca superficial mate de muy bajo contraste (GT en verde) sin luz rasante |
| :---: | :---: |
| ![Falso Positivo en OK](docs/figuras/error_fp_ok.jpg) | ![Falso Negativo en defecto](docs/figuras/error_fn_defecto.jpg) |

*Figura 2: Ejemplos reales de Error Analysis sobre el conjunto `test` con `best_pc12_800`.*

### 2.4. Análisis Profundo: Brecha `val → test`, Matriz de Costos y Comportamiento por Clase

Más allá de las cifras globales, un despliegue industrial serio exige entender **por qué** el modelo se comporta así y cuáles son sus límites reales:

1. **Descomposición de la brecha `val` (`0.673`) vs. `test` (`0.425`):**
   - **Varianza muestral en conjunto pequeño:** `test` contiene únicamente `39` imágenes con defecto (`33` instancias de `abolladura_mal_inyectado`, `15` de `mal_desbarbado` y solo `3` de `desfase`). En este régimen, **un solo error** desplaza el `FNR` global en `2.56` puntos porcentuales y el `mAP` de `desfase` en más de `30` puntos. Por ello la [Sección 9](#9-datos-cuántas-imágenes-para-producción) fija un tamaño estadístico mínimo de `test` (`~140` imágenes con defecto por clase y `350` `OK`) para reducir el intervalo de confianza a `±5` puntos.
   - **Cambio de dominio de fondo e iluminación (*background & lighting shift*):** Al capturarse con celular sin cabina, el fondo metálico oxidado con etiquetas y residuos introduce distractores fuera de la pieza (`IMG_2189.jpg`), mientras que la ausencia de luz rasante a `15°–20°` vuelve casi invisibles las micro-abolladuras mate sobre plástico negro (`IMG_2681`). Ambas fuentes de error son **ópticas, no algorítmicas**, y desaparecen con la cabina fija propuesta ([Sección 6](#6-esquema-de-implementación-en-planta)).
   - **Compresión de escala en defectos milimétricos:** Redimensionar fotos de `3024 × 4032 px` a `800 × 800 px` reduce la resolución lineal `~5×`. Rebabas menores a `2 mm` quedan reducidas a franjas de `3–5 px` de grosor; por eso subir de `640` a `800` mejoró **`+19.6 pts`** en `mal_desbarbado`, y en fase 2 se propone recorte de región de interés (**ROI** del mango) o inferencia por mosaicos (*tiling*).

2. **Análisis de costo asimétrico (`FNR` vs. `FPR`) en manufactura IMACASA:**
   - Sea $C_{\text{FN}}$ el costo de despachar un machete defectuoso (riesgo de lesión al usuario por rebaba cortante, devolución de lote, daño de marca) y $C_{\text{FP}}$ el costo de una revisión visual rápida de 3 segundos en mesa QA ($C_{\text{FN}} \gg C_{\text{FP}}$).
   - Un umbral único estándar (`0.25`) deja escapar `33.33%` de defectos (`FNR` inaceptable).
   - Al separar en **doble umbral (`0.12` / `0.35`)**, el rechazo automático (`>= 0.35`) opera con apenas **`2.08%` de `FPR`** (`1/48` falsas alarmas) capturando el `61.5%` de los defectos sin intervención humana; y la franja `Por revisar` (`[0.12, 0.35)`) rescata otro `+20.6%` de defectos llevando la **captura total a `82.1%`**, mientras el **`87.5%` de las piezas `OK` (`42/48`)** pasan automáticamente sin frenar al inspector.

3. **Diagnóstico diferencial por clase:**
   - **`mal_desbarbado` (`Box mAP@50 = 0.452`, `+19.6 pts` al pasar a `800 px`):** Muy sensible a la resolución y al contraste en el borde del mango; se beneficiará enormemente de fondo negro mate + recorte ROI.
   - **`abolladura_mal_inyectado` (`Mask mAP@50 = 0.432`, `+15.6 pts`):** Es la clase con mayor diversidad visual (engloba 5 subtipos: abolladuras, remaches derretidos, huellas, rechupes y marcas de flujo); requiere luz rasante direccional para resaltar el relieve 3D.
   - **`desfase` (`n = 22` totales, `3` en `test`):** Su geometría es repetible (siempre en la línea de unión del molde), pero la muestra actual es insuficiente para generalizar; requiere captura dirigida de piezas rechazadas en vista de perfil.

---

## 3. Servicio de Inferencia, API FastAPI, Docker y Túnel Público

### 3.1. Arquitectura del Backend (`inference_service.py` y `api.py`)

Para conectar el modelo ONNX con clientes HTTP y la interfaz web se construyó una arquitectura en dos capas desacopladas en FastAPI [3, 4]:

```text
Flujo de Inferencia en Producción (Estación PC12):

[Imagen JPG/PNG/HEIC] ── POST /predict (Basic Auth) ──▶ [api.py (FastAPI)]
                      ── bytes ──▶ [inference_service.py (ONNX 800 px)]
                      ── JSON + polígonos ──▶ [UI VisIA / Cloudflare Tunnel]
```

- **Motor reutilizable (`inference_service.py`):** Encapsulado en la clase `PC12InspectionService`, carga por defecto `weights/best_pc12_800.onnx` sobre `CPUExecutionProvider` con *warmup* inicial, decodifica `.jpg`/`.png`/`.HEIC` (`pillow-heif`) corrigiendo orientación EXIF, filtra máscaras menores a `150 px` mediante `cv2.contourArea`, simplifica los vértices con Douglas-Peucker (`epsilon=1.5 px`) y clasifica cada pieza en `OK`, `Por revisar` o `Defecto`. También expone un `APIRouter` autenticado bajo `/api/v1/pc12/health` y `/api/v1/pc12/inspect`.
- **API unificada y contrato de entrega (`api.py`):** Envuelve `PC12InspectionService` implementando los endpoints oficiales del reto y sirviendo la interfaz web en el mismo origen (evitando errores de CORS):
  - `GET /health` *(público, sin autenticación)*: responde `200 OK` con `{"status": "ok"}`.
  - `GET /info` *(HTTP Basic Auth)*: sin credenciales devuelve `401 Unauthorized`; autenticado entrega equipo (`Camisas`), estación (`PC12`), versión (`1.0.0`), modo (`c`), modelo, clases, umbrales y `timestamp` UTC.
  - `POST /predict` *(HTTP Basic Auth, `multipart/form-data`, campo `file`)*: responde en **modo `c`** (detección + clasificación + localización) con `verdict` binario (`OK`/`DEFECTO`), `status` de 3 estados (`OK`/`POR_REVISAR`/`DEFECTO`), `confidence` (en piezas `OK` se reporta `1 - max(score)`), `detections` (`bbox [x, y, w, h]`, `score`, `label`, `status`, `area_px` y `polygon`), `image_size`, `inference_ms`, `model_sha256`, `build` y `history_id`. Por seguridad industrial (`VISIA_REVIEW_AS=DEFECTO`), una pieza `POR_REVISAR` nunca se aprueba automáticamente. Además, **persiste automáticamente cada llamada** (tanto desde VisIA como desde `curl`) en la base de datos **SQLite (`data/visia_history.db`)** con su miniatura JPEG y en `logs/predicciones.jsonl`. Si se solicita `?preview=true`, adjunta un JPEG orientado en Base64 para mostrar fotos `.HEIC` en Chrome.
  - `GET /history`, `PATCH /history/{id}/qa` y `DELETE /history` *(HTTP Basic Auth)*: consultan el historial persistente en SQLite (unificando pruebas de la UI y comandos `curl`), guardan las revisiones humanas de QA (*Es defecto* / *Está OK*) y permiten limpiar el historial previa confirmación.
  - `GET /` y `/samples`: sirven la interfaz VisIA (`ui/`) y las 6 imágenes de prueba (`pruebas/`).

### 3.2. Ejecución en Docker (con Persistencia de Historial)

El servicio se empaqueta en una imagen Docker y corre como contenedor; incluye el código, el modelo ONNX, la interfaz web y todas sus dependencias, por lo que funciona igual en cualquier computadora con Docker. El `Dockerfile` del repositorio:
1. Parte de `python:3.12-slim` y recibe `ARG VISIA_BUILD` (expuesto como `ENV VISIA_BUILD`) para registrar el *commit* dentro del contenedor.
2. Instala las librerías del sistema que necesita OpenCV (`libgl1`, `libglib2.0-0`).
3. Instala PyTorch para CPU, porque la inferencia no usa GPU.
4. Instala las dependencias de `requirements.txt`.
5. Copia el proyecto, crea `/app/data` y `/app/logs` y arranca Uvicorn en el puerto `8000`.

```bash
docker build -t imacasa-pc12:1.0.0 .
docker run -d --name imacasa-pc12 --restart unless-stopped -p 8000:8000 \
  -v visia_data:/app/data \
  -e AUTH_USER="imacasa" -e AUTH_PASS="<contrasena>" imacasa-pc12:1.0.0
```

`--restart unless-stopped` reinicia el contenedor si se cae, `-p 8000:8000` publica su puerto en la computadora, `-v visia_data:/app/data` monta un volumen persistente para que la base de datos SQLite (`visia_history.db`) **no se borre al reiniciar o actualizar el contenedor**, y las credenciales se pasan con `-e`.

### 3.2.1. Glosario Técnico de Seguridad, Credenciales, Headers y Tokens

| Concepto | Nombre técnico exacto en el proyecto | Dónde se usa y función |
| :--- | :--- | :--- |
| Autenticación de la API | **HTTP Basic Auth** (`HTTPBasic` de FastAPI; no JWT ni API Key) | `api.py` (`require_auth`) y `ui/app.js` |
| Cabecera de credenciales | **`Authorization: Basic <base64(user:pass)>`** | Peticiones a `/info`, `/predict` y `/history` |
| Cabecera anti-popup en UI | **`X-VisIA-Client: web`** (suprime `WWW-Authenticate` en `401`) | `ui/app.js` → `api.py` (evita diálogo nativo del navegador) |
| Comparación segura de clave | **`secrets.compare_digest()`** | `api.py` (evita *timing attacks*) |
| Variables de entorno (API) | **`AUTH_USER`**, **`AUTH_PASS`**, **`VISIA_REVIEW_AS`**, **`VISIA_DB_PATH`**, **`VISIA_LOG_PATH`**, **`VISIA_BUILD`**, **`PC12_MODEL_PATH`** | Docker `-e` / PowerShell `$env:` |
| Token de CI/CD para GHCR | **`secrets.GITHUB_TOKEN`** (permiso `packages: write`) | `.github/workflows/ci.yml` → publicación en `ghcr.io` |
| Huella y trazabilidad | **`model_sha256`** (SHA-256 de `best_pc12_800.onnx`) + **`build`** (`GITHUB_SHA`) | Respuestas `/info`, `/predict`, SQLite y `logs/predicciones.jsonl` |
| Formato de carga de imagen | **`multipart/form-data`** con campo **`file`** (`FormData` en JS) | `POST /predict` |
| Persistencia de datos | **SQLite (`data/visia_history.db`)** + `sessionStorage` (`visia.session.v1`) y `localStorage` (`visia.server`, `visia.history.v1` en modo demo) | `api.py` (historial persistente) y `ui/app.js` |
| Mismo origen / CORS | **`Same-Origin`** (`StaticFiles` montado en `/ui` y `/samples`) | `api.py` (API + UI en la misma URL del túnel sin errores CORS) |
| Motor de inferencia | **ONNX Runtime** con **`CPUExecutionProvider`** (`opset=12`) | `inference_service.py` |
| Túnel HTTPS público | **Cloudflare Quick Tunnel** (`cloudflared tunnel --url ...`, sin token) | Exposición pública cifrada con HTTPS/TLS automático |

### 3.3. Configuración del Túnel Público (Cloudflare Tunnel)

Para exponer el servicio local hacia internet con certificado HTTPS/TLS automático sin abrir puertos en el router ni configurar DNS manuales, se utilizó **Cloudflare Tunnel (`cloudflared`)** [5] junto con autenticación **HTTP Basic Auth** validada en tiempo constante mediante `secrets.compare_digest`:

```bash
# El contenedor ya está corriendo en el puerto 8000 (sección anterior)
docker ps

# Túnel HTTPS público hacia el puerto 8000
cloudflared tunnel --url http://localhost:8000
```

El flujo de cada petición es: `Internet → Cloudflare → túnel → contenedor Docker → FastAPI → modelo ONNX`. Las credenciales viajan cifradas porque el túnel usa HTTPS. La URL del túnel es temporal (cambia si se reinicia `cloudflared`), por eso el túnel se mantiene activo durante toda la presentación.

### 3.4. Evidencia del Contrato Final en Docker sobre el Túnel

Las cuatro pruebas que se ejecutarán en vivo durante la presentación se corrieron contra el contenedor Docker del servicio publicado por Cloudflare Tunnel el 2 de diciembre de 2026 (Figuras 3 a 5): `/health` responde `200` sin credenciales, `/info` rechaza con `401` sin credenciales y responde `200` con ellas, y `/predict` devuelve el contrato completo en modo `c`. Para `pruebas/IMG_2870.jpeg` el servicio detectó dos regiones de `mal_desbarbado` (confianzas `0.9146` y `0.5236`).

**Tabla 2:** Pruebas de la entrega sobre `https://href-calculators-firewall-technologies.trycloudflare.com` (URL del túnel activa el 2 de diciembre de 2026). Las URLs de Cloudflare Quick Tunnel cambian cada vez que se reinicia `cloudflared`; la URL vigente para la presentación es la de la portada.

| Prueba | Esperado | Obtenido |
| :--- | :--- | :--- |
| `GET /health` | `200` | `200` |
| `GET /info` sin credenciales | `401` | `401` |
| `GET /info` con credenciales | `200 + JSON` | `200 + JSON` |
| `POST /predict` con imagen | `200 + veredicto` | `200 + veredicto (DEFECTO)` |

![Figura 3: Endpoint público /health 200 OK y bloqueo /info 401 Unauthorized sobre el contenedor Docker publicado por el túnel](docs/figuras/fig03_docker_health_auth.png)  
*Figura 3: (a) `GET /health` sin credenciales: `200 OK` y (b) `GET /info` sin credenciales: `401 Unauthorized` sobre el contenedor Docker publicado por el túnel.*

![Figura 4: GET /info con credenciales](docs/figuras/fig04_docker_info_200.png)  
*Figura 4: `GET /info` con credenciales: equipo, estación, versión, modo `c`, modelo, clases, umbrales y `timestamp`.*

![Figura 5: POST /predict con pruebas/IMG_2870.jpeg](docs/figuras/fig05_docker_predict_2870.png)  
*Figura 5: `POST /predict` con `pruebas/IMG_2870.jpeg`: `verdict = DEFECTO`, dos detecciones de `mal_desbarbado` con `bbox`, `score` y `label`, `image_size` e `inference_ms`.*

> **Validación previa:** Antes de unificar el contrato, Arlette validó el *router* base (`/inspect`) sobre el túnel: autenticación `200`/`401`, manejo de errores `400` e inferencia real en `258–273 ms`. Las capturas están en el [Anexo D](#anexo-d-validación-inicial-del-router-base-sobre-el-túnel).

---

## 4. Interfaz de Usuario Web (VisIA)

### 4.1. Arquitectura Frontend Ligera sin Dependencias

La interfaz web **VisIA** (`ui/index.html`, `ui/styles.css`, `ui/app.js`) se desarrolló en **HTML5, CSS3 y JavaScript puro** (sin dependencias externas ni paso de compilación) y se sirve directamente desde FastAPI en `/` (`/ui/`). Esto permite desplegar API e interfaz en una sola URL del túnel, elimina problemas de CORS y asegura compatibilidad inmediata en laptops de estación y tablets de QA. Adicionalmente, `ui/tools/generar_demo.py` genera `ui/demo-data.js` con resultados precalculados reales del modelo sobre `pruebas/` para demostraciones sin servidor.

### 4.2. Módulos Funcionales Implementados

Las Figuras 6 a 8 muestran los módulos principales (las vistas *Historial* y *Modelo y servicio* están en el [Anexo E](#anexo-e-vistas-adicionales-de-la-interfaz-visia)). Módulos implementados en VisIA:

- **Inicio de sesión real y salud del servicio:** Valida las credenciales directamente contra `GET /info` (HTTP Basic Auth), enviando la cabecera `X-VisIA-Client: web` para evitar ventanas emergentes nativas del navegador. Consulta `GET /health` cada 30 segundos mostrando un chip de estado en vivo (*Servicio en línea* / *Sin respuesta* / *Modo demo*).
- **Vista *Inspeccionar*:** Carga de imágenes por arrastre, archivo, cámara del dispositivo o las 6 muestras de `pruebas/`. Las detecciones se dibujan sobre la foto en **SVG** con un color por clase: máscara, caja (sólida para `Defecto`, punteada para `Por revisar`) y etiqueta, cada una activable por separado, más zoom y visor del JSON de `/predict`.
- **Humano en el bucle (*Revisión de QA*):** Ante piezas `Por revisar` (o para corregir cualquier veredicto), el inspector confirma con botones *Es defecto* / *Está OK*, enviando `PATCH /history/{id}/qa` para persistir usuario, estado y hora de revisión directamente en la base de datos SQLite para futuros reentrenamientos.
- **Vista *Historial* persistente (SQLite) y exportación CSV:** Sincroniza automáticamente con `GET /history` la base de datos SQLite del servidor (`data/visia_history.db`, con botón *Actualizar*), mostrando **tanto las inspecciones realizadas desde la interfaz web como las ejecutadas por `curl`/API** sin que se borren al cerrar el navegador o reiniciar el servicio (usando `localStorage` solo como respaldo en *Modo demo*). Incluye miniaturas con polígonos SVG, KPIs del turno (total, `%` con defecto, pendientes de confirmar y latencia media), gráfico de barras por tipo de defecto, filtros combinables (estación, fechas, defecto y veredicto), modal de detalle con origen (`UI web` / `API / curl`) y exportación a CSV compatible con Excel (UTF-8 con BOM).
- **Vistas *Estaciones* (con tablero interactivo de 4 gráficas SVG) y *Modelo y servicio*:** Presenta la arquitectura multi-estación (`PC12` conectada; `PC08` y `PC10` planificadas bajo el mismo contrato `/predict` con desambiguación de `desfase`). Dentro de la tarjeta **Inyectado PC12** muestra una vista previa en vivo (mini-dona FPY + conteo en SQLite) que, **al darle clic**, abre un **Tablero Operativo Interactivo** alimentado en tiempo real desde SQLite con: (a) **6 tarjetas KPI de piso de planta** —**FPY (*First Pass Yield*)**, **tasa de automatización IA**, **desacuerdo IA vs. QA (con alerta MLOps automática `> 10%`)**, **severidad media (`area_px` y regiones/pieza)**, **confianza media** y **latencia media / P95**—; (b) **banner de defecto dominante y acción correctiva sugerida en inyectora/molde**; y (c) **4 gráficas SVG nativas con *tooltips*** (dona de distribución FPY, Pareto de defectos por clase, línea de tendencia temporal de confianza frente a los umbrales `0.12`/`0.35`, y barras de latencia frente a la meta de `500 ms`). La vista *Modelo y servicio* muestra el estado en vivo, comandos `curl` copiables, métricas oficiales, tabla de umbrales y limitaciones conocidas.

<p align="center">
  <img src="docs/figuras/ui_login.png" alt="Pantalla de inicio de sesión de VisIA" width="380" />
</p>

*Figura 6: Pantalla de inicio de sesión de VisIA con validación Basic Auth real contra `GET /info`, indicador verde Servicio en línea y acceso al modo demo.*

![Figura 7: Vista Inspeccionar de VisIA sobre IMG_2282.HEIC con veredicto Defecto](docs/figuras/ui_inspeccion_defecto.png)  
*Figura 7: Vista Inspeccionar de VisIA sobre `IMG_2282.HEIC`: veredicto `Defecto` (`Mal inyectado`, `73.4%`, área `12,851 px`), máscara poligonal SVG superpuesta, controles de capa y opción de corrección de QA.*

![Figura 8: Vista Inspeccionar sobre IMG_5316.HEIC con veredicto OK y JSON](docs/figuras/ui_inspeccion_ok_qa.png)  
*Figura 8: Vista Inspeccionar sobre `IMG_5316.HEIC`: pieza aprobada `OK` (`100.0%`), opción humano-en-el-bucle (`Corregir`) y visor desplegado del contrato JSON en modo `c` devuelto por `POST /predict`.*

---

## 5. Arquitectura e Integración de las Tres Estaciones

Las tres estaciones usan el mismo contrato `/predict`: cada una corre su propio modelo en un nodo *edge* junto a la cabina, y un servidor central de planta guarda historial, imágenes y versiones (Figura 9). **PC12** es la estación implementada; **PC08** y **PC10** se suman sin cambiar la interfaz ni la base de datos.

![Figura 9: Arquitectura propuesta para las tres estaciones, servidor central de planta y ciclo MLOps](docs/figuras/fig09_arquitectura_3_estaciones.png)  
*Figura 9: Arquitectura propuesta: tres estaciones con inferencia local, servidor central de planta y ciclo de mejora continua.*

- **Inferencia en *edge*, no en la nube:** cada nodo responde en la LAN aunque falle internet (`331.5 ms` por pieza en CPU, [Tabla 14](#anexo-i-comparativa-de-resolución-y-selección-del-modelo)). Si el servidor central no responde, el nodo guarda los resultados en su registro local y los sincroniza después.
- **Base de datos central (PostgreSQL):** una fila por inspección con estación, pieza, fecha, veredicto, estado, confianza, clases, ruta de la imagen, `model_sha256` y revisión de QA. Las imágenes van a un almacenamiento de archivos (**NAS** o **MinIO**) y la base guarda solo la ruta.
- **Un mismo defecto en dos estaciones:** el desfase de cacha aparece en **PC10** (cachas remachadas) y **PC12** (cacha inyectada). Ambas usan la clase `desfase` y el campo `estacion` distingue el origen, así el historial compara la misma falla entre líneas.
- **Interfaz única:** VisIA ya incluye el selector de estaciones, el tablero interactivo de KPIs/gráficas por estación y el historial filtrable por estación, fecha y defecto ([Sección 4](#4-interfaz-de-usuario-web-visia)).

### 5.1. Migración Limpia del Esquema de Datos (`SQLite` hoy → `PostgreSQL` en Planta)

El demo ya implementa en `api.py` la tabla `inspections` sobre **SQLite (`data/visia_history.db`, modo `WAL`)** con exactamente las columnas necesarias para escalar 1-a-1 a **PostgreSQL** en el servidor central de IMACASA sin modificar ni el contrato `/predict` ni el frontend VisIA:

| Columna (`inspections`) | Tipo | Propósito operativo y MLOps |
| :--- | :--- | :--- |
| `id`, `ts`, `timestamp_iso` | `TEXT` / `INTEGER` | Clave única de inspección y marca temporal UTC para KPIs por turno/día. |
| `station`, `file`, `user`, `source` | `TEXT` | Identifica estación (`PC12`/`PC10`/`PC08`), archivo, operador y origen (`web` o `api`). |
| `verdict`, `status`, `primary_label`, `confidence` | `TEXT` / `REAL` | Veredicto binario, estado de 3 niveles, falla líder y confianza (detección de *drift*). |
| `detections_json`, `image_w`, `image_h`, `inference_ms` | `TEXT` / `INT` / `REAL` | Polígonos, áreas (`area_px` para severidad/desgaste de molde) y latencia P95. |
| `model`, `model_sha256`, `build` | `TEXT` | Trazabilidad exacta entre cada veredicto, los pesos ONNX y el *commit* Docker. |
| `qa_status`, `qa_by`, `qa_ts` | `TEXT` / `INTEGER` | Confirmación o corrección *human-in-the-loop* para calcular desacuerdo IA–QA y reentrenar. |

---

## 6. Esquema de Implementación en Planta

Proponemos una **cabina fija de inspección en la mesa de QA de PC12**: el inspector coloca la cacha recién inyectada en una cuna, presiona un pedal y ve el veredicto en un monitor en menos de un segundo (Figura 10).

![Figura 10: Bosquejo de la cabina de inspección de PC12 (vista lateral) y su conexión con el servicio](docs/figuras/fig10_bosquejo_cabina_pc12.png)  
*Figura 10: Bosquejo de la cabina de inspección de PC12 (vista lateral) y su conexión con el servicio.*

**Tabla 3:** Operación de la cabina de inspección de PC12.

| Dimensión | Operación propuesta |
| :--- | :--- |
| **Quién lo opera** | El inspector de QA de PC12; el supervisor de calidad revisa el historial desde la oficina. |
| **Dónde** | Mesa de QA junto a la inyectora, donde hoy se revisan las cachas a mano. |
| **Con qué dispositivo** | Cabina con cámara USB de 8 MP con lente de enfoque manual, mini PC (*nodo edge*) con Docker y monitor o tablet a la altura de la vista. |
| **Cómo se captura** | Cuna con tope fijo: la pieza siempre queda en la misma posición y escala. El pedal dispara la cámara con luz difusa y luz rasante. |
| **Cómo se muestra el veredicto** | `OK` en verde, `Por revisar` en amarillo y `Defecto` en rojo, con la máscara sobre la foto. En `Por revisar` el inspector confirma con un toque. |
| **Cómo se conecta** | Cámara por USB al nodo *edge* (cable de menos de 5 m: la mini PC va junto a la cabina); el nodo llama a `/predict` en local y envía el resultado al servidor central por la LAN. |

- **Ergonomía y operación:** La boca frontal abierta permite entrar con la mano sin levantar la pieza; el pedal deja las dos manos libres; el monitor queda a la altura de la vista. La cabina opaca y el fondo negro mate eliminan las dos causas de error del análisis visual ([Sección 2.3](#23-análisis-visual-de-errores-error-analysis)): residuos sobre la mesa y marcas de bajo contraste sin luz rasante.
- **Dimensionamiento óptico de la cabina y su límite real:**
  - **En la foto original:** la cámara USB de 8 MP (`3264 × 2448 px`, sensor de `~4.6 mm` de ancho) con lente de `6 mm` a `40 cm` de altura cubre un campo de `~4.6 × 400 / 6 ≈ 30 × 23 cm` (todo el mango de `~14–16 cm` más margen de hoja), es decir **`~0.09 mm/píxel`**. Una rebaba crítica de `0.5 mm × 3 mm` ocupa `~5 × 32 ≈ 170 px²`, del orden del filtro `min_mask_area_px = 150`, que se aplica sobre la máscara reescalada a la foto original.
  - **Lo que ve el modelo:** antes de la inferencia la foto se reduce a `800 px` en su lado largo, así que el campo de `30 cm` queda en **`~0.38 mm/píxel`** y esa misma rebaba de `0.5 mm` mide **`~1.3 px`** de grosor: casi invisible para la red. Es la misma causa de la mejora de `+19.6 pts` en `mal_desbarbado` al pasar de `640` a `800` ([Sección 2.4](#24-análisis-profundo-brecha-val--test-matriz-de-costos-y-comportamiento-por-clase)).
  - **Cómo se aprovecha la resolución de la cámara:** la cuna con tope deja la cacha siempre en la misma zona de la imagen, así que se puede **recortar solo la cacha (ROI de `~16 cm`) antes de reducir a `800 px`**, lo que da `~0.2 mm/píxel` (rebaba de `0.5 mm` ≈ `2.5 px`), o **inferir por mosaicos** (*tiling*) en las zonas de borde donde aparecen las rebabas. Este recorte forma parte del modelo v2 ([Sección 8.3](#83-siguientes-pasos-del-modelo-y-la-infraestructura)).
- **Análisis comparativo de alternativas de estación:**

| Alternativa | Repetibilidad óptica | Tiempo de ciclo | Impacto en línea PC12 | Costo estimado | Decisión |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Cabina fija en mesa QA (Elegida)** | **Alta** (distancia, ángulo y luz constantes) | `< 1 s` (pedal + manos libres) | Nulo (se integra en la mesa QA actual) | Bajo (`≈ USD 0.7–1k`) | **Seleccionada:** elimina las dos causas raíz de error sin alterar el flujo de trabajo. |
| App móvil / tablet manual | Baja (varía distancia, ángulo y reflejos) | `5–8 s` por pieza | Alto (ocupa ambas manos) | Bajo | Descartada: repite los fallos del demo y fatiga al operador. |
| Estación en línea sobre banda | Media-Alta (requiere *trigger* + *line-scan*) | `< 0.2 s` | Muy alto (obra mecánica y PLC) | Alto (`> USD 12k`) | Descartada en fase 1: PC12 ya inspecciona pieza por pieza en mesa. |

---

## 7. Prácticas de MLOps

### 7.1. CI/CD (Implementado)

El repositorio incluye el workflow `.github/workflows/ci.yml` de GitHub Actions, que corre en cada `push` y `pull request`:

1. **Linter:** `ruff` revisa errores de sintaxis y nombres no definidos.
2. **Pruebas del contrato e historial (`tests/test_api_contract.py`, 19 pruebas con el modelo real y las imágenes de `pruebas/`):** `/health` público; `/info` con `401` sin credenciales o con credenciales incorrectas y `200` con ellas; `/predict` con `401` y `400` en los casos de error; formato del contrato en las 6 imágenes; dos casos de regresión con resultado conocido (`IMG_2754 → DEFECTO` por `mal_desbarbado`; `IMG_5316 → OK`); y 3 pruebas de persistencia en SQLite (`GET /history`, `PATCH /history/{id}/qa`, `DELETE /history`).
3. **Imagen Docker:** se construye, se levanta y se prueban `/health`, `/info` y `/predict` contra el contenedor.
4. **Publicación:** en `main`, la imagen se sube a GitHub Container Registry etiquetada con el commit.

**Despliegue sin tumbar el servicio (azul/verde):** La versión nueva se levanta en otro puerto junto a la actual, se verifica con `/health` y una predicción de prueba, y recién entonces el túnel (o el proxy) cambia de puerto; el contenedor anterior se apaga después. **Rollback:** volver a apuntar al contenedor anterior o levantar la etiqueta del commit anterior desde el registro.

### 7.2. Versionado y Reproducibilidad

- **Modelo (implementado):** cada respuesta de `/predict` y de `/info` incluye `model_sha256` (huella del archivo de pesos) y `build` (commit de la imagen Docker). Dado un veredicto, se sabe exactamente qué modelo lo produjo.
- **Registro persistente de predicciones (implementado):** cada inspección se guarda simultáneamente en la base de datos **SQLite (`data/visia_history.db`)** —consultable desde VisIA y `GET /history` con revisiones QA— y como una línea JSON en `logs/predicciones.jsonl` con fecha, usuario, estado, confianza, clases, latencia y versión del modelo.
- **Datos (propuesto):** **DVC** versiona `dataset_yolo/`; el archivo `dataset_yolo.dvc` queda en Git y los datos en un remoto (NAS de planta).
- **Registro de modelos (propuesto):** **MLflow** guarda cada entrenamiento con hiperparámetros, métricas, versión de datos de DVC y archivo ONNX; el *model registry* marca la versión de producción (*champion*).

**Cadena de trazabilidad:** `veredicto → model_sha256 → versión en MLflow → corrida de entrenamiento → commit de Git y versión de datos de DVC`.

### 7.3. Política de Reentrenamiento

**Tabla 4:** Política de reentrenamiento, compuerta *champion/challenger* y monitoreo.

| Componente | Política definida |
| :--- | :--- |
| **Disparador** | Lo que ocurra primero: (1) **300 imágenes nuevas confirmadas por QA**, con al menos 50 por clase; (2) degradación detectada por el monitoreo; (3) revisión trimestral obligatoria. |
| **Datos** | QA confirma o corrige en VisIA las piezas `Por revisar` y los errores (humano en el bucle). Esas imágenes se etiquetan con polígonos y entran solo a `train` y `val`. Sin fuga de datos: división por machete físico y eliminación de duplicados por SHA-256, como en el EDA. |
| **Compuerta de aceptación** | *Champion/challenger* sobre un **conjunto de prueba fijo y congelado**. El modelo nuevo reemplaza al de producción solo si: (a) la captura con umbral `0.12` no baja; (b) el FPR con rechazo automático (`0.35`) no sube más de `0.5` puntos; (c) ninguna clase pierde más de `2` puntos de `Mask mAP@50`; (d) la latencia P95 en CPU sigue bajo `500 ms`. Luego corre una semana en sombra. |
| **Rollback** | La imagen Docker y el modelo anteriores siguen en el registro: volver atrás es cambiar la etiqueta del contenedor y marcar la versión anterior como *champion* en MLflow. |
| **Monitoreo** | A partir del registro de predicciones: confianza por pieza, tasa de defecto por clase y turno, porcentaje de `Por revisar` y **tasa de desacuerdo de QA** (veces que QA corrige al modelo). |
| **Señales de degradación** | (1) Desacuerdo de QA sobre `10%` en una semana. (2) `Por revisar` al doble de su línea base durante dos semanas. (3) Cambio en la distribución de confianzas frente a la semana de referencia (**prueba de Kolmogórov-Smirnov**). (4) Caída de nitidez o brillo de las imágenes (**varianza del Laplaciano**, como en el EDA): indica un problema de cámara o luz, no del modelo. |

### 7.4. Análisis Profundo de Deriva (*Drift*), Monitoreo Activo y Despliegue Azul/Verde

1. **Separación entre deriva física (*Data/Covariate Drift*) y deriva del modelo (*Concept Drift*):**
   - **Deriva física (cámara/iluminación):** en una planta industrial el polvo plástico, vibración o desgaste de barras LED degrada la imagen antes de que cambie el producto. Al monitorear **varianza del Laplaciano** y brillo medio por imagen, distinguimos inmediatamente un fallo óptico (limpiar lente o ajustar LED) de un fallo del modelo, evitando reentrenar innecesariamente con fotos degradadas.
   - **Deriva de concepto o proceso:** un cambio de proveedor de polímero, color de cacha o desgaste acelerado de molde altera la distribución de confianzas (detectado con la prueba estadística **Kolmogórov-Smirnov** de dos muestras, $p < 0.01$) y eleva el porcentaje de **`Desacuerdo IA vs. QA > 10%`**. Este último indicador ya está **implementado en vivo** dentro del tablero interactivo de **Estaciones → Inyectado PC12** en VisIA junto con la gráfica temporal de tendencia de confianza y la gráfica de latencia vs. meta `500 ms`.
2. **Procedimiento concreto de despliegue azul/verde (*Blue/Green*) y *Rollback* en `< 60 s`:**
   ```bash
   # 1. Descargar la nueva imagen verificada por CI/CD desde GHCR (versión "verde")
   docker pull ghcr.io/celestemendez007/imacasa-pc12:<nuevo_sha>

   # 2. Levantar la nueva versión en puerto 8001 compartiendo el volumen persistente SQLite
   docker run -d --name imacasa-pc12-green -p 8001:8000 \
     -v visia_data:/app/data -e AUTH_USER=imacasa -e AUTH_PASS="<contrasena>" \
     ghcr.io/celestemendez007/imacasa-pc12:<nuevo_sha>

   # 3. Smoke test automatizado antes de mover tráfico
   curl -sf http://localhost:8001/health
   curl -sf -u imacasa:"<contrasena>" -F "file=@pruebas/IMG_2870.jpeg" http://localhost:8001/predict

   # 4. Conmutar proxy/túnel del puerto 8000 -> 8001 (cero caída) y retirar contenedor azul
   # Rollback inmediato (< 60 s): revertir proxy a 8000 o levantar etiqueta <sha_anterior>
   ```

---

## 8. Plan de Desarrollo a 6 Meses

El plan lleva el demo a producción asistida en PC12 en cuatro meses, con tres compuertas de decisión (`G1` a `G3`), y usa los dos últimos para empezar **PC10** y **PC08** (Figura 12).

![Figura 12: Hoja de ruta a 6 meses con compuertas G1 a G3](docs/figuras/fig12_hoja_ruta_6_meses.png)  
*Figura 12: Hoja de ruta: demo → piloto en sombra → producción asistida, con compuertas G1 a G3.*

**Tabla 5:** Fases y entregables del plan a 6 meses.

| Mes | Entregables | Compuerta / criterio |
| :---: | :--- | :--- |
| **1** | Cabina instalada en PC12; protocolo de captura con la cámara fija de la cabina; inicio de captura. | **G1:** 50 fotos de prueba con luz uniforme y la pieza siempre en la misma posición. |
| **2** | Dataset v2 capturado en la cabina y etiquetado ([Sección 9](#9-datos-cuántas-imágenes-para-producción)); criterios de defecto escritos con QA de IMACASA. | Dataset v2 versionado en DVC y dividido por machete. |
| **3** | Modelo v2 con imágenes de la cabina; umbrales recalibrados; base central, DVC, MLflow y monitoreo funcionando. | **G2:** el modelo v2 supera al v1 en el `test` fijo (compuerta de la [Sección 7](#7-prácticas-de-mlops)). |
| **4** | Piloto en sombra: el modelo sugiere y QA decide, en al menos 500 piezas reales. | **G3:** captura `>= 90%` y rechazo automático de piezas buenas `<= 3%`. |
| **5–6** | Producción asistida en PC12 (`OK` automático, `Por revisar` a QA, `Defecto` rechazado con muestreo de QA del `5%`). Cabinas y captura en PC10 y PC08. | Desacuerdo de QA estable bajo `10%`. |

### 8.1. Hardware Recomendado por Estación

**Tabla 6:** Hardware por estación (opción de bajo costo). Precios de lista en tiendas en línea, diciembre de 2026, sin envío ni impuestos; los rangos marcados como estimados no tienen cotización y deben confirmarse con proveedores locales.

| Componente | Recomendación | Rango de referencia |
| :--- | :--- | :--- |
| **Cámara** | Cámara USB de 8 MP (Sony IMX179, `3264 × 2448 px`, UVC compatible con OpenCV) con lente M12 de enfoque manual de `6 mm` [11] | `USD 65–90` |
| **Iluminación** | 3 barras LED blancas genéricas para visión (2 difusas + 1 rasante a `15–20°`) con fuente de 12/24 V [13] | `USD 100–150` (las 3) |
| **Cómputo *edge*** | Mini PC reacondicionada (Dell OptiPlex Micro, Core i5-8500T, 16 GB RAM, SSD) [12]: la misma clase de CPU con la que medimos `331.5 ms/pieza` | `USD 265–295` |
| **Cabina, cuna, pedal, monitor y red** | Perfil de aluminio, panel negro mate, cuna con tope y regla, pedal de disparo, monitor pequeño y switch | Estimado `USD 250–450` |
| **Servidor de planta** (uno para las 3 estaciones) | PC de oficina con disco grande para PostgreSQL, fotos, DVC y MLflow | Estimado `USD 300–500` |

**Por qué basta una cámara USB y no una industrial:** lo que encarece una cámara industrial es sobre todo el obturador global, que congela piezas en movimiento (por ejemplo, sobre una banda). En la cabina la cacha está quieta en la cuna, así que una cámara de obturador *rolling* da la misma imagen. Además, el modelo reduce la foto a `800 px`, por lo que 8 MP ya sobran; lo que mejora el resultado es que **todas las fotos salgan iguales** (misma distancia, luz y enfoque), y eso lo dan la cabina, la cuna y el lente de enfoque manual. El modelo v1 ya se entrenó con fotos de celular, que usan la misma clase de sensor. **Lo que se cede:** sensor más pequeño (más ruido con poca luz, compensado con las barras LED), compresión USB 2.0 (puede perder algo de detalle fino), menor robustez industrial y cable de máximo `~5 m`; además, hay que fijar por software la exposición y el balance de blancos para que no cambien entre fotos.

**Plan B (si el piloto muestra que la cámara USB no capta rebabas muy finas):** cambiar solo la cámara por una industrial GigE de 5 MP con obturador global, por ejemplo Hikrobot `MV-CA050-10GM` (`≈ EUR 280–300`) [14] o Basler ace 2 `a2A2590-22gmPRO` (`EUR 379`) [9], con lente C-mount de `8 mm` (`USD 136`) [10]. El resto del sistema (cabina, luz, mini PC, servicio) no cambia.

**Estimación de inversión (CAPEX / OPEX) y retorno operativo:**
- **CAPEX estimado por estación completa:** **`≈ USD 700 – 1,000`** (cámara USB + 3 barras LED + mini PC reacondicionada + cabina, cuna, pedal, monitor y red). **Tres estaciones con servidor de planta:** **`≈ USD 2,400 – 3,500`**. Con el plan B, cada estación sube unos `USD 300–450`.
- **OPEX recurrente en nube:** **`USD 0/mes`** — al ejecutar ONNX Runtime 100% *on-premise* en nodos *edge* dentro de la LAN de IMACASA con herramientas *open-source* (Docker, FastAPI, PostgreSQL, DVC, MLflow), no existen costos por llamada de API ni licencias de visión propietarias.
- **Palancas de retorno para IMACASA:** (1) reducción directa de reclamos y devoluciones por escapes de rebabas/abolladuras; (2) liberación de carga repetitiva del inspector de QA (más del `80%` de piezas resueltas automáticamente); (3) detección temprana de desgaste del molde monitoreando la tendencia del área media de defecto (`area_px`) en el tablero PC12; y (4) reutilización de la misma plataforma VisIA y servidor central al expandir a PC10 y PC08.

### 8.2. Qué Necesitamos de IMACASA

- **Acceso a la línea:** espacio, energía y red junto a la mesa de QA de PC12, y unas 2 horas diarias de captura en los meses 1 y 2.
- **Piezas:** unos **1,650 machetes físicos** para el dataset v2 ([Tabla 8](#9-datos-cuántas-imágenes-para-producción)), incluidos los rechazos que hoy se apartan como chatarra.
- **Validación de tolerancias:** criterios escritos de qué es defecto (tamaño mínimo de rebaba, desfase máximo en mm) y un responsable de QA que confirme las etiquetas dudosas.
- **Infraestructura:** un servidor o máquina virtual en planta para la base de datos, las imágenes y MLflow.

### 8.3. Siguientes Pasos del Modelo y la Infraestructura

- **Reentrenar con imágenes de la cabina:** pasar de fotos de celular a la cámara fija de la cabina es un cambio de dominio; el modelo v1 es punto de partida, no modelo final.
- **Recorte de la cacha (ROI) o inferencia por mosaicos** para no perder resolución en rebabas finas: con el recorte, la rebaba de `0.5 mm` pasa de `~1.3 px` a `~2.5 px` en la entrada del modelo ([Sección 6](#6-esquema-de-implementación-en-planta)).
- **Aprendizaje activo:** priorizar el etiquetado de las piezas `Por revisar`, que son las que más enseñan al modelo.
- **Segunda opinión con detección de anomalías** (`PatchCore` entrenado solo con piezas `OK`) para avisar de defectos fuera de las tres clases.
- **Infraestructura *edge*:** Docker y ONNX Runtime en CPU x86 con al menos 4 núcleos y 8 GB de RAM (la mini PC reacondicionada de la Tabla 6 cumple con 6 núcleos y 16 GB). PostgreSQL, NAS/MinIO, DVC y MLflow corren en el servidor de planta; la nube no es necesaria.

### 8.4. Riesgos y Mitigaciones

**Tabla 7:** Riesgos principales del despliegue y sus mitigaciones.

| Riesgo | Mitigación |
| :--- | :--- |
| **Pocas imágenes de `desfase` (22 hoy)** | Captura dirigida con piezas rechazadas y vista de perfil; mientras tanto, toda sospecha va a `Por revisar`. |
| **Reflejos y cambios de luz** | Cabina opaca, luz controlada y monitoreo de brillo y nitidez por imagen. |
| **Nuevos colores o modelos de cacha** | 100 fotos `OK` del producto nuevo antes de usarlo en producción; detector de anomalías como respaldo. |
| **Desconfianza de los operadores** | Piloto en sombra antes de automatizar; `Por revisar` en lugar de rechazo directo; siempre se muestra la máscara. |
| **Fuga de datos entre `train` y `test`** | División por machete, `test` congelado y eliminación de duplicados por hash. |
| **Caída de internet o del túnel** | La inferencia corre en la LAN; el túnel solo sirve para supervisión remota. |
| **Degradación silenciosa del modelo** | Desacuerdo de QA y deriva de confianzas con alertas semanales. |

**Del demo al piloto y a producción:** El *demo* actual prueba el flujo completo con fotos de celular. El *piloto en sombra* (mes 4) usa la cabina en la línea real, pero QA sigue decidiendo: solo se mide. La *producción asistida* (meses 5–6) deja pasar sola la pieza `OK`, manda `Por revisar` a QA y rechaza `Defecto`, con QA revisando una muestra del `5%` para seguir midiendo.

---

## 9. Datos: ¿Cuántas Imágenes para Producción?

Usamos dos referencias de la literatura. Para detección supervisada, **Ultralytics** recomienda al menos `1,500` imágenes y `10,000` instancias por clase para los mejores resultados [8]. Para detección de anomalías, **MVTec AD** entrena con `3,629` imágenes sin defecto en 15 categorías, unas `240` por categoría [7]. Ajustamos esas cifras a nuestro caso: la cabina fija reduce la variabilidad de posición, escala y luz frente a fotos de celular, así que apuntamos por debajo de la cifra genérica y la revisamos con la curva de aprendizaje de cada iteración.

El tamaño de `test` se fija para que las métricas tengan un margen útil. Estimar una captura de `90%` con margen de `±5` puntos (`95%` de confianza) requiere:

$$n = \frac{1.96^2 \cdot 0.9 \cdot 0.1}{0.05^2} \approx 140 \text{ imágenes con defecto por clase}$$

Estimar un `FPR` de `2%` con margen de `±1.5` puntos requiere `n ≈ 335` imágenes `OK`. Hoy `test` tiene `48 OK` y entre `3` y `30` imágenes con defecto por clase: por eso las métricas actuales varían tanto.

**Tabla 8:** Estimación de imágenes con defecto (o `OK`) para la versión de producción de PC12, convertida a machetes físicos.

| Defecto | Hoy | Meta | Split | Machetes | Argumento |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Mal inyectado** *(abolladura, huellas, color, humedad, flujo)* | 187 | 950 | `70/15/15` | 475 | Alta variabilidad: cinco subtipos y tamaños de 2 mm a toda la cacha. Con `15%` en `test` quedan `143` imágenes (`±5` puntos). |
| **Mal desbarbado** | 43 | 950 | `70/15/15` | 475 | Peor caso: defecto delgado en el borde y en cualquier posición. Mismo margen de `test`. |
| **Desfase de cacha** | 22 | 400 | `70/15/15` | 200 | Posición fija (línea de unión del molde) y menor variabilidad, pero raro: se busca en los rechazos. `60` en `test` (`±7.6` puntos). Requiere vista de perfil. |
| **`OK` (sin defecto)** | 321 | 1,000 | `30/35/35` | 500 | Cacha pura y con remaches, negra y roja, lisa y con rombos (unas 250 por variante, en línea con MVTec AD). Pocas en `train` (fondo) y `350` en `test` para medir el FPR (`±1.5` puntos). |
| **Dimensiones** | — | 50 | — | 50 | Se queda con calibrador: el espesor no se ve en 2D. 50 fotos con regla calibran la escala `px → mm` de largo y ancho. |
| **Pollera tapada, óxido en hoja** *(fase 2)* | 0 | 300 c/u | `70/15/15` | 150 c/u | Fuera del alcance del demo. Pollera: estado casi binario y posición fija; óxido: alta variación de forma y tamaño. |

- **Conversión a machetes físicos:** En la cabina se toman 3 vistas por machete (cara A, cara B y perfil); un defecto suele verse bien en dos de ellas, así que contamos **2 imágenes útiles por machete**. Eso da unos **1,650 machetes** para las tres clases y las piezas `OK`, más **50** para calibrar la escala. A unos 20 segundos por machete, la captura toma cerca de **10 horas**, repartidas en los meses 1 y 2.
- **División por machete, no por foto:** Todas las fotos de un machete van al mismo conjunto, para que el modelo no se evalúe con piezas que ya vio desde otro ángulo. El `test` se congela y es el que usa la compuerta de aceptación ([Sección 7](#7-prácticas-de-mlops)).
- **Estrategia ante desbalance de clases y *Active Learning*:**
  - **Por qué `OK` usa split `30/35/35`:** En YOLOv8 las fotos sanas actúan como *background* negativo; con ~`300` imágenes limpias y variadas en `train` basta para evitar falsos positivos, lo que permite destinar `350` piezas `OK` a `val` y `350` a `test` para estimar el `FPR` de `2%` con alta precisión (`±1.5` puntos).
  - **Captura eficiente de la clase minoritaria (`desfase`):** En lugar de esperar meses fotografiando línea normal para hallar 200 desfases, se coordina con QA para apartar los rechazos históricos y cajas de chatarra de PC12/PC10 durante los meses 1–2, fotografiándolos siempre con vista de perfil y luz rasante.
  - **Reducción de costo de etiquetado vía *Active Learning*:** Una vez en piloto (mes 4), el sistema guarda automáticamente en SQLite todas las piezas `Por revisar` (`0.12 <= conf < 0.35`) y los desacuerdos de QA. Priorizar el etiquetado sobre ese subconjunto de alta incertidumbre (*uncertainty sampling*) **puede reducir** el número de imágenes a etiquetar frente a un muestreo aleatorio, porque se etiqueta primero lo que el modelo todavía no sabe resolver [15]. El ahorro real se medirá en el mes 4 comparando la curva de aprendizaje contra un lote etiquetado al azar.

---

## 10. Conclusiones y Trabajo Futuro

Se implementó y validó de extremo a extremo un sistema de inspección visual asistida por IA para la estación **PC12 (Inyectado)** de IMACASA, integrando curación de datos, segmentación de instancias con `YOLOv8s-seg` a `800 × 800 px` exportado a ONNX, API segura en FastAPI sobre Cloudflare Tunnel e interfaz web operativa (**VisIA**).

- **Impacto de la calidad de datos:** La auditoría manual de piezas sanas (49 defectos rescatados) y la corrección geométrica del desajuste `EXIF=6` en las 150 imágenes `_jpeg.rf` fueron determinantes, elevando el `Box mAP@50` en validación de `0.088` a `0.673`.
- **Viabilidad operativa en planta:** El esquema de doble umbral (`review_conf = 0.12` y `defect_conf = 0.35`) permite capturar el **82.1%** de los defectos en prueba manteniendo apenas **2.08%** de falsos rechazos automáticos, con latencia de **331.5 ms** en CPU estándar (`best_pc12_800.onnx`, paridad `100%` con GPU).
- **Trabajo futuro:** El paso del demo a producción (cabina con luz controlada, dataset v2 con prioridad en `desfase`, base de datos central para PC08, PC10 y PC12, y ciclo MLOps) se detalla en las [Secciones 5 a 9](#5-arquitectura-e-integración-de-las-tres-estaciones).

---

## Referencias

1. G. Jocher, A. Chaurasia, y J. Qiu, *"Ultralytics YOLOv8,"* GitHub repository, 2023. Disponible: https://github.com/ultralytics/ultralytics
2. J. Terven, D.-M. Córdova-Esparza, y J.-A. Romero-González, *"A Comprehensive Review of YOLO Architectures in Computer Vision,"* Machine Learning and Knowledge Extraction, vol. 5, no. 4, pp. 1680–1716, 2023.
3. ONNX Runtime Developers, *"ONNX Runtime: Cross-platform, high performance ML inferencing and training accelerator,"* Microsoft, 2024. Disponible: https://onnxruntime.ai
4. S. Ramírez, *"FastAPI: Modern, fast (high-performance) web framework for building APIs with Python,"* 2024. Disponible: https://fastapi.tiangolo.com
5. Cloudflare, *"Cloudflare Tunnel (`cloudflared`) Documentation,"* 2024. Disponible: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/
6. Roboflow, *"YOLOv8 PyTorch TXT (Instance Segmentation) Export Format,"* 2024. Disponible: https://roboflow.com/formats/yolov8-pytorch-txt
7. P. Bergmann, M. Fauser, D. Sattlegger y C. Steger, *"MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,"* en Proc. IEEE/CVF CVPR, 2019, pp. 9592–9600.
8. Ultralytics, *"Tips for Best Training Results,"* Ultralytics Docs, 2026. Disponible: https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results
9. Basler AG, *"Basler ace 2 R a2A2590-22gmPRO,"* tienda en línea, 2026. Disponible: https://www.baslerweb.com/en/shop/a2A2590-22gmPRO
10. Basler AG, *"Basler Lens C23-0824-5M f8mm,"* tienda en línea, 2026. Disponible: https://www.baslerweb.com/en-us/shop/basler-lens-c23-0824-5m-f8mm
11. ELP, *"ELP 3264X2448 Web Camera SONY IMX179 CMOS HD 8MP USB Camera module with 6mm lens,"* eBay, 2026. Disponible: https://www.ebay.com/itm/175508472545
12. Newegg, *"Dell OptiPlex 5060 7060 Micro Desktop PC - 8th Gen Intel Six Core i5-8500T, 16 GB DDR4 (Refurbished),"* 2026. Disponible: https://www.newegg.com/dell-optiplex-5060-business-desktops-workstations/p/1VK-0001-6CV00
13. Alibaba, *"FG LED Array Machine Vision Bar Lights for Industrial Emitting Vision Light,"* 2026. Disponible: https://www.alibaba.com/product-introduction/FG-Best-Price-LED-Array-Machine_62436819195.html
14. MaxxVision, *"Hikrobot MV-CA050-10GM — 5 MP GigE Vision Kamera, Mono,"* tienda en línea, 2026. Disponible: https://www.maxxvision.com/produkte/kameras/gige-vision-kameras/318/mv-ca050-10gm
15. B. Settles, *"Active Learning Literature Survey,"* Computer Sciences Technical Report 1648, University of Wisconsin–Madison, 2009.

---

## Anexo A. Guía de Reproducción

Pasos para levantar el servicio desde cero a partir del repositorio.

### Sin Docker (Windows PowerShell)

```powershell
git clone https://github.com/celestemendez007/IMACASA.git
cd IMACASA
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
$env:AUTH_USER="imacasa"; $env:AUTH_PASS="Camisas2026"
uvicorn api:app --host 0.0.0.0 --port 8000
# en otra terminal:
cloudflared tunnel --url http://localhost:8000
```

### Con Docker (con volumen persistente para el historial SQLite)

```bash
docker build -t imacasa-pc12:1.0.0 .
docker run -d --name imacasa-pc12 --restart unless-stopped -p 8000:8000 \
  -v visia_data:/app/data \
  -e AUTH_USER=imacasa -e AUTH_PASS=Camisas2026 imacasa-pc12:1.0.0
cloudflared tunnel --url http://localhost:8000
```

### Pruebas del contrato e historial (las mismas que corre GitHub Actions)

```bash
pip install pytest httpx
python -m pytest -q tests/
```

### Verificación con `curl` (`$URL` es la dirección del túnel o `http://localhost:8000`)

```bash
curl -i $URL/health
curl -i $URL/info                                                      # 401 sin credenciales
curl -i -u imacasa:Camisas2026 $URL/info                               # 200
curl -i -u imacasa:Camisas2026 -F "file=@pruebas/IMG_2754.jpeg" $URL/predict
curl -i -u imacasa:Camisas2026 $URL/history                            # Historial persistente en SQLite
```

La interfaz VisIA queda disponible en `$URL/ui`.

---

## Anexo B. Ejemplo de Respuesta del Contrato

Respuesta real de `POST /predict` para `pruebas/IMG_2870.jpeg`, capturada sobre el túnel el 2 de diciembre de 2026 con el contenedor Docker (Figura 5). Los polígonos se recortan por espacio. La versión actual de `api.py` agrega además `model_sha256`, `build` y `history_id` a cada respuesta.

```json
{
  "verdict": "DEFECTO",
  "confidence": 0.9146,
  "mode": "c",
  "detections": [
    {
      "bbox": [532.3, 429.3, 233.1, 613.3],
      "score": 0.9146,
      "label": "mal_desbarbado",
      "status": "DEFECTO",
      "area_px": 86993,
      "polygon": [[764.0, 430.0], [666.0, 430.0], "..."]
    },
    {
      "bbox": [522.7, 1236.7, 53.4, 38.1],
      "score": 0.5236,
      "label": "mal_desbarbado",
      "status": "DEFECTO",
      "area_px": 1952,
      "polygon": [[523.0, 1237.0], [523.0, 1270.0], "..."]
    }
  ],
  "image_size": [3024, 4032],
  "inference_ms": 209.09,
  "status": "DEFECTO",
  "primary_label": "mal_desbarbado",
  "discarded_small_masks": 0,
  "station": "PC12",
  "model": "best_pc12_800.onnx"
}
```

**Tabla 9:** Campos de la respuesta de `/predict`.

| Campo | Significado |
| :--- | :--- |
| `verdict` | `OK` o `DEFECTO`. Una pieza *Por revisar* se reporta como `DEFECTO` para no dejar pasar piezas dudosas. |
| `confidence` | Confianza del veredicto (`0` a `1`). |
| `mode` | Alcance declarado: `c` (detección, clasificación y localización). |
| `detections` | Una entrada por defecto: caja `[x, y, ancho, alto]` en píxeles de la imagen original, confianza y clase. |
| `image_size` | `[ancho, alto]` de la imagen recibida. |
| `inference_ms` | Tiempo de inferencia en milisegundos. |
| `status` | Estado de tres niveles: `OK`, `POR_REVISAR` o `DEFECTO` (campo adicional). |
| `model_sha256` | Huella del archivo de pesos, para saber qué modelo dio el resultado (campo adicional). |

---

## Anexo C. Estructura del Repositorio

```text
IMACASA/
  api.py                     # API del contrato: /health, /info, /predict, /ui
  inference_service.py       # carga del modelo ONNX, pre y postproceso
  split_dataset.py           # división 70/15/15 por machete
  train_yolo.py              # entrenamiento YOLOv8s-seg
  evaluar_modelo.py          # métricas y reportes de evaluación
  evaluacion_reporte_*.json  # resultados de val y test
  weights/                   # best_pc12_800.onnx y .pt
  pruebas/                   # imágenes para la demo en vivo
  ui/                        # interfaz VisIA (HTML, CSS, JS)
  docs/figuras/              # diagramas, gráficas y capturas embebidas en README.md
  tests/                     # pruebas del contrato (pytest)
  .github/workflows/ci.yml   # integración continua
  Dockerfile                 # imagen del servicio
  README*.md                 # documentación técnica completa, pipeline y UI
```

---

## Anexo D. Validación Inicial del Router Base sobre el Túnel

Las Figuras 13 y 14 muestran las respuestas reales obtenidas a través de Cloudflare Tunnel (`Server: cloudflare`) durante la validación directa del *router* base de `inference_service.py` (`/health` autenticado y `/inspect`), previo a envolverlo bajo el contrato unificado de `api.py` (`/health` público, `/info` y `/predict`). Se verificó autenticación (`200 OK` vs. `401 Unauthorized`), manejo defensivo de errores (`400 Bad Request`) e inferencia en tiempo real devolviendo veredictos, áreas de máscara y polígonos completos en `258–273 ms`.

| (a) `200 OK` autenticado con configuración de `best_pc12_800.onnx` y bloqueo `401 Unauthorized` sin credenciales | (b) Rechazo `401` con credenciales inválidas (`usuario:123456`) y manejo `400` ante `.HEIC` sin códec (resuelto con `pillow-heif`) |
| :---: | :---: |
| ![Validación 200 OK y 401](docs/figuras/tunel_1_health_auth.jpg) | ![Rechazo 401 y manejo 400](docs/figuras/tunel_2_errores_400_401.jpg) |

*Figura 13: Validación de seguridad HTTP Basic Auth y manejo de errores sobre Cloudflare Tunnel.*

| (a) `IMG_2754.jpeg → Defecto` (`mal_desbarbado`, conf. `0.4392`, `area_px=6757`, latencia `258.8 ms`) | (b) `IMG_2677.jpeg →` 2 regiones: `Defecto` (`0.4608`) y `Por revisar` (`0.2403`) en `abolladura_mal_inyectado` (`272.9 ms`) |
| :---: | :---: |
| ![Inferencia IMG_2754.jpeg](docs/figuras/tunel_3_inspect_desbarbado.jpg) | ![Inferencia IMG_2677.jpeg](docs/figuras/tunel_4_inspect_abolladura.jpg) |

*Figura 14: Inferencia real a través del túnel público devolviendo veredicto, confianza, latencia, caja delimitadora y polígono.*

---

## Anexo E. Vistas Adicionales de la Interfaz VisIA

![Figura 15: Vista Historial de VisIA](docs/figuras/ui_historial.png)  
*Figura 15: Vista Historial de VisIA: KPIs del turno (inspecciones, `%` con defecto, latencia media), distribución por tipo de defecto, filtros combinables, registro con miniaturas y exportación CSV.*

![Figura 16: Vista Modelo y servicio de VisIA](docs/figuras/ui_modelo_servicio.png)  
*Figura 16: Vista Modelo y servicio de VisIA: contrato de la API con comandos `curl` copiables, tabla de métricas oficiales, calibración de umbrales y limitaciones conocidas del prototipo.*

---

## Anexo F. Construcción del Dataset: Adquisición, Curación y EDA

El sistema de inspección visual para la estación **PC12 (Inyectado)** se construyó a partir de fotografías reales tomadas en planta sobre mangos de machetes IMACASA, abarcando tanto **mangos inyectados puros** como **mangos inyectados con remaches metálicos** (con textura grabada en rombos y acabados lisos, en colores negro y rojo).

### F.1. Inventario Inicial y Conversión Segura de `.HEIC` a `.JPG`

El conjunto bruto almacenado en la carpeta original `Inyección/` contaba con **572 archivos**, organizados en fotografías sueltas en la raíz (inicialmente asumidas como piezas buenas) y cuatro subcarpetas (`Buenos`, `Abolladura`, `Desfase` y `Mal desbarbado`). De esas 572 imágenes, **363 estaban en formato `.HEIC`** (formato nativo de iPhone), **208 en `.jpeg`** y **1 en `.jpg`**.

Para estandarizar el dataset sin alterar ni borrar los archivos originales, se desarrolló `convertir_heic_a_jpg.py` (`Pillow 13.0` y `pillow-heif 1.9`), generando una copia paralela en `Inyeccion_JPG/`:
- Todas las fotos `.HEIC` se convirtieron a `.jpg` (calidad 95, espacio `RGB`, conservando perfil ICC) aplicando `ImageOps.exif_transpose()` para hornear la orientación EXIF directamente en la matriz de píxeles.
- Las 209 imágenes que ya eran `.jpg`/`.jpeg` se copiaron íntegramente mediante `shutil.copy2()`.

**Tabla 10:** Inventario inicial del dataset bruto y resultado de la conversión segura a `Inyeccion_JPG/` (0 errores).

| Carpeta Inicial (`Inyección/`) | `.HEIC` convertidas | `.jpg`/`.jpeg` copiadas | Total Inicial |
| :--- | ---: | ---: | ---: |
| `(raíz)` *(presuntamente buenas)* | 245 | 74 | **319** |
| `Buenos` | 50 | 0 | **50** |
| `Abolladura` | 44 | 112 | **156** |
| `Mal desbarbado` | 8 | 23 | **31** |
| `Desfase` | 16 | 0 | **16** |
| **TOTAL** | **363** | **209** | **572** |

### F.2. Auditoría de Falsos Negativos en Raíz y `Buenos`

Durante la inspección preliminar se observaron mangos defectuosos mezclados dentro de la raíz. Entrenar un detector con defectos etiquetados como piezas sanas degrada gravemente la sensibilidad del modelo, por lo que se implementó un flujo de auditoría (`auditar_buenos.py`) evaluando las **369 fotos** de `(raíz)` y `Buenos` **una imagen por llamada** para evitar dilución de atención:

1. **Preselección automática:** El script detectó **83 imágenes sospechosas** (69 en raíz y 14 dentro de `Buenos`) y generó la hoja de contacto `sospechosas_grid.jpg` junto a un plan editable (`plan_limpieza.csv`), sin mover ningún archivo automáticamente.
2. **Confirmación humana:** Tras revisar visualmente las 83 miniaturas (ejemplos en la Figura 17), el equipo confirmó **49 defectos reales mal clasificados** y mantuvo **34 piezas como buenas** (`CONSERVAR`, por ejemplo mangos rojos sanos como `IMG_5412`):
   - **38 fotos movidas a `Abolladura`** (remaches con plástico derretido o deformaciones en el mango, p. ej. `IMG_2278`).
   - **10 fotos movidas a `Mal desbarbado`** (coladas y rebabas grandes proyectadas hacia la hoja, p. ej. `IMG_2869`).
   - **1 foto movida a `Desfase`** (escalón visible entre mitades de la cacha, `IMG_5266`).
3. **Consolidación:** Con `aplicar_limpieza.py --aplicar` (con registro reversible) se ejecutaron los 49 movimientos y se movieron las **279 imágenes `OK`** restantes de la raíz hacia `Inyeccion_JPG/Buenos/`, dejando cero archivos sueltos.

| (a) `IMG_2278 → Abolladura` (remache dañado) | (b) `IMG_2869 → Mal desbarbado` (colada) | (c) `IMG_5266 → Desfase` (escalón) | (d) `IMG_5412 → OK` conservado |
| :---: | :---: | :---: | :---: |
| ![IMG_2278 Abolladura](docs/figuras/muestra_abolladura_2278.jpg) | ![IMG_2869 Mal desbarbado](docs/figuras/muestra_desbarbado_2869.jpg) | ![IMG_5266 Desfase](docs/figuras/muestra_desfase_5266.jpg) | ![IMG_5412 OK](docs/figuras/muestra_ok_5412.jpg) |

*Figura 17: Muestras reales auditadas en la Sección F.2: tres defectos rescatados desde la carpeta raíz y un mango rojo sano confirmado como `OK`.*

### F.3. Análisis Exploratorio de Datos (EDA) y Limpieza Final

Mediante `eda_limpieza.py` se auditaron resoluciones, orientaciones, duplicados exactos y nitidez sobre todo el conjunto:

- **Duplicados exactos (SHA-256):** Se identificó exactamente **1 par duplicado** dentro de `Buenos` (`Buenos/IMG_2191(1).jpg` idéntica bit a bit a `Buenos/IMG_2191.jpg`) y 0 duplicados cruzados entre carpetas. Se eliminó la copia redundante, quedando **571 imágenes únicas**.
- **Resoluciones y sesgo de orientación:** El `100%` de las imágenes corresponden a 12 MP (`3024 × 4032 px` vertical o `4032 × 3024 px` horizontal). Sin embargo, el EDA reveló un fuerte sesgo de formato: `Mal desbarbado` tenía **100.0% de fotos verticales** (`31/31` antes de la limpieza) y `Abolladura` **85.9% verticales** (`134/156`), frente a `60%–64%` vertical en piezas sanas. Para mitigar este sesgo se aplicó *letterboxing*, `mosaic=1.0` y `fliplr=0.5` durante el entrenamiento.
- **Nitidez (Varianza del Laplaciano normalizada a 1024 px):** Mediana global de `946.5` (percentil 5 en `297.1`). Únicamente 3 fotografías quedaron por debajo del umbral estricto `< 100.0` (`IMG_5411.jpg`: `58.0`, `Abolladura/IMG_2844.jpeg`: `72.9` y `Desfase/IMG_2263.jpg`: `94.0`), mostradas en la Figura 18.

| (a) `IMG_5411.jpg` (`Var = 58.0`, trepidación por movimiento) | (b) `IMG_2844.jpeg` (`Var = 72.9`, fondo desenfocado) | (c) `IMG_2263.jpg` (`Var = 94.0`, plano cerrado de desfase) |
| :---: | :---: | :---: |
| ![IMG_5411 nitidez](docs/figuras/eda_nitidez_5411.jpg) | ![IMG_2844 nitidez](docs/figuras/eda_nitidez_2844.jpg) | ![IMG_2263 nitidez](docs/figuras/eda_nitidez_2263.jpg) |

*Figura 18: Las únicas 3 imágenes del dataset con Varianza del Laplaciano `< 100.0` detectadas durante el EDA.*

**Tabla 11:** Conteo final de imágenes por carpeta tras la limpieza confirmada y eliminación del duplicado exacto.

| Carpeta Limpia (`Inyeccion_JPG/`) | Imágenes | Destino en Preparación de Etiquetado (Fase 2) |
| :--- | ---: | :--- |
| `Buenos` *(piezas sanas `OK`)* | **319** | `para_etiquetar/background_ok/` (con 319 archivos `.txt` vacíos de 0 bytes) |
| `Abolladura` *(mal inyectado / remache dañado)* | **194** | Subido a Roboflow (`defectos_a_etiquetar/Abolladura/`) |
| `Mal desbarbado` *(rebabas / coladas)* | **41** | Subido a Roboflow (`defectos_a_etiquetar/Mal desbarbado/`) |
| `Desfase` *(escalón entre mitades de cacha)* | **17** | Subido a Roboflow (`defectos_a_etiquetar/Desfase/`) |
| **TOTAL DATASET LIMPIO** | **571** | **252 defectos a segmentar + 319 background `OK`** |

---

## Anexo G. Segmentación en Roboflow, Descarga de Coordenadas y Corrección EXIF

### G.1. Estrategia de Etiquetado por Polígonos en Roboflow

Previamente se realizó una prueba piloto de auto-etiquetado local con `YOLO-World` (`yolov8s-worldv2.pt`) + `MobileSAM` (`--limit 3` por clase). El experimento demostró que los detectores *open-vocabulary* genéricos no captan defectos superficiales sutiles sobre plástico negro (`0/3` en `Abolladura`, `0/3` en `Mal desbarbado`, y en `Desfase` encerraban el mango entero o la mano del operario). Por rigor técnico se descartó el auto-etiquetado ruidoso y se procedió al **etiquetado manual asistido en Roboflow**.

El etiquetado se realizó en el proyecto privado `machete-handle-defect-inspection` (v1, Figura 19) bajo cuatro reglas estrictas:

1. **Exclusivamente las 252 imágenes defectuosas se subieron a Roboflow:** La clase `OK` **no** se etiqueta en YOLOv8; las 319 fotos sanas se incorporaron posteriormente como imágenes *background* con archivo `.txt` vacío para reducir falsos positivos sin generar ruido semántico.
2. **Polígonos solo sobre el defecto:** Con la herramienta de polígonos (*Polygon / Smart Polygon*) se delineó únicamente la región exacta del defecto (la rebaba sobresaliente, el cráter/plástico derretido o la línea escalonada de desfase), **nunca sobre el mango completo**.
3. **Sin preprocesamiento ni aumentación en Roboflow:** Al exportar la versión v1 se desactivaron todas las aumentaciones (*No image augmentation techniques were applied*) para garantizar que toda aumentación ocurriera únicamente *on-the-fly* dentro de `train` después del split.
4. **Mapeo de clases:** Las etiquetas anotadas en Roboflow (`burr`, `dent`, `seam_misalignment`) se mapearon al esquema oficial del repositorio: `0: mal_desbarbado`, `1: abolladura_mal_inyectado` y `2: desfase`.

![Figura 19: Anotación de segmentación en Roboflow sobre IMG_5374.jpg](docs/figuras/roboflow_poligono.png)  
*Figura 19: Anotación de segmentación en Roboflow sobre `IMG_5374.jpg`: polígono de clase `dent` trazado exclusivamente sobre la abolladura en la base del mango (sin encerrar la pieza completa).*

### G.2. Formato y Descarga de Coordenadas (`YOLOv8 Segmentation`)

Las anotaciones se descargaron en formato **YOLOv8 Segmentation** (`machete-handle-defect-inspection-v1-yolov8.zip`) [6]. Cada imagen posee un archivo `.txt` homónimo donde cada línea describe una instancia de defecto mediante su identificador de clase seguido de la lista de vértices normalizados en `[0, 1]` (`x_i = X_i / W`, `y_i = Y_i / H`):

```text
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> ... <xn> <yn>

# Ejemplo real (IMG_2207, clase 1: abolladura_mal_inyectado, 23 vertices):
1 0.441468 0.582093 0.435185 0.613095 0.430886 0.643105 0.425265 0.657490 ...
```

El paquete exportado reunió **332 polígonos válidos** (cero cajas simples, promedio de **17.1 vértices por polígono**, mínimo 4 y máximo 106) distribuidos en 250 imágenes con defecto y 2 archivos vacíos que pasaron al bloque `OK` (totalizando **321 imágenes `OK`** y **250 con polígonos**).

### G.3. Diagnóstico y Corrección Crítica de Orientación EXIF y Etiqueta `IMG_2292`

Al ejecutar el primer entrenamiento piloto se detectaron y resolvieron dos hallazgos críticos de calidad de datos:

- **Hallazgo 1 — Desajuste `EXIF=6` en las 150 imágenes `_jpeg.rf` (60% de los defectos):** El primer entrenamiento se detuvo en la época 26 con `Box mAP@50 = 0.088`. Al inspeccionar `val_batch0_labels.jpg` se observó que los polígonos de las imágenes `_jpg.rf` (convertidas desde `.HEIC`) caían exactos, pero **todos los polígonos de las 150 imágenes `_jpeg.rf` aparecían desplazados sobre la mesa metálica**. La causa raíz fue que las `.jpeg` originales guardaban píxeles en `4032 × 3024` con metadato `EXIF Orientation = 6` (rotar `90°` horario); Roboflow renderizó y anotó en vertical (`3024 × 4032`), pero al exportar sin *Auto-Orient* eliminó el tag EXIF sin rotar físicamente la imagen. Al aplicar la rotación de **`90°` en sentido horario** (`ROTATE_270` en Pillow) a las 150 imágenes `_jpeg.rf` y regenerar cachés, todos los polígonos quedaron alineados al milímetro (Figura 20), disparando el `mAP@50` de **`0.088` a `0.673`**.
- **Hallazgo 2 — Corrección de etiqueta cruzada (`IMG_2292`):** El análisis visual de errores en `test` reveló que el modelo segmentó el remache derretido de `IMG_2292` con `IoU ≈ 98%` y confianza `0.78` como `abolladura_mal_inyectado`, mientras que el *ground truth* estaba marcado erróneamente como `desfase` (clase `2`). Se corrigió de `2` a `1` en `dataset_yolo/labels/test/` antes de la comparativa final.

![Figura 20: Diagnóstico geométrico EXIF antes y después](docs/figuras/diagnostico_exif_antes_despues.jpg)  
*Figura 20: Diagnóstico geométrico EXIF sobre imágenes `_jpeg.rf`: en la fila superior (**Antes**, rojo) los polígonos flotan desplazados sobre la mesa metálica por pérdida del tag `EXIF=6`; en la fila inferior (**Después**, verde) la rotación `90°` horario alinea con precisión exacta todos los polígonos sobre las abolladuras.*

---

## Anexo H. División del Dataset y Entrenamiento

### H.1. División Estratificada 70 / 15 / 15 (`split_dataset.py`)

Las 252 fotos anotadas de Roboflow se unificaron y fusionaron con las 319 imágenes `background_ok`, ejecutando posteriormente `split_dataset.py` (`seed=42`) para obtener una división estratificada `70% / 15% / 15%` con cero solapamiento entre conjuntos y priorizando la representación de la clase minoritaria (`desfase`). Dos de las 252 fotos anotadas no conservaron un polígono válido tras la exportación y quedaron como fondo `OK`; por eso la Tabla 12 cuenta 250 imágenes con defecto y 321 `OK` (el total sigue siendo 571):

**Tabla 12:** Distribución final estratificada del dataset `dataset_yolo/` (332 polígonos y 321 imágenes *background* `OK`).

| Split | Total (%) | `OK` (bg) | Con defecto | `mal_desbarbado` *(imgs / inst.)* | `abolladura` *(imgs / inst.)* | `desfase` *(imgs / inst.)* | Polígonos |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: | ---: |
| **Train** | `396 (69.4%)` | 224 | 172 | `29 / 62` | `128 / 151` | `15 / 15` | 228 |
| **Val** | `88 (15.4%)` | 49 | 39 | `7 / 18` | `29 / 30` | `4 / 5` | 53 |
| **Test** | `87 (15.2%)` | 48 | 39 | `7 / 15` | `30 / 33` | `3 / 3` | 51 |
| **TOTAL** | **`571 (100%)`** | **321** | **250** | **`43 / 95`** | **`187 / 214`** | **`22 / 23`** | **332** |

### H.2. Entrenamiento en GPU Local (`train_yolo.py`) y Exportación ONNX

El entrenamiento se ejecutó localmente sobre una **NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM)** con PyTorch `2.6.0+cu124`. Toda la aumentación de datos se aplicó exclusivamente *on-the-fly* sobre `train`, prohibiendo deformaciones geométricas (`perspective=0.0`, `shear=0.0`) para no distorsionar la silueta del mango ni el escalón de desfase:

**Tabla 13:** Resumen de configuración de entrenamiento y exportación del modelo final `YOLOv8s-seg 800`.

| Hiperparámetro | Configuración Aplicada (`pc12_inyeccion_yolov8s_seg_800`) |
| :--- | :--- |
| **Resolución y Batch** | `imgsz=800`, `batch=4`, `workers=2`, pico de memoria `2.1 GB VRAM`, `amp=True`, `retina_masks=True` |
| **Optimizador y Épocas** | `AdamW` (`lr0=0.001429`, `weight_decay=0.0005`), `epochs=120`, `patience=30` (EarlyStopping en época **104**; mejor checkpoint en época **74**) |
| **Aumentación Segura (solo Train)** | `mosaic=1.0`, `scale=0.5`, `fliplr=0.5`, `degrees=5.0`, `hsv_v=0.15`, `hsv_s=0.30`, `close_mosaic=15`, **`perspective=0.0`**, **`shear=0.0`** |
| **Exportación a Producción** | `format="onnx"`, `imgsz=800`, `opset=12`, `simplify=True` (`onnxslim`) → `weights/best_pc12_800.onnx` (`45.27 MB`) |

![Figura 21: Evolución de pérdidas y métricas de validación durante 104 épocas](docs/figuras/results.png)  
*Figura 21: Evolución de pérdidas (`box_loss`, `seg_loss`, `cls_loss`) y métricas de validación durante las 104 épocas de entrenamiento de `YOLOv8s-seg` a `800 × 800 px` (pico óptimo en época 74).*

| (a) Etiquetas reales (*Ground Truth*) tras fix EXIF | (b) Predicciones del modelo `best_pc12_800` |
| :---: | :---: |
| ![Ground Truth lote val](docs/figuras/val_batch0_labels.jpg) | ![Predicciones lote val](docs/figuras/val_batch0_pred.jpg) |

*Figura 22: Comparación cualitativa entre el ground truth y las máscaras predichas por `YOLOv8s-seg 800` sobre el lote de validación.*

---

## Anexo I. Comparativa de Resolución y Selección del Modelo

### I.1. Comparativa Experimental: `640×640` vs. `800×800`

Mediante `evaluar_modelo.py` se compararon en igualdad de condiciones (`conf=0.25`, `min_mask_area=150 px`) el modelo entrenado a `640 × 640 px` (`v2`) y el modelo entrenado a `800 × 800 px` sobre `val` (88 fotos) y `test` corregido (87 fotos), tanto en GPU (`best.pt`) como en CPU (`best.onnx`):

**Tabla 14:** Comparativa directa de rendimiento (`conf=0.25`, `min_mask_area=150 px`) entre `640` y `800`. En `test`, `best.onnx` (CPU) replicó con `100%` de paridad exacta los resultados de `best.pt` (GPU).

| Split / Modelo | Box mAP50 | Box 50–95 | Mask mAP50 | Mask 50–95 | Prec. B / M | FPR `OK` | FNR def. | Latencia GPU / CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| VAL `v2 (640)` | `0.585` | `0.336` | `0.521` | `0.320` | `0.696 / 0.642` | `6.12% (3/49)` | `20.51% (8/39)` | `34.4 / — ms` |
| **VAL `800` (Elegido)** | **`0.673`** | **`0.371`** | **`0.647`** | **`0.365`** | **`0.884 / 0.859`** | **`4.08% (2/49)`** | `20.51% (8/39)` | `35.2 / — ms` |
| TEST `v2 (640)` | `0.333` | `0.181` | `0.315` | `0.162` | `0.544 / 0.501` | `6.25% (3/48)` | `30.77% (12/39)` | `38.5 / 224.0 ms` |
| **TEST `800` (Elegido)** | **`0.425`** | **`0.191`** | **`0.402`** | **`0.216`** | **`0.634 / 0.634`** | `8.33% (4/48)` | `33.33% (13/39)` | `39.5 /` **`331.5 ms`** |

**Tabla 15:** Desglose de mejora por clase en el conjunto de prueba (`test`) al subir la resolución de `640` a `800 px`.

| Clase en `TEST` | Inst. | Box mAP@50 (`640 → 800`) | Mask mAP@50 (`640 → 800`) | Mask mAP@50-95 (`640 → 800`) |
| :--- | ---: | :---: | :---: | :---: |
| `0: mal_desbarbado` | 15 | `0.256 →` **`0.452`** `(+19.6 pts)` | `0.339 →` **`0.404`** `(+6.5 pts)` | `0.116 →` **`0.150`** |
| `1: abolladura_mal_inyectado` | 33 | `0.320 →` **`0.460`** `(+14.0 pts)` | `0.276 →` **`0.432`** `(+15.6 pts)` | `0.135 →` **`0.214`** |
| `2: desfase` | 3 | `0.307 →` **`0.335`** `(+2.8 pts)` | `0.307 →` **`0.335`** `(+2.8 pts)` | `0.194 →` **`0.301`** |

---

> Para detalles adicionales de scripts de preparación, entrenamiento y UI, consulta también [README_PIPELINE.md](README_PIPELINE.md) y [README_UI.md](README_UI.md).
