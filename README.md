# Detección de phishing en mensajes · 24Defend

Proyecto final de la Licenciatura en Ciencia de Datos para Negocios (Universidad de Montevideo), en colaboración con 24Defend.

El proyecto tiene como objetivo detectar posibles intentos de phishing a partir del contenido textual de los mensajes mediante técnicas de procesamiento del lenguaje natural y aprendizaje automático.

## Qué hay en el repositorio

```text
notebook/        Notebooks de análisis exploratorio, entrenamiento y evaluación.
datos/           Bases de datos, particiones y archivos de resultados.
src/             Scripts de inferencia y reentrenamiento.
modelos/         Modelos exportados y archivos auxiliares.
prompts/         Prompts utilizados para generar los datos sintéticos.
demo/            Demostración web publicada en Vercel.
requirement.txt  Dependencias de Python necesarias para los notebooks.
```

## Instalación

Desde la raíz del repositorio, instalar las dependencias en el entorno de Python que se utilizará para ejecutar los notebooks:

```bash
python -m pip install -r requirement.txt
```

Se recomienda utilizar Python 3.12, mantener las versiones de las dependencias indicadas en el archivo de requerimientos y seleccionar el entorno correspondiente como kernel de Jupyter.

## Reproducibilidad

- **Notebooks:** [`notebook/`](notebook/). Contiene el análisis exploratorio de datos (EDA) y el entrenamiento, evaluación y exportación de los modelos. Ejecutar las celdas en orden desde un kernel limpio. Si se modifican los datos o los hiperparámetros, volver a ejecutar las celdas dependientes.
- **Datos:** [`datos/`](datos/). Contiene las bases reales y aumentadas, los archivos de particiones y los resultados generados. Para reproducir el experimento original, conservar los nombres y el contenido de los archivos de entrada y las particiones.
- **Scripts:** [`src/`](src/). Contiene `inferencia.py` y `reentrenamiento.py`, que permiten utilizar y reentrenar el modelo definitivo sin ejecutar nuevamente todo el notebook.
- **Modelos:** [`modelos/modelos_exportados/`](modelos/modelos_exportados/). Contiene los clasificadores exportados y los archivos auxiliares necesarios para su carga.
- **Prompts:** [`prompts/prompts_datos_sinteticos.txt`](prompts/prompts_datos_sinteticos.txt). Contiene los cinco prompts utilizados: el común a Claude, ChatGPT, Copilot y Gemini, los específicos de Claude y ChatGPT para la base aumentada 80/20 y los específicos de Claude y ChatGPT para la base aumentada 20/80.

La primera ejecución puede requerir conexión a Internet para descargar los modelos preentrenados de Hugging Face. El tiempo de ejecución depende de los recursos disponibles. El ajuste fino (*fine-tuning*) de los transformers requiere una GPU compatible con CUDA en la configuración del notebook.

## Inferencia

Una vez exportado el modelo definitivo y sus archivos auxiliares, ejecutar desde la raíz del repositorio:

```bash
python src/inferencia.py --mensaje "Su cuenta requiere verificación"
```

El reentrenamiento permite incorporar nuevos mensajes etiquetados y generar un modelo candidato sin reemplazar automáticamente el modelo de producción. Los datos correspondientes se encuentran en `datos/reentrenamiento/`.

## Demo

La demostración web permite ingresar un mensaje, seleccionar un clasificador exportado y visualizar su resultado.

- **Código:** [`demo/24defend/`](demo/24defend/).
- **Aplicación:** [24Defend Demo](https://24defend-demo.vercel.app).
- **Usuario:** cualquiera.
- **Contraseña de la demo:** `24defend`.
