# Notebook 24Defend

`Notebook_24Defend.ipynb` es el notebook común que ejecuta las tres familias de modelos.

## Archivos de esta carpeta

| Archivo | Qué es |
|---|---|
| `Notebook_24Defend.ipynb` | El notebook |
| `base real 80 20.xlsx`, `base real 50 50.xlsx`, `base real 20 80.xlsx` | Bases reales |
| `base aumentada 80 20.xlsx`, `base aumentada 20 80.xlsx` | Bases sintéticas |
| `split_real_80_20.csv`, `split_real_50_50.csv`, `split_real_20_80.csv` | Particiones de entrenamiento y prueba de cada base real, con los folds de la corrida |
| `inferencia.py` | Script de inferencia que genera el notebook |
| `reentrenamiento.py` | Script de reentrenamiento que genera el notebook |
| `modelos_exportados/familia_a/` | SVM definitivo, su calibrador, metadatos, detector y módulo de normalización |
| `modelos_exportados/reentrenamiento/` | Train histórico 20/80 aumentado, test real reservado, plantilla para mensajes nuevos, manifiesto y versiones |

Las bases y los CSV tienen que estar en la misma carpeta que el notebook (`CARPETA_DATOS = Path()`), que es como están acá. El notebook se corre desde esta carpeta.

`inferencia.py` y `reentrenamiento.py` son los que escribe la sección "Inferencia y reentrenamiento reproducibles" del notebook y usan los archivos de `modelos_exportados/`. Por ejemplo:

```
python inferencia.py --mensaje "texto del mensaje"
```

## Archivos que genera el notebook

Al correrlo de punta a punta, el notebook crea por su cuenta todos los archivos del proceso: los modelos de las tres familias, sus predicciones, las tablas de resultados y las salidas de calibración. Se guardan en `modelos_exportados/` y en `salidas_notebook_final/`.

En el repositorio dejamos solo los fundamentales: las bases, las particiones y, dentro de `modelos_exportados/`, el SVM definitivo con su calibrador y los archivos de reentrenamiento. Con eso alcanza para usar `inferencia.py` y `reentrenamiento.py` sin correr todo el notebook. El resto se vuelve a generar al ejecutarlo.

Por eso, si una celda se corre sola, sin las anteriores, puede no encontrar algún archivo. Por ejemplo, la celda de pesos de los modelos muestra "NO ENCONTRADO" si todavía no se exportaron la LSTM o BETO.

## Reproducibilidad

El notebook consolidado reúne las particiones compartidas, las tres familias de modelos, la evaluación sobre el test real 20/80, la comparación y el bootstrap pareado por campañas. La familia A conserva la búsqueda dinámica de C, n-gramas y palabras vacías, las métricas de validación y el SVM seleccionado. Las últimas secciones generan scripts de inferencia y reentrenamiento, conjuntos CSV preparados, un archivo de versiones y huellas SHA-256 para seguir la procedencia de los artefactos. La calibración se realiza después de cerrar las comparaciones, sin reemplazar los resultados ni los detectores utilizados durante la prueba.

Como condición de reproducibilidad, todas las celdas dependientes deben ejecutarse nuevamente y en orden tras modificar datos o hiperparámetros.

## Inferencia

El notebook consolida la función de normalización y genera automáticamente un módulo Python reutilizable junto con el archivo `inferencia.py`. Antes de puntuar, carga el artefacto serializado, comprueba que corresponda a `DetectorPhishing` de la familia A, que el clasificador final sea `LinearSVC`, que las clases sean 0 y 1 y que el umbral sea finito. Si se dispone del calibrador propio del modelo definitivo, el resultado incorpora la probabilidad estimada sin alterar la clasificación.

## Reentrenamiento con mensajes nuevos

El notebook genera `reentrenamiento.py` y exporta tres insumos: el train histórico 20/80 aumentado, la evaluación real originalmente reservada y una plantilla para incorporar mensajes nuevos. Esta última exige texto del mensaje, etiqueta binaria de phishing (0 o 1) y medio de recepción.

Como salida se obtiene un modelo candidato serializado y un informe JSON con composición de datos, hiperparámetros, umbral y métricas, más una huella SHA-256 que permite identificar el archivo. El procedimiento no reemplaza automáticamente el modelo utilizado por la aplicación.
