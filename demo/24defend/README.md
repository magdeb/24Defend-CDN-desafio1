# Demo

Demostración web que permite ingresar el texto de un mensaje, seleccionar un clasificador exportado y consultar su salida. Está publicada en Vercel.

Es una demostración funcional, no una aplicación móvil instalada: el modelo corre en el servidor de Vercel y no en el celular. El ejemplo de un mensaje es ilustrativo y no reemplaza las métricas calculadas sobre el test reservado.

## Cómo entrar

- **Link:** <https://24defend-demo.vercel.app>
- **Usuario:** cualquiera (no importa lo que se ponga)
- **Contraseña:** `24defend`

## Qué hicimos en Vercel

1. Subimos el código de la demo a GitHub, en esta carpeta.
2. Como PyTorch es muy pesado para Vercel, las redes (CNN y LSTM) se pasaron a NumPy (`motor_numpy.py`). Los modelos lineales, como el SVM, se guardan en `.json` y los corre `motor_lineal.py`.
3. Conectamos Vercel con el repositorio, con la carpeta de la demo como directorio raíz. Vercel instala lo de `requirements.txt` y publica la página.
4. La contraseña de la página no está en el código: se guarda en Vercel, en la variable `DEMO_CLAVE`.

Cada cambio que llega a la rama principal del repositorio conectado se vuelve a publicar solo.

## Archivos

| Archivo | Qué hace |
|---|---|
| `index.html` | La página |
| `app.py` | Servidor (FastAPI): recibe el mensaje, lo pasa por el modelo elegido y devuelve el resultado |
| `motor_lineal.py` | Corre los modelos TF-IDF + lineal guardados en `.json` |
| `motor_numpy.py` | Corre las redes con NumPy, sin PyTorch |
| `convertir_a_numpy.py` | Pasa las redes `.pt` a `.npz` |
| `exportar_modelos.py` | Funciones para exportar modelos desde el notebook |
| `modelos/` | Modelos que carga la demo. El recomendado es `svm_20_80_aumentada_final.json`, el SVM definitivo del notebook, con su calibrador para mostrar la probabilidad de phishing |
| `vercel.json` | Configuración de Vercel |

## Correrla en la compu

Desde esta carpeta:

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Después abrir <http://127.0.0.1:8000>. En Mac o Linux es lo mismo con `.venv/bin/python`.
