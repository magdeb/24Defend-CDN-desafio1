# Detección de phishing en mensajes · 24Defend

Proyecto final de la Licenciatura en Ciencia de Datos para Negocios (Universidad de Montevideo), en colaboración con 24Defend.

## Qué hay en el repositorio

```
notebook/   notebook final, bases, scripts de inferencia y reentrenamiento, y su README
prompts/    los prompts usados para generar los datos sintéticos
demo/       la demo web publicada en Vercel
```

## Reproducibilidad

- **Notebook:** [`notebook/`](notebook/). Todas las celdas dependientes deben ejecutarse nuevamente y en orden tras modificar datos o hiperparámetros.
- **Prompts:** [`prompts/prompts_datos_sinteticos.txt`](prompts/prompts_datos_sinteticos.txt) tiene los cinco prompts: el que se usó igual en Claude, ChatGPT, Copilot y Gemini, los de Claude y ChatGPT para la base aumentada 80/20, y los de Claude y ChatGPT para la base aumentada 20/80 (inversa).
- **Demo:** [`demo/24defend/`](demo/24defend/). Demostración web publicada en Vercel para ingresar un mensaje, elegir un clasificador exportado y ver su salida.
  Link: <https://24defend-demo.vercel.app>. Usuario: cualquiera. Contraseña: `24defend`.
