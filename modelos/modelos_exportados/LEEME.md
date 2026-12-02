# Modelos 20/80 para 24Defend

Se exportan real, aumentada, sin_email y sin_email_aumentada de las familias A, B y C.
Las demás bases siguen entrenándose y evaluándose en el notebook, pero no se exportan.

- familia_a: 16 detectores completos .joblib y detector_familia_a.py. Para joblib.load,
  primero añadir esta carpeta al sys.path, o importar detector_familia_a desde aquí.
- familia_b: 12 .pt con pesos, vocabulario, longitud, umbral e hiperparámetros,
  además de inferencia_familia_b.py para cargar y predecir.
- familia_c/embeddings_clasificadores: 16 clasificadores LR/SVM.
  Los encoders BETO y RoUBERTa correspondientes están en familia_c/encoders.
- familia_c/finetune: hasta 8 modelos HF con pesos, tokenizer y metadatos;
  requieren que se ejecute el fine-tuning con GPU.
- familia_c/inferencia_familia_c.py ofrece funciones de carga e inferencia.

El archivo manifest.csv enumera exactamente los modelos exportados.
Cada familia incluye normalizacion_24defend.py y lo importa para predecir.
Copiar todo modelos_exportados para mantener sus dependencias internas.
Son checkpoints para inferencia Python, no archivos HTML ni TFLite/ONNX.
Para desplegarlos en una app móvil puede ser necesaria una conversión posterior.
Solo cargar archivos joblib o torch de procedencia confiable.
