import numpy as np
from normalizacion_24defend import normalizar_texto

class DetectorPhishing:
    """Preprocesamiento de mensajes crudos + pipeline entrenado y regla original."""
    def __init__(self, pipeline, umbral, tipo_score):
        self.pipeline = pipeline
        self.umbral = umbral
        self.tipo_score = tipo_score

    def _procesar(self, mensajes):
        if isinstance(mensajes, str):
            mensajes = [mensajes]
        procesados = [normalizar_texto(m) for m in mensajes]
        if not procesados or any(not m.strip() for m in procesados):
            raise ValueError('Se requiere al menos un mensaje no vacío.')
        return procesados

    def predict(self, mensajes):
        # Conserva exactamente la regla predict del clasificador, incluso empates.
        return (self.score_phishing(mensajes) >= self.umbral).astype(int)

    def score_phishing(self, mensajes):
        X = self._procesar(mensajes)
        if self.tipo_score == 'probabilidad_estimada':
            return self.pipeline.predict_proba(X)[:, list(self.pipeline.classes_).index(1)]
        return self.pipeline.decision_function(X)

    def clasificar(self, mensaje):
        etiqueta = int(self.predict([mensaje])[0])
        score = float(self.score_phishing([mensaje])[0])
        return {'etiqueta': etiqueta, 'clase': 'Phishing' if etiqueta else 'No phishing',
                'puntuacion': score, 'tipo_puntuacion': self.tipo_score, 'umbral': self.umbral}
