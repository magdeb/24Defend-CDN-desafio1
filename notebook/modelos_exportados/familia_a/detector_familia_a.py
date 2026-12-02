import re
import unicodedata
import pandas as pd
import numpy as np


PATRON_URL = re.compile(
    r'(?i)(?<![\w@])'
    r'(?:'
    r'(?:https?://|www\.)[^\s<>]+'
    r'|'
    r'(?:[a-z0-9-]+\.)+'
    r'(?:com|net|org|uy|cc|top|click|xyz|vip|help|cfd|ly|'
    r'info|io|me|app|site|gov|edu)'
    r'\b(?:/[^\s<>]*)?'
    r')'
)
PATRON_EMAIL = re.compile(r'(?i)\b[\w.+%-]+@[\w.-]+\.[a-z]{2,}\b')
PATRON_FECHA = re.compile(r'\b\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b')
PATRON_FECHA_SIN_ANIO = re.compile(
    r'\b(?P<prefijo>antes\s+del|del|el|al|hasta|vence|desde)\s+'
    r'(?P<dia>\d{1,2})[/-](?P<mes>\d{1,2})\b(?![/-])'
)
# Con $: $1.500 o $ 250. Sin $: cifras separadas por . o , (1.250,50; 3,99).
PATRON_MONTO = re.compile(r'\$\s*\d+(?:[.,]\d+)*|\b\d+[.,]\d+(?:[.,]\d+)*\b')
PATRON_NUM_LARGO = re.compile(r'\b\d{4,}\b')


def reemplazar_fecha_sin_anio(coincidencia):
    dia = int(coincidencia.group('dia'))
    mes = int(coincidencia.group('mes'))
    if 1 <= dia <= 31 and 1 <= mes <= 12:
        return coincidencia.group('prefijo') + ' fecha'
    return coincidencia.group(0)


def normalizar_texto(texto):
    """Mismo preprocesamiento en entrenamiento, validación e inferencia A/B/C."""
    if pd.isna(texto):
        return ''
    texto = unicodedata.normalize('NFKC', str(texto)).lower()
    texto = re.sub(r'[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]', '', texto)
    texto = PATRON_EMAIL.sub(' email ', texto)
    texto = PATRON_URL.sub(' url ', texto)
    texto = PATRON_FECHA.sub(' fecha ', texto)
    texto = PATRON_FECHA_SIN_ANIO.sub(reemplazar_fecha_sin_anio, texto)
    texto = PATRON_MONTO.sub(' monto ', texto)
    texto = PATRON_NUM_LARGO.sub(' numero ', texto)
    return re.sub(r'\s+', ' ', texto).strip()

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
