"""Modelos TF-IDF + clasificador lineal de la Familia A (regresión logística y SVM).

Se guardan en un .json portable (vocabulario, idf, coeficientes) en lugar de un
.joblib, así no dependen de la versión de scikit-learn con la que se entrenaron.
La predicción reproduce exactamente el pipeline original:
    texto -> eliminar_links -> TF-IDF -> coef · x + intercepto
Regresión logística: probabilidad = sigmoide(margen), phishing si >= 0.5.
SVM lineal (LinearSVC): sin probabilidad, phishing si el margen es > 0.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

FORMATO = "tfidf_lineal_v1"

# Limpieza de la Familia A (la misma de las tres familias)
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


def eliminar_links(texto: str) -> str:
    texto = str(texto)
    texto = PATRON_URL.sub(" URL ", texto)
    texto = re.sub(r'\b\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b', ' FECHA ', texto)
    texto = re.sub(r'\$\s*\d+(?:[.,]\d+)*|\b\d+[.,]\d+(?:[.,]\d+)*\b', ' MONTO ', texto)
    texto = re.sub(r'\b\d{5,}\b', ' NUMERO ', texto)
    texto = re.sub(r'\s+', ' ', texto)
    return texto.strip()


# Normalización EXACTA del notebook v24 (celda 5, CODIGO_NORMALIZACION).
# La usan los modelos exportados con preprocesamiento = "normalizar_v24".
import unicodedata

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


def normalizar_v24(texto):
    """Mismo preprocesamiento en entrenamiento, validación e inferencia A/B/C."""
    if texto is None:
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


def es_modelo_lineal(path: Path) -> bool:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("formato") == FORMATO
    except Exception:
        return False


class MotorLineal:
    def __init__(self, path: Path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("formato") != FORMATO:
            raise ValueError("El .json no es un modelo TF-IDF lineal exportado.")
        t = d["tfidf"]
        self.vectorizador = TfidfVectorizer(
            ngram_range=tuple(t["ngram_range"]), strip_accents=t["strip_accents"],
            sublinear_tf=t["sublinear_tf"], lowercase=t["lowercase"], token_pattern=t["token_pattern"],
            norm=t["norm"], smooth_idf=t["smooth_idf"], use_idf=t["use_idf"],
            stop_words=t.get("stop_words"), vocabulary=d["vocabulario"], dtype=np.float64)
        self.vectorizador.idf_ = np.asarray(d["idf"], dtype=np.float64)
        self.coef = np.asarray(d["coef"], dtype=np.float64)
        self.intercepto = float(d["intercept"])
        if list(d["clases"]) != [0, 1]:
            raise ValueError("Se esperaban las clases 0 (legítimo) y 1 (phishing).")
        self.con_probabilidad = bool(d["tiene_probabilidad"])
        self.arquitectura = d["modelo"]            # "Regresión logística" o "SVM"
        self.escenario = f'{d["dataset"]} · {d["escenario"].lower()}'
        self.nombre = f"{self.arquitectura} · {self.escenario}"
        # Umbral propio del modelo (el v24 lo elige con predicciones OOF); si no viene, el clásico.
        self.umbral = float(d.get("umbral", 0.5 if self.con_probabilidad else 0.0))
        self.preprocesar = normalizar_v24 if d.get("preprocesamiento") == "normalizar_v24" else eliminar_links
        # SVM con calibrador sigmoide: probabilidad = sigmoide(pendiente * margen + intercepto).
        self.calibracion = d.get("calibracion")
        self.epocas = None
        self.mejor_epoca = None

    def margen(self, mensaje: str) -> float:
        x = self.vectorizador.transform([self.preprocesar(mensaje)])
        return float((x @ self.coef)[0] + self.intercepto)

    def predecir(self, mensaje: str) -> dict[str, Any]:
        if not self.preprocesar(mensaje):
            raise ValueError("El mensaje no contiene texto analizable.")
        inicio = time.perf_counter()
        m = self.margen(mensaje)
        duracion_ms = (time.perf_counter() - inicio) * 1000
        if self.con_probabilidad:
            p = 1.0 / (1.0 + np.exp(-m))
            return {"es_phishing": bool(p >= self.umbral), "porcentaje_phishing": round(float(p) * 100, 2),
                    "umbral_porcentaje": round(self.umbral * 100, 2), "tiempo_ms": round(duracion_ms, 1),
                    "modelo": self.nombre, "puntaje_disponible": True}
        if self.calibracion:
            c = self.calibracion
            p = 1.0 / (1.0 + np.exp(-(c["pendiente"] * m + c["intercepto"])))
            # La decisión sigue siendo margen >= umbral; el umbral en probabilidad es su equivalente.
            return {"es_phishing": bool(m >= self.umbral), "porcentaje_phishing": round(float(p) * 100, 2),
                    "umbral_porcentaje": round(float(c["umbral_probabilidad"]) * 100, 2), "tiempo_ms": round(duracion_ms, 1),
                    "modelo": self.nombre, "puntaje_disponible": True}
        return {"es_phishing": bool(m >= self.umbral), "porcentaje_phishing": None, "umbral_porcentaje": None,
                "tiempo_ms": round(duracion_ms, 1), "modelo": self.nombre, "puntaje_disponible": False}
