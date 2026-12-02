"""Reentrenamiento reproducible del SVM 20/80 de 24Defend.

Usa el histórico de train, mensajes nuevos etiquetados y el test REAL reservado.
Produce un candidato y un informe; nunca reemplaza el modelo seleccionado.
Solo cargar archivos joblib propios y confiables.
"""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC


RUTA_PROYECTO = Path(__file__).resolve().parent
CARPETA_FAMILIA_A = RUTA_PROYECTO / 'modelos_exportados' / 'familia_a'
if str(CARPETA_FAMILIA_A) not in sys.path:
    sys.path.insert(0, str(CARPETA_FAMILIA_A))

from detector_familia_a import DetectorPhishing  # noqa: E402
from normalizacion_24defend import normalizar_texto  # noqa: E402
from inferencia import cargar_modelo  # noqa: E402



SEMILLA_GLOBAL = 123
RECALL_MINIMO_PHISHING = 0.70
N_FOLDS = 5
NOMBRE_SBERT_CAMPANAS = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
UMBRAL_SBERT_CAMPANAS = 0.95
# Los hiperparámetros (incluidos stopwords, n-gramas y C) se recuperan
# del SVM realmente exportado. Pueden haber cambiado al optimizarlos.
# No se fija aquí una configuración que pudiera diferir del notebook.


def pesos_clases(y):
    etiquetas = np.asarray(y, dtype=int).reshape(-1)
    if not len(etiquetas) or not np.isin(etiquetas, [0, 1]).all():
        raise ValueError('Entrenamiento sin datos o con etiquetas inválidas')
    n0, n1 = int((etiquetas == 0).sum()), int((etiquetas == 1).sum())
    if not n0 or not n1:
        raise ValueError('Se necesitan ambas clases para entrenar')
    return {0: len(etiquetas)/(2*n0), 1: len(etiquetas)/(2*n1)}


def clave_repetida(texto):
    if pd.isna(texto):
        return ''
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(texto)).casefold()).strip()


def es_email_serie(df):
    medios = df['medio'].fillna('').astype(str).str.strip().str.casefold()
    return medios.isin(['email', 'e-mail', 'mail',
                        'correo electrónico', 'correo electronico'])


def crear_clave_plantilla(texto):
    plantilla = clave_repetida(normalizar_texto(texto))
    plantilla = re.sub(r'\b\d+\b', ' NUM ', plantilla)
    return re.sub(r'\s+', ' ', plantilla).strip()


def seleccionar_umbral_f1(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y) != len(scores) or not len(y) or not np.isfinite(scores).all():
        raise ValueError('Faltan predicciones OOF válidas')
    candidatos = np.unique(np.r_[np.quantile(scores, np.linspace(0, 1, 201)), 0.0])
    elegibles = [
        float(t) for t in candidatos
        if recall_score(y, scores >= t, zero_division=0) >= RECALL_MINIMO_PHISHING
    ]
    if not elegibles:
        raise ValueError('Ningún umbral OOF cumple el recall mínimo')
    return float(max(elegibles, key=lambda t: (
        f1_score(y, scores >= t, zero_division=0),
        recall_score(y, scores >= t, zero_division=0),
        -abs(t),
    )))


def leer(ruta, origen=None):
    ruta = Path(ruta)
    if not ruta.is_file():
        raise FileNotFoundError(ruta)
    df = pd.read_excel(ruta) if ruta.suffix.lower() == '.xlsx' else pd.read_csv(ruta)
    obligatorias = {'mensaje', 'es_phishing', 'medio'}
    if not obligatorias.issubset(df.columns):
        raise ValueError(f'{ruta}: faltan {sorted(obligatorias-set(df.columns))}')
    df = df.copy()
    if origen is not None:
        df['origen'] = origen
    if 'origen' not in df or not df['origen'].isin(['real', 'sintetico']).all():
        raise ValueError(f'{ruta}: indicar origen real/sintetico en el histórico')
    df['es_phishing'] = pd.to_numeric(df['es_phishing'], errors='coerce')
    if not df['es_phishing'].isin([0, 1]).all():
        raise ValueError(f'{ruta}: etiquetas inválidas')
    df['es_phishing'] = df['es_phishing'].astype(int)
    df['clave'] = df['mensaje'].map(clave_repetida)
    df['texto'] = df['mensaje'].map(normalizar_texto)
    if df['texto'].eq('').any() or df['clave'].eq('').any():
        raise ValueError(f'{ruta}: mensajes vacíos')
    return df


def agrupar_campanas(df):
    """Agrupa por similitud SBERT o plantilla, conservando transitividad."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(NOMBRE_SBERT_CAMPANAS, device='cpu')
    embeddings = np.asarray(encoder.encode(
        df['mensaje'].astype(str).tolist(), normalize_embeddings=True,
        batch_size=32, convert_to_numpy=True, show_progress_bar=False,
    ), dtype=np.float32)
    n = len(df)
    ii, jj = [], []
    for inicio in range(0, n, 256):
        a, b = np.where(embeddings[inicio:inicio+256] @ embeddings.T
                        >= UMBRAL_SBERT_CAMPANAS)
        ii.extend((a + inicio).tolist())
        jj.extend(b.tolist())
    for miembros in df.groupby(df['mensaje'].map(crear_clave_plantilla)).indices.values():
        if len(miembros) > 1:
            ii.extend([int(miembros[0])] * (len(miembros) - 1))
            jj.extend(int(x) for x in miembros[1:])
    grafo = csr_matrix((np.ones(len(ii), dtype=np.uint8), (ii, jj)), shape=(n, n))
    return connected_components(grafo, directed=False)[1]


def entrenar(df, pipeline_original):
    """Reajusta una copia limpia con los hiperparámetros seleccionados en A."""
    modelo = clone(pipeline_original)
    nombre_clasificador, clasificador = modelo.steps[-1]
    if not isinstance(clasificador, LinearSVC):
        raise TypeError('Solo se admite el LinearSVC de familia A')
    modelo.set_params(**{
        f'{nombre_clasificador}__class_weight': pesos_clases(df['es_phishing'])
    })
    return modelo.fit(df['texto'], df['es_phishing'])


def metricas(df, scores, umbral):
    y = df['es_phishing'].to_numpy(dtype=int)
    pred = (np.asarray(scores) >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pesos_grupo = 1 / df.groupby('grupo')['grupo'].transform('size')
    return dict(
        n=int(len(df)), f1=float(f1_score(y, pred, zero_division=0)),
        precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred, zero_division=0)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        balanced_accuracy_grupo=float(balanced_accuracy_score(
            y, pred, sample_weight=pesos_grupo)),
        roc_auc=float(roc_auc_score(y, scores)),
        ap=float(average_precision_score(y, scores)),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def reentrenar(historico, nuevos, test_reservado, anterior, salida, escenario):
    anterior_path = Path(anterior)
    nombre_sin_email = 'sin_email' in anterior_path.stem
    if nombre_sin_email != (escenario == 'sin_email'):
        raise ValueError('La vista del modelo anterior no coincide con --escenario')
    modelo_anterior = cargar_modelo(anterior_path)
    pipeline_original = modelo_anterior.pipeline
    if not isinstance(pipeline_original.steps[0][1], TfidfVectorizer):
        raise TypeError('El modelo original debe incluir TF-IDF de familia A')
    tfidf_origen = pipeline_original.steps[0][1]
    clasificador_origen = pipeline_original.steps[-1][1]
    hiperparametros = dict(
        C=float(clasificador_origen.C),
        ngram_range=list(tfidf_origen.ngram_range),
        stop_words=(None if tfidf_origen.stop_words is None
                    else sorted(tfidf_origen.stop_words)),
        min_df=tfidf_origen.min_df,
        max_df=tfidf_origen.max_df,
        strip_accents=tfidf_origen.strip_accents,
        sublinear_tf=bool(tfidf_origen.sublinear_tf),
        class_weight='recalculado exclusivamente con cada train',
    )

    # El directorio de salida no puede existir: protege resultados anteriores.
    salida = Path(salida).resolve()
    if salida.exists():
        raise FileExistsError('La carpeta de candidatos debe ser nueva: ' + str(salida))

    h = leer(historico)
    nuevos_df = leer(nuevos, 'real')
    test_df = leer(test_reservado, 'real')
    if 'split' in h.columns and h['split'].eq('test').any():
        raise ValueError('El histórico contiene mensajes del test reservado')
    if 'split' in nuevos_df.columns and nuevos_df['split'].eq('test').any():
        raise ValueError('Los nuevos datos no deben contener test')

    h['reserva'] = False
    nuevos_df['reserva'] = False
    test_df['reserva'] = True
    todos = pd.concat([test_df, h, nuevos_df], ignore_index=True)
    if escenario == 'sin_email':
        todos = todos.loc[~es_email_serie(todos)].copy()

    contradicciones = todos.groupby('clave')['es_phishing'].nunique()
    if contradicciones.gt(1).any():
        raise ValueError('Hay textos duplicados con etiquetas contradictorias')

    # Si se repite una fila, conservar primero test; luego real; luego sintético.
    todos = (todos.sort_values(['reserva', 'origen'], ascending=[False, True],
                               kind='stable')
             .drop_duplicates('clave').reset_index(drop=True))
    todos['grupo'] = agrupar_campanas(todos)
    test = todos.loc[todos['reserva']].copy()
    grupos_test = set(test['grupo'])
    train = todos.loc[~todos['reserva'] & ~todos['grupo'].isin(grupos_test)].copy()
    reales = train.loc[train['origen'].eq('real')].reset_index(drop=True)
    sinteticos = train.loc[train['origen'].eq('sintetico')].copy()

    if len(test) < 2 or test['es_phishing'].nunique() != 2:
        raise ValueError('El test real debe conservar ambas clases')
    if reales['es_phishing'].nunique() != 2 or reales['grupo'].nunique() < N_FOLDS:
        raise ValueError('El train real no admite 5 folds con grupos y dos clases')

    validacion = StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=SEMILLA_GLOBAL,
    )
    oof = np.full(len(reales), np.nan, dtype=float)
    for it, iv in validacion.split(reales, reales['es_phishing'], reales['grupo']):
        val = reales.iloc[iv]
        train_real = reales.iloc[it]
        if val['es_phishing'].nunique() != 2 or train_real['es_phishing'].nunique() != 2:
            raise ValueError('Un fold no contiene las dos clases')
        sint_seguros = sinteticos.loc[~sinteticos['grupo'].isin(val['grupo'])]
        fold_train = pd.concat([train_real, sint_seguros], ignore_index=True)
        oof[iv] = entrenar(fold_train, pipeline_original).decision_function(val['texto'])

    umbral = seleccionar_umbral_f1(reales['es_phishing'], oof)
    candidato = DetectorPhishing(
        entrenar(train, pipeline_original), umbral, 'margen_decision')
    scores_previo = modelo_anterior.score_phishing(test['mensaje'].tolist())
    scores_nuevo = candidato.score_phishing(test['mensaje'].tolist())

    informe = dict(
        escenario=escenario,
        configuracion=dict(hiperparametros_svm_original=hiperparametros,
                           semilla=SEMILLA_GLOBAL, folds=N_FOLDS,
                           umbral_sbert=UMBRAL_SBERT_CAMPANAS,
                           recall_minimo=RECALL_MINIMO_PHISHING),
        n_train=int(len(train)), n_reales=int(len(reales)),
        n_sinteticos=int(len(sinteticos)),
        excluidos_por_cruce_test=int((~todos['reserva'] &
                                      todos['grupo'].isin(grupos_test)).sum()),
        umbral_nuevo=float(umbral),
        validacion_oof=metricas(reales, oof, umbral),
        test_anterior=metricas(test, scores_previo, modelo_anterior.umbral),
        test_candidato=metricas(test, scores_nuevo, umbral),
        advertencia='El test es reservado: las cifras se informan, no se usan para seleccionar el candidato.',
        advertencia_calibracion=(
            'El candidato se exporta solo con márgenes SVM. '
            'La sigmoide del modelo anterior no puede reutilizarse: '
            'para publicar probabilidades deben obtenerse nuevos '
            'márgenes OOF agrupados y evaluarse el calibrador por separado.'
        ),
    )
    salida.mkdir(parents=True, exist_ok=False)
    archivo = salida / 'modelo_svm_candidato.joblib'
    joblib.dump(candidato, archivo)
    restaurado = cargar_modelo(archivo)
    assert np.array_equal(restaurado.predict(test['mensaje'].tolist()),
                          candidato.predict(test['mensaje'].tolist()))
    (salida / 'metricas.json').write_text(
        json.dumps(informe, ensure_ascii=False, indent=2), encoding='utf-8')
    (salida / 'huella_candidato.sha256').write_text(
        hashlib.sha256(archivo.read_bytes()).hexdigest() + '\n', encoding='utf-8')
    return informe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for nombre in ('historico', 'nuevos', 'test', 'anterior', 'salida'):
        parser.add_argument('--' + nombre, required=True)
    parser.add_argument('--escenario', choices=['con_email', 'sin_email'], required=True)
    argumentos = parser.parse_args()
    resultado = reentrenar(
        argumentos.historico, argumentos.nuevos, argumentos.test,
        argumentos.anterior, argumentos.salida, argumentos.escenario,
    )
    print(json.dumps(resultado, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
