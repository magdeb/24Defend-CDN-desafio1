"""Inferencia del SVM 20/80 aumentado de 24Defend.

Cargar solamente archivos joblib producidos por el proyecto y de confianza.
La salida incluye el margen y, para el SVM final, probabilidad calibrada.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression


RUTA_PROYECTO = Path(__file__).resolve().parent
CARPETA_FAMILIA_A = RUTA_PROYECTO / 'modelos_exportados' / 'familia_a'
# La sección de modelo definitivo ajusta este SVM con todos los datos
# después de cerrar las evaluaciones. Es el artefacto de producción.
MODELO_PREFERIDO = (
    CARPETA_FAMILIA_A / '20_80_aumentada__svm_final_todos_los_datos.joblib'
)
CALIBRADOR_PREFERIDO = (
    CARPETA_FAMILIA_A / 'calibrador_sigmoide_svm_final.joblib'
)
METADATOS_PREFERIDOS = CARPETA_FAMILIA_A / 'metadatos_svm_final.json'

if str(CARPETA_FAMILIA_A) not in sys.path:
    sys.path.insert(0, str(CARPETA_FAMILIA_A))

from detector_familia_a import DetectorPhishing  # noqa: E402


def cargar_modelo(ruta):
    """Carga y comprueba el SVM del proyecto; nunca usar con archivos ajenos."""
    archivo = Path(ruta).expanduser().resolve()
    if not archivo.is_file():
        raise FileNotFoundError(f'No se encontró el modelo: {archivo}')

    detector = joblib.load(archivo)  # Solo fuentes confiables.
    if not isinstance(detector, DetectorPhishing):
        raise ValueError('El archivo no es un detector de la familia A')
    if not isinstance(detector.pipeline.steps[-1][1], LinearSVC):
        raise ValueError('El clasificador no es el LinearSVC esperado')
    if (detector.tipo_score != 'margen_decision'
            or not np.isfinite(detector.umbral)
            or list(detector.pipeline.classes_) != [0, 1]):
        raise ValueError('Configuración del SVM incompatible')
    return detector


def predecir_mensaje(mensaje, detector, ruta_modelo=None):
    """Etiqueta por umbral original y probabilidad si el final está calibrado.

    El margen del SVM y la probabilidad son magnitudes diferentes.
    """
    resultado = detector.clasificar(mensaje)
    if ruta_modelo is None or Path(ruta_modelo).resolve() != MODELO_PREFERIDO.resolve():
        return resultado
    if not CALIBRADOR_PREFERIDO.is_file():
        raise FileNotFoundError(
            'Falta el calibrador SVM final: ejecutar la celda de calibración de probabilidades')
    if not METADATOS_PREFERIDOS.is_file():
        raise FileNotFoundError('Faltan metadatos para verificar la calibración')
    metadatos = json.loads(METADATOS_PREFERIDOS.read_text(encoding='utf-8'))
    ficha_cal = metadatos.get('calibracion', {})
    sha_modelo = hashlib.sha256(Path(ruta_modelo).read_bytes()).hexdigest()
    sha_calibrador = hashlib.sha256(CALIBRADOR_PREFERIDO.read_bytes()).hexdigest()
    if sha_modelo != metadatos.get('sha256_modelo'):
        raise ValueError('El SVM no coincide con el modelo de los metadatos')
    if sha_calibrador != ficha_cal.get('sha256'):
        raise ValueError('El calibrador no corresponde a esta versión del SVM')
    if (ficha_cal.get('base') != '20_80_aumentado'
            or ficha_cal.get('escenario') != 'Con email'
            or ficha_cal.get('modelo') != 'SVM'):
        raise ValueError('Metadatos de calibración de otra variante')
    if not np.isclose(detector.umbral, ficha_cal.get('umbral_margen', np.nan)):
        raise ValueError('El calibrador corresponde a otro umbral operativo')
    calibrador = joblib.load(CALIBRADOR_PREFERIDO)  # Solo archivos confiables.
    if not isinstance(calibrador, LogisticRegression) or list(calibrador.classes_) != [0, 1]:
        raise ValueError('El calibrador es incompatible')
    margen = float(resultado['puntuacion'])
    resultado['probabilidad_phishing'] = float(
        calibrador.predict_proba(np.array([[margen]]))[0, 1])
    resultado['umbral_probabilidad'] = float(
        calibrador.predict_proba(np.array([[float(detector.umbral)]]))[0, 1])
    resultado['tipo_probabilidad'] = 'sigmoide_ajustada_sobre_margenes_OOF'
    resultado['nota_probabilidad'] = (
        'Estimación calibrada sobre mensajes reales de la base 20/80; '
        'no equivale a prevalencia poblacional comprobada.'
    )
    return resultado


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modelo', default=str(MODELO_PREFERIDO),
                        help='Ruta a un joblib SVM confiable del proyecto')
    parser.add_argument('--mensaje', required=True,
                        help='Texto del mensaje que se desea evaluar')
    args = parser.parse_args()
    resultado = predecir_mensaje(
        args.mensaje, cargar_modelo(args.modelo), ruta_modelo=args.modelo)
    print(json.dumps(resultado, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
