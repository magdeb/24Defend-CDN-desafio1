"""Exportadores para usar desde el notebook con los modelos ya entrenados.

La app detecta automáticamente los checkpoints que guardes en modelos/.
"""

from pathlib import Path


def exportar_redes(modelos_entrenados, preparaciones, resultados_df, historias,
                   seleccion=None, carpeta="modelos"):
    """Exporta checkpoints completos de CNN, LSTM y/o GRU.

    Ejemplo:
        exportar_redes(modelos_entrenados, preparaciones, resultados_df, historias,
                       seleccion=[('sin_email', 'GRU'), ('sin_email', 'LSTM')])
    """
    import torch

    if seleccion is None:
        seleccion = list(modelos_entrenados)
    destino = Path(carpeta)
    destino.mkdir(parents=True, exist_ok=True)
    rutas = []
    for escenario, arquitectura in seleccion:
        arquitectura = arquitectura.upper()
        clave = (escenario, arquitectura)
        if arquitectura not in {"CNN", "LSTM", "GRU"}:
            raise ValueError(f"Arquitectura no compatible: {arquitectura}")
        modelo = modelos_entrenados[clave]
        prep = preparaciones[escenario]
        filas = resultados_df.loc[
            (resultados_df["escenario"] == escenario) &
            (resultados_df["modelo"] == arquitectura)
        ]
        if len(filas) != 1:
            raise ValueError(f"No hay exactamente un umbral para {clave}.")
        historia = historias[clave]
        checkpoint = {
            "arquitectura": arquitectura,
            "escenario": escenario,
            "state_dict": {k: v.detach().cpu() for k, v in modelo.state_dict().items()},
            "vocab": dict(prep["vocab"]),
            "max_len": int(prep["max_len"]),
            "umbral": float(filas.iloc[0]["umbral_val"]),
            "epocas_ejecutadas": len(historia),
            "mejor_epoca": int(historia["loss_val"].astype(float).argmin()) + 1,
        }
        ruta = destino / f"{arquitectura.lower()}_{escenario}.pt"
        torch.save(checkpoint, ruta)
        rutas.append(ruta)
        print("Exportado:", ruta)
    return rutas


def exportar_svm(modelo, vectorizador=None, escenario="sin_email",
                 preprocesamiento="ninguno", umbral=0.5,
                 ruta="modelos/svm_sin_email.joblib"):
    """Exporta un pipeline TF-IDF+SVM o SVM y vectorizador ya entrenados.

    Para un SVM sin predict_proba, la demo muestra la etiqueta, no un % inventado.
    El parámetro preprocesamiento debe reflejar exactamente el entrenamiento.
    """
    import joblib

    if preprocesamiento not in {"ninguno", "normalizar"}:
        raise ValueError("preprocesamiento: 'ninguno' o 'normalizar'.")
    paquete = {
        "modelo": modelo,
        "vectorizador": vectorizador,
        "arquitectura": "SVM",
        "escenario": escenario,
        "umbral": float(umbral),
        "preprocesamiento": preprocesamiento,
    }
    destino = Path(ruta)
    destino.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquete, destino)
    print("Exportado:", destino)
    return destino

