"""API local: descubre modelos PyTorch y SVM sin editar el servidor.

Cada red .pt incluye pesos + arquitectura + vocabulario + umbral.
Los SVM se exportan como paquetes .joblib confiables.
"""

from __future__ import annotations

import base64
import os
import re
import secrets
import time
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "modelos"

# Exactamente el preprocesamiento de los modelos CNN/LSTM/GRU del notebook.
PATRON_URL = re.compile(
    r"(?i)(?:https?://|www\.)\S+|\b[a-z0-9.-]+\.(?:com|net|org|uy|cc|top|click|xyz|vip|help|cfd|ly|biz|info)(?:/\S*)?"
)
PATRON_EMAIL = re.compile(r"(?i)\b[\w.+%-]+@[\w.-]+\.[a-z]{2,}\b")
PATRON_MONTO = re.compile(r"\$\s*\d+(?:[.,]\d+)*")
PATRON_NUM_LARGO = re.compile(r"\b\d{5,}\b")
PATRON_TOKENS = re.compile(r"(?u)\b\w+\b|[!?¡¿]")


def normalizar_texto(texto: str) -> str:
    texto = unicodedata.normalize("NFKC", str(texto)).lower()
    texto = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]", "", texto)
    texto = PATRON_EMAIL.sub(" email ", texto)
    texto = PATRON_URL.sub(" url ", texto)
    texto = PATRON_MONTO.sub(" monto ", texto)
    texto = PATRON_NUM_LARGO.sub(" numero ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def tokenizar(texto: str) -> list[str]:
    return PATRON_TOKENS.findall(texto)


def codificar_uno(texto: str, vocabulario: dict[str, int], max_len: int, normalizar=None) -> list[int]:
    tokens = tokenizar((normalizar or normalizar_texto)(texto))
    if len(tokens) > max_len:
        comienzo = max_len // 2
        tokens = tokens[:comienzo] + tokens[-(max_len - comienzo):]
    ids = [int(vocabulario.get(token, 1)) for token in tokens]
    return ids + [0] * (max_len - len(ids))


class MensajeEntrada(BaseModel):
    mensaje: str = Field(min_length=1, max_length=4000)
    modelo: str | None = None


class MotorRed:
    """Reconstruye CNN, LSTM o GRU según la metadata real del .pt."""

    def __init__(self, path: Path):
        try:
            import torch
            from torch import nn
        except ImportError as exc:
            raise ValueError("Falta PyTorch. Ejecutá pip install -r requirements.txt.") from exc

        # No deserializar clases Python arbitrarias desde archivos .pt.
        contenido = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(contenido, dict):
            raise ValueError("El .pt debe contener un diccionario con metadata y state_dict.")
        arquitectura = str(contenido.get("arquitectura", "")).upper()
        if arquitectura not in {"CNN", "LSTM", "GRU"}:
            raise ValueError("Falta una arquitectura válida (CNN, LSTM o GRU) en el .pt.")
        campos = {"state_dict", "vocab", "max_len", "umbral", "escenario"}
        faltantes = campos - contenido.keys()
        if faltantes:
            raise ValueError("Faltan datos en el .pt: " + ", ".join(sorted(faltantes)))

        self.arquitectura = arquitectura
        self.escenario = str(contenido["escenario"])
        self.nombre = f"{arquitectura} · {self.escenario}"
        self.epocas = int(contenido.get("epocas_ejecutadas", 0))
        self.mejor_epoca = int(contenido.get("mejor_epoca", 0))
        self.vocabulario = contenido["vocab"]
        self.max_len = int(contenido["max_len"])
        self.umbral = float(contenido["umbral"])
        estado = contenido["state_dict"]

        if not isinstance(self.vocabulario, dict) or not isinstance(estado, dict):
            raise ValueError("El vocabulario o los pesos del .pt son inválidos.")
        n_vocab, dimension = estado["embedding.weight"].shape
        if len(self.vocabulario) != n_vocab:
            raise ValueError("El vocabulario no coincide con la matriz embedding.")
        if not (0 < self.umbral < 1 and 1 <= self.max_len <= 2048):
            raise ValueError("Umbral o longitud máxima fuera de rango.")

        if arquitectura == "CNN":
            capas = [estado[f"convoluciones.{i}.weight"] for i in range(3)]
            configuracion_cnn = [(int(c.shape[0]), int(c.shape[2])) for c in capas]
            if any(int(c.shape[1]) != dimension for c in capas):
                raise ValueError("Los filtros CNN no coinciden con la dimensión del embedding.")
            hidden = None
        else:
            configuracion_cnn = []
            hidden = int(estado["rnn.weight_hh_l0"].shape[1])

        class ClasificadorTexto(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(n_vocab, dimension, padding_idx=0)
                self.dropout = nn.Dropout(0.30)
                if arquitectura == "CNN":
                    self.convoluciones = nn.ModuleList([
                        nn.Conv1d(dimension, filtros, kernel_size=k, padding="same")
                        for filtros, k in configuracion_cnn
                    ])
                    self.final = nn.Linear(sum(f for f, _ in configuracion_cnn), 1)
                else:
                    rnn = nn.LSTM if arquitectura == "LSTM" else nn.GRU
                    self.rnn = rnn(input_size=dimension, hidden_size=hidden, batch_first=True)
                    self.final = nn.Linear(hidden, 1)

            def forward(self, x):
                emb = self.embedding(x)
                if arquitectura == "CNN":
                    emb = emb.transpose(1, 2)
                    canales = [torch.relu(c(emb)).amax(dim=2) for c in self.convoluciones]
                    salida = torch.cat(canales, dim=1)
                else:
                    largos = (x != 0).sum(dim=1).clamp(min=1).cpu()
                    empacada = nn.utils.rnn.pack_padded_sequence(
                        emb, largos, batch_first=True, enforce_sorted=False
                    )
                    _, estado_rnn = self.rnn(empacada)
                    if arquitectura == "LSTM":
                        estado_rnn = estado_rnn[0]
                    salida = estado_rnn[-1]
                return self.final(self.dropout(salida)).squeeze(-1)

        self.torch = torch
        self.modelo = ClasificadorTexto()
        self.modelo.load_state_dict(estado, strict=True)
        self.modelo.eval()

    def predecir(self, mensaje: str) -> dict[str, Any]:
        if not tokenizar(normalizar_texto(mensaje)):
            raise ValueError("El mensaje no contiene palabras analizables.")
        ids = codificar_uno(mensaje, self.vocabulario, self.max_len)
        tensor = self.torch.tensor([ids], dtype=self.torch.long)
        inicio = time.perf_counter()
        with self.torch.inference_mode():
            puntuacion = float(self.torch.sigmoid(self.modelo(tensor)).item())
        duracion_ms = (time.perf_counter() - inicio) * 1000
        return {
            "es_phishing": puntuacion >= self.umbral,
            "porcentaje_phishing": round(puntuacion * 100, 2),
            "umbral_porcentaje": round(self.umbral * 100, 2),
            "tiempo_ms": round(duracion_ms, 1),
            "modelo": self.nombre,
            "puntaje_disponible": True,
        }


class MotorRedNumpy:
    """Misma red que MotorRed, pero leída de un .npz y calculada con NumPy (sin PyTorch)."""

    def __init__(self, path: Path):
        from motor_numpy import RedNumpy
        self.red = RedNumpy(path)
        for atributo in ("arquitectura", "escenario", "nombre", "epocas", "mejor_epoca",
                         "vocabulario", "max_len", "umbral"):
            setattr(self, atributo, getattr(self.red, atributo))

    def predecir(self, mensaje: str) -> dict[str, Any]:
        if not tokenizar(normalizar_texto(mensaje)):
            raise ValueError("El mensaje no contiene palabras analizables.")
        normalizar = None
        if getattr(self.red, "preprocesamiento", "") == "normalizar_v24":
            from motor_lineal import normalizar_v24 as normalizar
        ids = codificar_uno(mensaje, self.vocabulario, self.max_len, normalizar)
        inicio = time.perf_counter()
        puntuacion = self.red.puntaje(ids)
        duracion_ms = (time.perf_counter() - inicio) * 1000
        return {
            "es_phishing": puntuacion >= self.umbral,
            "porcentaje_phishing": round(puntuacion * 100, 2),
            "umbral_porcentaje": round(self.umbral * 100, 2),
            "tiempo_ms": round(duracion_ms, 1),
            "modelo": self.nombre,
            "puntaje_disponible": True,
        }


class MotorSVM:
    """Usa un pipeline sklearn o un vectorizador + clasificador en .joblib."""

    def __init__(self, path: Path):
        try:
            import joblib
        except ImportError as exc:
            raise ValueError("Falta joblib. Ejecutá pip install -r requirements.txt.") from exc

        # joblib es pickle: abrir únicamente .joblib propios y confiables.
        contenido = joblib.load(path)
        if isinstance(contenido, dict):
            self.modelo = contenido.get("pipeline")
            if self.modelo is None:
                self.modelo = contenido.get("modelo")
            self.vectorizador = contenido.get("vectorizador")
            self.escenario = str(contenido.get("escenario", "sin_indicar"))
            self.preprocesamiento = str(contenido.get("preprocesamiento", "ninguno"))
            self.umbral = float(contenido.get("umbral", 0.5))
        else:
            self.modelo = contenido
            self.vectorizador = None
            self.escenario = "sin_indicar"
            self.preprocesamiento = "ninguno"
            self.umbral = 0.5

        if self.modelo is None or not hasattr(self.modelo, "predict"):
            raise ValueError("El .joblib no contiene un clasificador o pipeline entrenado.")
        if self.vectorizador is None and not hasattr(self.modelo, "steps"):
            raise ValueError("Falta vectorizador: exportá un pipeline TF-IDF+SVM o ambos objetos.")
        if self.preprocesamiento not in {"ninguno", "normalizar"}:
            raise ValueError("preprocesamiento debe ser 'ninguno' o 'normalizar'.")
        if not (0 < self.umbral < 1):
            raise ValueError("El umbral del SVM es inválido.")

        self.arquitectura = "SVM"
        self.nombre = f"SVM · {self.escenario}"
        self.epocas = None
        self.mejor_epoca = None

    def predecir(self, mensaje: str) -> dict[str, Any]:
        texto = normalizar_texto(mensaje) if self.preprocesamiento == "normalizar" else mensaje
        if not tokenizar(normalizar_texto(texto)):
            raise ValueError("El mensaje no contiene palabras analizables.")
        datos = self.vectorizador.transform([texto]) if self.vectorizador is not None else [texto]
        inicio = time.perf_counter()
        if hasattr(self.modelo, "predict_proba"):
            probabilidades = self.modelo.predict_proba(datos)[0]
            clases = list(self.modelo.classes_)
            positivos = [i for i, clase in enumerate(clases)
                         if str(clase).lower() in {"1", "true", "phishing"}]
            if len(positivos) != 1:
                raise ValueError("El SVM debe usar la clase positiva 1 (phishing).")
            puntuacion = float(probabilidades[positivos[0]])
            es_phishing = puntuacion >= self.umbral
            porcentaje = round(puntuacion * 100, 2)
            umbral = round(self.umbral * 100, 2)
        else:
            prediccion = self.modelo.predict(datos)[0]
            es_phishing = str(prediccion).lower() in {"1", "true", "phishing"}
            porcentaje = None  # LinearSVC sin calibrar no entrega probabilidades.
            umbral = None
        duracion_ms = (time.perf_counter() - inicio) * 1000
        return {
            "es_phishing": bool(es_phishing),
            "porcentaje_phishing": porcentaje,
            "umbral_porcentaje": umbral,
            "tiempo_ms": round(duracion_ms, 1),
            "modelo": self.nombre,
            "puntaje_disponible": porcentaje is not None,
        }


modelos: dict[str, MotorRed | MotorRedNumpy | MotorSVM] = {}
fallidos: list[dict[str, str]] = []
predeterminado: str | None = None


def archivos_modelos() -> list[Path]:
    """Primero carpeta modelos/, luego la raíz (compatibilidad con la demo anterior)."""
    rutas = []
    for carpeta in (MODELS_DIR, BASE_DIR):
        if carpeta.is_dir():
            rutas.extend(p for p in carpeta.iterdir()
                         if p.is_file() and p.suffix.lower() in {".pt", ".npz", ".joblib", ".json"})
    # Si un modelo está en .pt y en .npz, se usa el .npz (no necesita PyTorch).
    rutas = [p for p in rutas if not (p.suffix.lower() == ".pt" and p.with_suffix(".npz").exists())]
    # Los .json solo cuentan si son modelos TF-IDF lineales de la Familia A.
    from motor_lineal import es_modelo_lineal
    rutas = [p for p in rutas if p.suffix.lower() != ".json" or es_modelo_lineal(p)]
    return sorted(rutas, key=lambda p: (p.parent != MODELS_DIR, p.name.lower()))


def recargar_modelos() -> None:
    global modelos, fallidos, predeterminado
    nuevos: dict[str, MotorRed | MotorRedNumpy | MotorSVM] = {}
    errores: list[dict[str, str]] = []
    for path in archivos_modelos():
        identificador = path.relative_to(BASE_DIR).as_posix()
        try:
            sufijo = path.suffix.lower()
            if sufijo == ".json":
                from motor_lineal import MotorLineal
                motor = MotorLineal(path)
            else:
                motor = (MotorRed(path) if sufijo == ".pt" else
                         MotorRedNumpy(path) if sufijo == ".npz" else MotorSVM(path))
            nuevos[identificador] = motor
        except Exception as exc:
            # Los modelos defectuosos no bloquean el uso de los demás.
            errores.append({"archivo": identificador, "detalle": str(exc)})
    preferidos = [clave for clave, motor in nuevos.items()
                  if motor.arquitectura == "GRU" and motor.escenario == "sin_email_aumentado"]
    elegido = preferidos[0] if preferidos else next(iter(nuevos), None)
    modelos, fallidos, predeterminado = nuevos, errores, elegido


@asynccontextmanager
async def lifespan(_app: FastAPI):
    recargar_modelos()
    yield


app = FastAPI(title="24Defend · Detector de mensajes", lifespan=lifespan,
              docs_url=None, redoc_url=None)

# En Vercel no siempre se ejecuta el lifespan: se cargan los modelos al importar.
recargar_modelos()

# Contraseña opcional: si existe la variable de entorno DEMO_CLAVE, el navegador
# la pide antes de mostrar la página (usuario: cualquiera). Sin la variable, la app queda abierta.
CLAVE = os.environ.get("DEMO_CLAVE", "")


@app.middleware("http")
async def pedir_clave(request: Request, call_next):
    if CLAVE:
        encabezado = request.headers.get("authorization", "")
        clave_recibida = ""
        if encabezado.lower().startswith("basic "):
            try:
                clave_recibida = base64.b64decode(encabezado[6:]).decode("utf-8").split(":", 1)[1]
            except Exception:
                clave_recibida = ""
        if not secrets.compare_digest(clave_recibida.encode(), CLAVE.encode()):
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="24Defend"'})
    return await call_next(request)


@app.get("/", include_in_schema=False)
def pagina() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html", media_type="text/html")


@app.get("/api/estado")
def estado() -> dict[str, Any]:
    disponibles = [
        {"id": clave, "nombre": motor.nombre, "arquitectura": motor.arquitectura,
         "escenario": motor.escenario, "epocas_ejecutadas": motor.epocas,
         "mejor_epoca": motor.mejor_epoca}
        for clave, motor in modelos.items()
    ]
    if disponibles:
        detalle = f"{len(disponibles)} modelo(s) disponible(s)"
    elif fallidos:
        detalle = "No se pudo cargar ningún modelo. Revisá los archivos y los avisos."
    else:
        detalle = "Copiá los archivos .pt o .joblib en la carpeta modelos/."
    return {"listo": bool(disponibles), "detalle": detalle, "modelos": disponibles,
            "errores": fallidos, "predeterminado": predeterminado}


@app.post("/api/recargar")
def recargar() -> dict[str, Any]:
    recargar_modelos()
    return estado()


@app.post("/api/predecir")
def predecir(entrada: MensajeEntrada) -> dict[str, Any]:
    if not entrada.mensaje.strip():
        raise HTTPException(status_code=422, detail="Ingresá un mensaje para analizar.")
    if not modelos:
        raise HTTPException(status_code=503, detail="No hay modelos disponibles. Revisá /api/estado.")
    elegido = entrada.modelo or predeterminado
    if elegido not in modelos:
        raise HTTPException(status_code=400, detail="Modelo no disponible. Actualizá la lista.")
    try:
        return {**modelos[elegido].predecir(entrada.mensaje), "modelo_id": elegido}
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

