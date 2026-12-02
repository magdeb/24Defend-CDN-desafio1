"""Inferencia de las redes CNN, LSTM y GRU usando solo NumPy.

En Vercel no entra PyTorch (pesa varios cientos de MB). Para predecir no hace
falta: alcanza con los pesos y las mismas cuentas que hace PyTorch en el forward.
Los .pt se convierten una vez a .npz con convertir_a_numpy.py y la app lee el .npz.

Las ecuaciones siguen la convención de PyTorch (orden de compuertas incluido),
así que las predicciones coinciden con las del modelo original.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class RedNumpy:
    def __init__(self, path: Path):
        datos = np.load(path, allow_pickle=False)
        meta = json.loads(str(datos["__meta__"]))
        self.arquitectura = meta["arquitectura"].upper()
        if self.arquitectura not in {"CNN", "LSTM", "GRU"}:
            raise ValueError("Arquitectura no compatible en el .npz.")
        self.escenario = meta["escenario"]
        self.vocabulario = meta["vocab"]
        self.max_len = int(meta["max_len"])
        self.umbral = float(meta["umbral"])
        # Las redes exportadas por el notebook final usan su normalización (fechas, montos, números).
        self.preprocesamiento = meta.get("preprocesamiento", "")
        self.epocas = int(meta.get("epocas_ejecutadas", 0))
        self.mejor_epoca = int(meta.get("mejor_epoca", 0))
        self.nombre = f"{self.arquitectura} · {self.escenario}"
        self.w = {k: datos[k].astype(np.float64) for k in datos.files if k != "__meta__"}
        if len(self.vocabulario) != self.w["embedding.weight"].shape[0]:
            raise ValueError("El vocabulario no coincide con la matriz embedding.")

    def _rnn(self, x):
        w = self.w
        W_ih, W_hh = w["rnn.weight_ih_l0"], w["rnn.weight_hh_l0"]
        b_ih, b_hh = w["rnn.bias_ih_l0"], w["rnn.bias_hh_l0"]
        H = W_hh.shape[1]
        h = np.zeros(H)
        c = np.zeros(H)
        for x_t in x:   # solo los tokens reales: equivale a pack_padded_sequence
            gi = W_ih @ x_t + b_ih
            gh = W_hh @ h + b_hh
            if self.arquitectura == "GRU":   # compuertas r, z, n
                r = _sigmoid(gi[:H] + gh[:H])
                z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
                n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
                h = (1 - z) * n + z * h
            else:                            # LSTM: compuertas i, f, g, o
                g = gi + gh
                i, f = _sigmoid(g[:H]), _sigmoid(g[H:2 * H])
                gg, o = np.tanh(g[2 * H:3 * H]), _sigmoid(g[3 * H:])
                c = f * c + i * gg
                h = o * np.tanh(c)
        return h

    def _cnn(self, emb):
        salidas = []
        i = 0
        while f"convoluciones.{i}.weight" in self.w:
            W, b = self.w[f"convoluciones.{i}.weight"], self.w[f"convoluciones.{i}.bias"]
            k = W.shape[2]
            izq = (k - 1) // 2                       # padding="same" de PyTorch
            x = np.pad(emb, ((izq, k - 1 - izq), (0, 0)))
            ventanas = np.stack([x[t:t + k] for t in range(emb.shape[0])])   # (L, k, D)
            conv = np.einsum("lkd,fdk->lf", ventanas, W) + b
            salidas.append(np.maximum(conv, 0).max(axis=0))
            i += 1
        return np.concatenate(salidas)

    def puntaje(self, ids: list[int]) -> float:
        emb = self.w["embedding.weight"][np.asarray(ids)]
        if self.arquitectura == "CNN":
            rep = self._cnn(emb)                     # la CNN ve también el relleno
        else:
            largo = max(1, sum(1 for t in ids if t != 0))
            rep = self._rnn(emb[:largo])
        logit = self.w["final.weight"] @ rep + self.w["final.bias"]
        return float(_sigmoid(logit[0]))
