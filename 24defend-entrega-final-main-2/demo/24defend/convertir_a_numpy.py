"""Convierte los .pt de las redes a .npz para usarlos sin PyTorch (por ejemplo en Vercel).

Se corre una vez, en una compu que tenga PyTorch:
    python convertir_a_numpy.py
Lee cada modelos/*.pt y escribe al lado un .npz con los mismos pesos y metadata.
"""
import json
from pathlib import Path

import numpy as np
import torch

CARPETA = Path(__file__).resolve().parent / "modelos"

for pt in sorted(CARPETA.glob("*.pt")):
    c = torch.load(pt, map_location="cpu", weights_only=True)
    meta = {k: v for k, v in c.items() if k != "state_dict"}
    pesos = {k: v.detach().cpu().numpy() for k, v in c["state_dict"].items()}
    np.savez_compressed(pt.with_suffix(".npz"), __meta__=np.array(json.dumps(meta)), **pesos)
    print("OK", pt.with_suffix(".npz").name)
