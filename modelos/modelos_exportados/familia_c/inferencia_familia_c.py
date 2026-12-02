"""Carga modelos de Familia C (base 20/80) para inferencia local."""
from pathlib import Path
import json
import joblib
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from normalizacion_24defend import normalizar_texto

def cargar_embeddings(ruta_clasificador, ruta_encoder, dispositivo='cpu'):
    """C1: cargar clasificador LR/SVM y su encoder BETO/RoUBERTa local."""
    ruta_clasificador = Path(ruta_clasificador)
    meta = json.loads(ruta_clasificador.with_suffix('.json').read_text(encoding='utf-8'))
    tok = AutoTokenizer.from_pretrained(ruta_encoder, local_files_only=True)
    encoder = AutoModel.from_pretrained(
        ruta_encoder, local_files_only=True).to(dispositivo).eval()
    clasificador = joblib.load(ruta_clasificador)
    return clasificador, encoder, tok, meta

@torch.no_grad()
def probabilidades_embeddings(clasificador, encoder, tok, meta, textos, batch_size=32):
    if isinstance(textos, str):
        textos = [textos]
    textos = [normalizar_texto(t) for t in textos]
    matrices = []
    for inicio in range(0, len(textos), batch_size):
        entradas = tok(textos[inicio:inicio+batch_size], return_tensors='pt',
                       padding=True, truncation=True, max_length=int(meta['max_len']))
        entradas = {k: v.to(encoder.device) for k, v in entradas.items()}
        h = encoder(**entradas).last_hidden_state
        mascara = entradas['attention_mask'].unsqueeze(-1).float()
        matrices.append(((h * mascara).sum(1) / mascara.sum(1)).float().cpu().numpy())
    return clasificador.predict_proba(np.concatenate(matrices))[:, 1]

def cargar_finetune(ruta, dispositivo='cpu'):
    """C2: modelo fine-tuned con pesos y tokenizador propios."""
    tok = AutoTokenizer.from_pretrained(ruta, local_files_only=True)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        ruta, local_files_only=True).to(dispositivo).eval()
    meta = json.loads((Path(ruta) / 'exportacion.json').read_text(encoding='utf-8'))
    return modelo, tok, meta

@torch.no_grad()
def probabilidades_finetune(modelo, tok, meta, textos, batch_size=32):
    if isinstance(textos, str):
        textos = [textos]
    textos = [normalizar_texto(t) for t in textos]
    salida = []
    for inicio in range(0, len(textos), batch_size):
        entradas = tok(textos[inicio:inicio+batch_size], return_tensors='pt',
                       padding=True, truncation=True, max_length=int(meta['max_len']))
        entradas = {k: v.to(modelo.device) for k, v in entradas.items()}
        salida.append(torch.softmax(modelo(**entradas).logits, dim=-1)[:, 1]
                      .float().cpu().numpy())
    return np.concatenate(salida)
