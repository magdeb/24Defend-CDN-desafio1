"""Recarga CNN/LSTM/GRU exportadas en 20/80."""
import re
import numpy as np
import torch
from torch import nn
from normalizacion_24defend import normalizar_texto

PATRON_TOKENS = re.compile(r'(?u)\b\w+\b|[!?¡¿]')

def tokenizar(texto):
    return PATRON_TOKENS.findall(texto)

def codificar(textos, vocab, max_len):
    X = np.zeros((len(textos), max_len), dtype=np.int64)
    for i, texto in enumerate(textos):
        tokens = tokenizar(texto)
        if len(tokens) > max_len:
            comienzo = max_len // 2
            tokens = tokens[:comienzo] + tokens[-(max_len-comienzo):]
        ids = [vocab.get(tok, 1) for tok in tokens]
        X[i, :len(ids)] = ids
    return X

class ClasificadorTexto(nn.Module):
    def __init__(self, arquitectura, matriz_embeddings, *, hidden, dropout):
        super().__init__()
        if arquitectura not in ('CNN', 'LSTM', 'GRU'):
            raise ValueError('Arquitectura no contemplada: ' + arquitectura)
        self.arquitectura = arquitectura
        n_vocab, dimension = matriz_embeddings.shape
        self.embedding = nn.Embedding(n_vocab, dimension, padding_idx=0)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.from_numpy(matriz_embeddings))
        self.embedding.weight.requires_grad_(True)
        self.dropout = nn.Dropout(dropout)

        if arquitectura == 'CNN':
            self.convoluciones = nn.ModuleList([
                nn.Conv1d(dimension, hidden, kernel_size=k, padding='same') for k in (3, 4, 5)
            ])
            self.final = nn.Linear(hidden * 3, 1)
        else:
            RNN = nn.LSTM if arquitectura == 'LSTM' else nn.GRU
            self.rnn = RNN(input_size=dimension, hidden_size=hidden, batch_first=True)
            self.final = nn.Linear(hidden, 1)

    def forward(self, x):
        emb = self.embedding(x)                 # (batch, seq_len, dimensión)
        if self.arquitectura == 'CNN':
            emb = emb.transpose(1, 2)           # (batch, dimensión, seq_len)
            canales = [torch.relu(c(emb)).amax(dim=2) for c in self.convoluciones]
            salida = torch.cat(canales, dim=1)
        else:
            # Excluye el padding para que el último estado sea el último token real.
            largos = (x != 0).sum(dim=1).clamp(min=1).cpu()
            empacada = nn.utils.rnn.pack_padded_sequence(
                emb, largos, batch_first=True, enforce_sorted=False
            )
            _, estado = self.rnn(empacada)
            if self.arquitectura == 'LSTM':
                estado = estado[0]              # (h_n, c_n)
            salida = estado[-1]
        return self.final(self.dropout(salida)).squeeze(-1)

def cargar_modelo(ruta, dispositivo='cpu'):
    """Devuelve (modelo, checkpoint); cargar solamente archivos propios."""
    checkpoint = torch.load(ruta, map_location='cpu', weights_only=True)
    emb = np.zeros((len(checkpoint['vocab']), checkpoint['emb_dim']), dtype=np.float32)
    modelo = ClasificadorTexto(checkpoint['arquitectura'], emb,
                               hidden=checkpoint['hidden'],
                               dropout=checkpoint['dropout'])
    modelo.load_state_dict(checkpoint['state_dict'], strict=True)
    return modelo.to(dispositivo).eval(), checkpoint

@torch.no_grad()
def predecir(modelo, checkpoint, textos):
    if isinstance(textos, str):
        textos = [textos]
    normalizados = [normalizar_texto(t) for t in textos]
    tokens = codificar(normalizados, checkpoint['vocab'], int(checkpoint['max_len']))
    tensor = torch.as_tensor(tokens, dtype=torch.long, device=next(modelo.parameters()).device)
    probabilidades = torch.sigmoid(modelo(tensor)).cpu().numpy()
    umbral = float(checkpoint['umbral'])
    return [{'phishing': int(p >= umbral), 'probabilidad': float(p),
             'umbral': umbral} for p in probabilidades]
