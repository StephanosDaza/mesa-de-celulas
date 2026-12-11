"""Mapas espaciales de cada arquitectura.

Para Self y Cross se usa la atención *recibida*: el promedio, sobre todas las
consultas del mapa profundo, del peso que llega a cada posición. Es la misma
reducción con la que el equipo midió (y supervisó) la masa dentro de núcleo,
citoplasma y contorno en las variantes guiadas.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import modelos as M

CABEZAS_GUIADAS = ["Núcleo", "Citoplasma", "Contorno", "Libre"]


def _proyectar(mha, q, k):
    e, h = mha.embed_dim, mha.num_heads
    d = e // h
    bq, bk, _ = mha.in_proj_bias.chunk(3)
    if mha.in_proj_weight is not None:
        wq, wk, _ = mha.in_proj_weight.chunk(3, dim=0)
    else:
        wq, wk = mha.q_proj_weight, mha.k_proj_weight

    def partir(t, w, b):
        return F.linear(t, w, b).reshape(t.shape[0], t.shape[1], h, d).transpose(1, 2)

    return partir(q, wq, bq), partir(k, wk, bk)


def _recibida(mha, q, k, bloque=225):
    q, k = _proyectar(mha, q, k)
    escala = q.shape[-1] ** -0.5
    total = torch.zeros(q.shape[0], q.shape[1], k.shape[2])
    for i in range(0, q.shape[2], bloque):
        total += torch.softmax(q[:, :, i:i + bloque] @ k.transpose(-1, -2) * escala, -1).sum(2)
    return total / q.shape[2]


def _gradcam(modelo, x):
    _, profundo = modelo.extractor(x)
    profundo = profundo.detach().requires_grad_(True)
    logits = modelo.clasificador(profundo.flatten(2).transpose(1, 2))
    logits[0, logits[0].argmax()].backward()
    pesos = profundo.grad.mean((2, 3), keepdim=True)
    return torch.relu((pesos * profundo).sum(1)).detach()


def mapas(modelo, arq, variante, x):
    """Devuelve una lista de (nombre, mapa 2D en numpy)."""
    if arq == "normal":
        with torch.enable_grad():
            cam = _gradcam(modelo, x)
        return [("Grad-CAM", cam[0].numpy())]

    with torch.inference_mode():
        fino, profundo = modelo.extractor(x)
        if arq == "cbam":
            _, ps = modelo.atencion(profundo)
            return [("Espacial", ps[0, 0].numpy())]
        seq = profundo.flatten(2).transpose(1, 2)
        if arq == "self":
            q = seq + modelo.pos
            rec = _recibida(modelo.atencion, q, q)
            lado = M.ALTO // 8
        else:
            v = fino.flatten(2).transpose(1, 2)
            rec = _recibida(modelo.atencion.mha, seq + modelo.atencion.pos_q, v + modelo.atencion.pos_k)
            lado = M.ALTO // 4
    nombres = CABEZAS_GUIADAS if variante == "guiada" else [f"Cabeza {i + 1}" for i in range(4)]
    return [(n, rec[0, i].reshape(lado, lado).numpy()) for i, n in enumerate(nombres)]


# Paleta para el calor: de transparente a ámbar y blanco
_PARADAS = np.array([
    [0.00, 10, 12, 20],
    [0.35, 70, 30, 110],
    [0.60, 200, 70, 70],
    [0.82, 245, 170, 60],
    [1.00, 255, 245, 210],
])


def _colorear(v):
    rgb = np.stack([np.interp(v, _PARADAS[:, 0], _PARADAS[:, c]) for c in (1, 2, 3)], -1)
    return rgb.astype(np.float32)


def superponer(rgb, mapa, intensidad=0.65):
    m = mapa.astype(np.float32)
    bajo, alto = np.percentile(m, 2), np.percentile(m, 99.5)
    m = np.clip((m - bajo) / max(alto - bajo, 1e-8), 0, 1)
    m = np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(
        (rgb.shape[1], rgb.shape[0]), Image.Resampling.BICUBIC)) / 255.0
    base = rgb.astype(np.float32) * (1 - 0.3 * intensidad)
    alfa = (intensidad * m ** 0.8)[..., None]
    mezcla = base * (1 - alfa) + _colorear(m) * alfa
    return np.clip(mezcla, 0, 255).astype(np.uint8)


def dividir(izq, der, corte):
    """Une dos imágenes con un corte vertical en la fracción `corte`."""
    salida = der.copy()
    c = int(round(corte * izq.shape[1]))
    salida[:, :c] = izq[:, :c]
    if 0 < c < izq.shape[1]:
        salida[:, max(c - 1, 0):c + 1] = (235, 230, 220)
    return salida
