"""Arquitecturas del Grupo 12, tal como se entrenaron en Kaggle.

Las clases reproducen el notebook `celulas-kaggle-desde-cero-7-modelos-recuperable`
para que los state_dict carguen sin adaptar nombres.
"""
from pathlib import Path
import math

import numpy as np
import torch
from PIL import Image
from torch import nn

ALTO = ANCHO = 360
MEDIA = torch.tensor([0.8739946083069849, 0.7487434651511434, 0.7214588840975787]).view(1, 3, 1, 1)
DESV = torch.tensor([0.15847823504725428, 0.18546711545118452, 0.07980151223738624]).view(1, 3, 1, 1)

CLASES = ["basophil", "eosinophil", "erythroblast", "ig",
          "lymphocyte", "monocyte", "neutrophil", "platelet"]
CLASES_ES = ["Basófilo", "Eosinófilo", "Eritroblasto", "Granulocito inmaduro",
             "Linfocito", "Monocito", "Neutrófilo", "Plaqueta"]
CLASES_CORTO = ["BAS", "EOS", "ERB", "IG", "LIN", "MON", "NEU", "PLT"]

ARQUITECTURAS = ["normal", "cbam", "self", "atencion"]
NOMBRE_ARQ = {"normal": "CNN", "cbam": "CBAM", "self": "Self-Attention", "atencion": "Cross-Attention"}
VARIANTES = {
    "normal_original": ("normal", "original"),
    "cbam_original": ("cbam", "original"),
    "self_original": ("self", "original"),
    "atencion_original": ("atencion", "original"),
    "cbam_guiada_desde_cero": ("cbam", "guiada"),
    "self_guiada_desde_cero": ("self", "guiada"),
    "atencion_guiada_desde_cero": ("atencion", "guiada"),
}


def bloque_conv(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
    )


class ExtractorCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.bloque1 = bloque_conv(3, 16)
        self.bloque2 = bloque_conv(16, 32)
        self.bloque3 = bloque_conv(32, 64)

    def forward(self, x):
        fino = self.bloque2(self.bloque1(x))   # 90 x 90
        profundo = self.bloque3(fino)          # 45 x 45
        return fino, profundo


def codificacion_2d(alto, ancho, dim):
    freqs = math.pi * torch.logspace(0, 3, dim // 4, base=2.0)

    def codificar_eje(lado):
        coords = (torch.arange(lado, dtype=torch.float32) + 0.5) / lado
        angulos = coords[:, None] * freqs[None, :]
        return torch.cat([angulos.sin(), angulos.cos()], dim=-1)

    filas = codificar_eje(alto)[:, None, :].expand(alto, ancho, -1)
    columnas = codificar_eje(ancho)[None, :, :].expand(alto, ancho, -1)
    return torch.cat([filas, columnas], dim=-1).reshape(1, alto * ancho, dim)


class AtencionCruzada(nn.Module):
    def __init__(self):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, kdim=32, vdim=32, batch_first=True)
        self.register_buffer("pos_q", codificacion_2d(ALTO // 8, ANCHO // 8, 64))
        self.register_buffer("pos_k", codificacion_2d(ALTO // 4, ANCHO // 4, 32))

    def forward(self, seq_profunda, seq_fina):
        salida, _ = self.mha(seq_profunda + self.pos_q, seq_fina + self.pos_k, seq_fina, need_weights=False)
        return salida


class Clasificador(nn.Module):
    def __init__(self, num_clases=8):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.lineal = nn.Linear(64, num_clases)

    def vector(self, seq, recuperado=None):
        if recuperado is not None:
            seq = seq + recuperado
        return self.norm(seq).mean(dim=1)

    def forward(self, seq, recuperado=None):
        return self.lineal(self.vector(seq, recuperado))


class CBAM(nn.Module):
    def __init__(self, canales=64, reduccion=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(canales, canales // reduccion, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(canales // reduccion, canales, kernel_size=1, bias=False),
        )
        self.espacial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        pesos_c = torch.sigmoid(self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True)))
        x = x * pesos_c
        pesos_s = torch.sigmoid(self.espacial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return x * pesos_s, pesos_s


class CNNNormal(nn.Module):
    def __init__(self):
        super().__init__()
        self.extractor = ExtractorCNN()
        self.clasificador = Clasificador()


class CNNCBAM(nn.Module):
    def __init__(self):
        super().__init__()
        self.extractor = ExtractorCNN()
        self.atencion = CBAM(64)
        self.clasificador = Clasificador()


class CNNAutoatencion(nn.Module):
    def __init__(self):
        super().__init__()
        self.extractor = ExtractorCNN()
        self.atencion = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        self.register_buffer("pos", codificacion_2d(ALTO // 8, ANCHO // 8, 64))
        self.clasificador = Clasificador()


class CNNAtencionCruzada(nn.Module):
    def __init__(self):
        super().__init__()
        self.extractor = ExtractorCNN()
        self.atencion = AtencionCruzada()
        self.clasificador = Clasificador()


CONSTRUCTORES = {"normal": CNNNormal, "cbam": CNNCBAM, "self": CNNAutoatencion, "atencion": CNNAtencionCruzada}


def pasada(modelo, arq, x):
    """Logits y vector de 64 dimensiones (el que entra a la capa lineal)."""
    fino, profundo = modelo.extractor(x)
    if arq == "cbam":
        profundo, _ = modelo.atencion(profundo)
    seq = profundo.flatten(2).transpose(1, 2)
    recuperado = None
    if arq == "self":
        q = seq + modelo.pos
        recuperado, _ = modelo.atencion(q, q, seq, need_weights=False)
    elif arq == "atencion":
        recuperado = modelo.atencion(seq, fino.flatten(2).transpose(1, 2))
    v = modelo.clasificador.vector(seq, recuperado)
    return modelo.clasificador.lineal(v), v


def cargar(tag, carpeta="pesos"):
    arq, _ = VARIANTES[tag]
    modelo = CONSTRUCTORES[arq]()
    estado = torch.load(Path(carpeta) / f"{tag}.pt", map_location="cpu", weights_only=True)
    modelo.load_state_dict(estado)
    return modelo.eval()


def leer(ruta_o_archivo):
    with Image.open(ruta_o_archivo) as im:
        return np.array(im.convert("RGB").resize((ANCHO, ALTO), Image.Resampling.BILINEAR))


def a_tensor(rgb):
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float() / 255
    return (x - MEDIA) / DESV
