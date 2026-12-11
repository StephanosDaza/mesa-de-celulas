"""Pasa las imágenes de test por los siete modelos y las contrasta con las predicciones de la corrida.

Uso: python precalcular.py <carpeta_app> <carpeta_dataset> <carpeta_tablas_corrida> <salida.npz>
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

APP = Path(sys.argv[1])
DATASET = Path(sys.argv[2])
TABLAS = Path(sys.argv[3])
SALIDA = Path(sys.argv[4])
sys.path.insert(0, str(APP))
import modelos as M  # noqa: E402

torch.set_num_threads(2)

particion = pd.read_csv(TABLAS / "particion_utilizada.csv")
test = particion[particion.split == "test"].sort_values("path").reset_index(drop=True)
print("imágenes de test:", len(test))

imagenes = np.stack([M.leer(DATASET / p) for p in test.path])
print("leídas", imagenes.shape)

tags = list(M.VARIANTES)
probs = np.zeros((len(tags), len(test), 8), np.float32)

for t, tag in enumerate(tags):
    arq, _ = M.VARIANTES[tag]
    modelo = M.cargar(tag, APP / "pesos")
    inicio = time.time()
    with torch.inference_mode():
        for i in range(0, len(test), 16):
            x = torch.cat([M.a_tensor(im) for im in imagenes[i:i + 16]])
            logits, _ = M.pasada(modelo, arq, x)
            probs[t, i:i + 16] = logits.softmax(-1).numpy()
    pred = probs[t].argmax(-1)
    ref = pd.read_csv(TABLAS / f"predicciones_{tag}.csv").set_index("id").loc[test.id]
    real = np.array([M.CLASES.index(c) for c in test.label])
    print(f"{tag:20s} acc={(pred == real).mean():.4%} "
          f"coincide_con_corrida={(pred == ref.pred.values).mean():.4%} "
          f"etiquetas_iguales={(ref.y.values == real).mean():.0%} ({time.time() - inicio:.0f}s)", flush=True)

np.savez_compressed(SALIDA, probs=probs, tags=np.array(tags), path=test.path.values,
                    real=np.array([M.CLASES.index(c) for c in test.label]))
print("listo")
