"""Pasa las imágenes de test por los siete modelos.

Uso: python precalcular.py <carpeta_app> <carpeta_dataset> <carpeta_tablas_equipo> <salida.npz>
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

comp = pd.read_csv(TABLAS / "comparacion_errores_original_vs_guiada.csv")
errores = pd.read_csv(TABLAS / "errores_test_todos_modelos.csv")

test = comp[comp.arquitectura == "cbam"][["path", "real_original"]].rename(columns={"real_original": "real"})
test = test.sort_values("path").reset_index(drop=True)
print("imágenes de test:", len(test))

# Predicciones del equipo, para contrastar
ref = {}
for arq in ["cbam", "self", "atencion"]:
    sub = comp[comp.arquitectura == arq].set_index("path")
    ref[f"{arq}_original"] = sub.pred_original
    ref[f"{arq}_guiada_desde_cero"] = sub.pred_guiada
ref_normal = test.set_index("path").real.copy()
err_n = errores[errores.tag == "normal_original"].set_index("path").pred
ref_normal.loc[err_n.index] = err_n
ref["normal_original"] = ref_normal

imagenes = np.stack([M.leer(DATASET / p) for p in test.path])
print("leídas", imagenes.shape)

tags = list(M.VARIANTES)
probs = np.zeros((len(tags), len(test), 8), np.float32)
vecs = np.zeros((len(tags), len(test), 64), np.float32)

for t, tag in enumerate(tags):
    arq, _ = M.VARIANTES[tag]
    modelo = M.cargar(tag, APP / "pesos")
    inicio = time.time()
    with torch.inference_mode():
        for i in range(0, len(test), 16):
            x = torch.cat([M.a_tensor(im) for im in imagenes[i:i + 16]])
            logits, v = M.pasada(modelo, arq, x)
            probs[t, i:i + 16] = logits.softmax(-1).numpy()
            vecs[t, i:i + 16] = v.numpy()
    pred = np.array(M.CLASES)[probs[t].argmax(-1)]
    coincide = (pred == ref[tag].loc[test.path].values).mean()
    acc = (pred == test.real.values).mean()
    print(f"{tag:28s} acc={acc:.4%} coincide_con_equipo={coincide:.4%} ({time.time() - inicio:.0f}s)", flush=True)

np.savez_compressed(SALIDA, probs=probs, vecs=vecs,
                    tags=np.array(tags), path=test.path.values, real=test.real.values)
print("listo")
