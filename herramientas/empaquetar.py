"""Lote de demostración y archivos que lee la app.

Uso: python empaquetar.py <carpeta_app> <carpeta_dataset> <carpeta_tablas_corrida> <inferencia.npz>
"""
import shutil
import sys
from pathlib import Path

import numpy as np

APP = Path(sys.argv[1])
DATASET = Path(sys.argv[2])
TABLAS = Path(sys.argv[3])
INFERENCIA = Path(sys.argv[4])

d = np.load(INFERENCIA, allow_pickle=True)
probs, tags, rutas, y = d["probs"], d["tags"], d["path"], d["real"].astype(int)

# 7 por clase en las que los modelos coinciden y 3 en las que no
rng = np.random.default_rng(12)
pred = probs.argmax(-1)
distintas = np.array([len(set(pred[:, i])) for i in range(len(rutas))])
demo = []
for c in range(8):
    tranquilas = np.where((y == c) & (distintas == 1))[0]
    demo += list(rng.choice(tranquilas, 7, replace=False))
    dudosas = np.where((y == c) & (distintas > 1))[0]
    demo += list(rng.choice(dudosas, min(3, len(dudosas)), replace=False))
demo = np.array(rng.permutation(demo))
print("lote demo:", len(demo), "con desacuerdo:", int((distintas[demo] > 1).sum()))

destino = APP / "datos"
(destino / "imagenes").mkdir(parents=True, exist_ok=True)
archivos = []
for r in rutas:
    nombre = Path(r).name
    if not (destino / "imagenes" / nombre).exists():
        shutil.copy(DATASET / r, destino / "imagenes" / nombre)
    archivos.append(nombre)

import pandas as pd  # noqa: E402

particion = pd.read_csv(TABLAS / "particion_utilizada.csv").set_index("path")
ids = particion.loc[rutas, "id"].values
corrida = np.stack([pd.read_csv(TABLAS / f"predicciones_{t}.csv").set_index("id").loc[ids, "pred"].values
                    for t in tags]).astype(np.int8)
print("diferencias con la corrida:", int((corrida != pred).sum()))

np.savez_compressed(destino / "test.npz", probs=probs.astype(np.float16), tags=tags,
                    archivo=np.array(archivos), real=y.astype(np.int8), demo=demo, pred_corrida=corrida)

for f in ["efecto_guia_f1.csv", "atencion_validacion.csv"]:
    shutil.copy(TABLAS / f, destino / f)
print("listo")
