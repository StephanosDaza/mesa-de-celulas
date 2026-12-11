"""UMAP, lote de demostración y archivos que lee la app.

Uso: python empaquetar.py <carpeta_app> <carpeta_dataset> <carpeta_tablas_equipo> <inferencia.npz>
Requiere umap-learn, además de lo de requirements.txt.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import umap

APP = Path(sys.argv[1])
DATASET = Path(sys.argv[2])
TABLAS = Path(sys.argv[3])
INFERENCIA = Path(sys.argv[4])
sys.path.insert(0, str(APP))
import modelos as M  # noqa: E402

d = np.load(INFERENCIA, allow_pickle=True)
probs, vecs, tags = d["probs"], d["vecs"], list(d["tags"])
rutas, real = d["path"], d["real"]

coords = np.zeros((len(tags), len(rutas), 2), np.float32)
for t, tag in enumerate(tags):
    red = umap.UMAP(n_neighbors=25, min_dist=0.12, random_state=7)
    c = red.fit_transform(vecs[t])
    coords[t] = (c - c.mean(0)) / c.std(0)
    print("umap", tag, flush=True)

# Lote de demostración: 9 por clase más los casos donde los modelos discrepan
rng = np.random.default_rng(12)
y = np.array([M.CLASES.index(r) for r in real])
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
nuevas = []
for r in rutas:
    nombre = Path(r).name
    shutil.copy(DATASET / r, destino / "imagenes" / nombre)
    nuevas.append(nombre)

np.savez_compressed(destino / "test.npz",
                    probs=probs.astype(np.float16), coords=coords, tags=np.array(tags),
                    archivo=np.array(nuevas), real=y.astype(np.int8), demo=demo)

for f in ["resumen_errores_siete_modelos.csv", "resumen_comparacion_errores.csv"]:
    shutil.copy(TABLAS / f, destino / f)
print("listo")
