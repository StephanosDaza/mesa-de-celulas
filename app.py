import hashlib
import html
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

import atencion as A
import modelos as M

RAIZ = Path(__file__).parent
DATOS = RAIZ / "datos"

COLORES = ["#A08CF5", "#F2A65A", "#EB6E6E", "#E3CF55", "#5CC6E6", "#7CCF8A", "#5D8EEA", "#B7AE9E"]
TAGS = list(M.VARIANTES)
ETIQUETA = {
    "normal_sin_guia": "CNN",
    "cbam_sin_guia": "CBAM",
    "self_sin_guia": "Self-Attention",
    "atencion_sin_guia": "Cross-Attention",
    "cbam_guiada": "CBAM guiada",
    "self_guiada": "Self-Attention guiada",
    "atencion_guiada": "Cross-Attention guiada",
}
GRUPOS = [
    ("normal", ["normal_sin_guia"]),
    ("cbam", ["cbam_sin_guia", "cbam_guiada"]),
    ("self", ["self_sin_guia", "self_guiada"]),
    ("atencion", ["atencion_sin_guia", "atencion_guiada"]),
]
POR_PAGINA = 12

st.set_page_config(page_title="Mesa de células, Grupo 12", page_icon="🩸", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
@font-face { font-family: 'Schibsted Grotesk'; font-weight: 400; font-display: swap;
  src: url('app/static/schibsted-grotesk-latin-400-normal.woff2') format('woff2'); }
@font-face { font-family: 'Schibsted Grotesk'; font-weight: 500; font-display: swap;
  src: url('app/static/schibsted-grotesk-latin-500-normal.woff2') format('woff2'); }
@font-face { font-family: 'Schibsted Grotesk'; font-weight: 600; font-display: swap;
  src: url('app/static/schibsted-grotesk-latin-600-normal.woff2') format('woff2'); }
@font-face { font-family: 'Schibsted Grotesk'; font-weight: 700; font-display: swap;
  src: url('app/static/schibsted-grotesk-latin-700-normal.woff2') format('woff2'); }
.stApp { font-family: 'Schibsted Grotesk', system-ui, sans-serif; }
.num, .veredicto, .ficha .codigo { font-variant-numeric: tabular-nums; }
.stApp p, .stApp label, .stApp button, .stApp input { font-family: 'Schibsted Grotesk', system-ui, sans-serif; }
header[data-testid="stHeader"], footer, #MainMenu { display: none; }
.block-container { padding-top: .6rem; padding-bottom: 2rem; max-width: 1560px; }
h1, h2, h3 { font-family: 'Schibsted Grotesk', sans-serif; letter-spacing: -0.01em; }

.cabecera h1 { font-size: 1.65rem; font-weight: 700; margin: 0; line-height: 1.1; }
.cabecera p { color: #9AA3B5; margin: .25rem 0 0; font-size: .92rem; max-width: 62ch; }

div[data-testid="stMarkdownContainer"] p.titulo-col { font-size: .95rem; font-weight: 600; color: #ECE7DE; margin: 0 0 .15rem; }
div[data-testid="stMarkdownContainer"] p.nota { color: #8D96A8; font-size: .8rem; line-height: 1.4; margin: 0 0 .6rem; }

.ficha { display: flex; align-items: baseline; gap: .7rem; flex-wrap: wrap; margin-bottom: .35rem; }
.ficha .codigo { font-size: 1.35rem; font-weight: 700; }
.ficha .real { font-size: .85rem; color: #ECE7DE; padding: .1rem .55rem; border-radius: 999px;
               border: 1px solid #3A4357; }
.ficha .real i { display: inline-block; width: .55rem; height: .55rem; border-radius: 50%;
                 margin-right: .35rem; vertical-align: 1px; }

.rotulos { display: flex; justify-content: space-between; font-size: .78rem; color: #9AA3B5;
           margin: .2rem 0 -.6rem; max-width: 450px; }

.grupo { padding: .55rem 0 .65rem; border-top: 1px solid #2E3647; }
.grupo:first-child { border-top: none; padding-top: .1rem; }
.grupo .arq { font-weight: 600; font-size: .92rem; margin-bottom: .3rem; }
.voto { display: grid; grid-template-columns: 4.6rem 1fr 9.6rem; align-items: center; gap: .55rem;
        margin: .22rem 0; font-size: .82rem; }
.voto .var { color: #8D96A8; }
.franja { display: flex; height: .62rem; border-radius: 3px; overflow: hidden; background: #2A3142; }
.franja span { display: block; height: 100%; }
.veredicto { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.veredicto b { font-weight: 600; }
.veredicto.falla { color: #F08AA6; }
.consenso { margin-top: .6rem; padding: .6rem .75rem; border-radius: 6px; background: #242B3A;
            font-size: .85rem; line-height: 1.45; }

.firma { display: flex; height: 5px; border-radius: 2px; overflow: hidden; margin: .15rem 0 .2rem; }
.firma span { flex: 1; }

.leyenda { display: flex; flex-wrap: wrap; gap: .25rem .8rem; font-size: .78rem; color: #B8BFCC; }
.leyenda i { display: inline-block; width: .6rem; height: .6rem; border-radius: 2px; margin-right: .3rem;
             vertical-align: -1px; }

.tabla-conteo { width: 100%; border-collapse: collapse; font-size: .9rem; margin: .2rem 0 .1rem; }
.tabla-conteo th, .tabla-conteo td { border: none !important; padding: .32rem .45rem; }
.tabla-conteo th { color: #8D96A8; font-weight: 500; text-align: left; border-bottom: 1px solid #343D50 !important; }
.tabla-conteo td { border-bottom: 1px solid #262E3E !important; }
.tabla-conteo .num { text-align: right; font-variant-numeric: tabular-nums; }
.tabla-conteo tfoot td { color: #8D96A8; border-bottom: none !important; }
.tabla-conteo i { display: inline-block; width: .6rem; height: .6rem; border-radius: 2px; margin-right: .45rem; }
.envoltura-modelos { overflow-x: auto; background: #20263A; border: 1px solid #2E3647; border-radius: 12px;
                      padding: .6rem .8rem .4rem; }
.tabla-modelos { width: 100%; min-width: 820px; border-collapse: separate; border-spacing: 4px 4px; font-size: .95rem; }
.tabla-modelos th, .tabla-modelos td { border: none !important; padding: 0; }
.tabla-modelos tr, .tabla-modelos thead, .tabla-modelos tbody, .tabla-modelos tfoot {
    border: none !important; background: transparent !important; }
.tabla-modelos td.clase, .tabla-modelos th.clase { width: 1%; }
.tabla-modelos th { color: #B8BFCC; font-weight: 600; font-size: .8rem; line-height: 1.2; vertical-align: bottom;
                    padding: .2rem .3rem .45rem; }
.tabla-modelos .clase { text-align: left; white-space: nowrap; padding-right: 1rem; color: #ECE7DE; }
.tabla-modelos th.clase { color: #8D96A8; }
.tabla-modelos .num { text-align: center; font-variant-numeric: tabular-nums; }
.tabla-modelos .caja { display: flex; align-items: baseline; justify-content: center; gap: .3rem;
                       border-radius: 7px; padding: .42rem .3rem; min-width: 3.6rem; }
.tabla-modelos .cifra { font-weight: 600; color: #F4F1EC; }
.tabla-modelos td.cero .cifra { color: #59627A; font-weight: 400; }
.tabla-modelos td.distinto .caja { box-shadow: inset 0 0 0 1.5px #F08AA6; }
.tabla-modelos .dif { font-size: .72rem; font-weight: 700; color: #1A1F2B; background: #F08AA6;
                      border-radius: 999px; padding: .02rem .36rem; }
.tabla-modelos .col-real { background: #2B3346; border-radius: 7px; }
.tabla-modelos td.col-real .cifra { font-size: 1.05rem; color: #FFFFFF; }
.tabla-modelos th.col-real { color: #F4F1EC; border-radius: 7px 7px 0 0; padding-top: .45rem; }
.tabla-modelos .clase i { display: inline-block; width: .7rem; height: .7rem; border-radius: 3px; margin-right: .5rem;
                          vertical-align: -1px; }
.tabla-modelos tr.total td { color: #8D96A8; font-size: .85rem; padding: .5rem .3rem .2rem; }
.tabla-modelos tr.aciertos td { padding: .2rem .3rem .5rem; }
.tabla-modelos tr.aciertos td.clase { color: #ECE7DE; font-weight: 600; }
.tabla-modelos .acierto { font-weight: 700; color: #ECE7DE; font-size: 1rem; }
.tabla-modelos .acierto small { font-weight: 400; color: #8D96A8; font-size: .75rem; margin-left: .1rem; }
.tabla-modelos .acierto.top { color: #F08AA6; }
.tabla-modelos .barrita { display: block; height: 4px; background: #2E3647; border-radius: 2px; margin: .35rem .4rem 0; }
.tabla-modelos .barrita i { display: block; height: 100%; background: #7CCF8A; border-radius: 2px; }
.tabla-exp { width: 100%; border-collapse: collapse; font-size: .88rem; }
.tabla-exp th, .tabla-exp td { border-left: none !important; border-right: none !important; }
.tabla-exp th { text-align: left; font-weight: 500; color: #8D96A8; padding: .4rem .5rem;
                border-bottom: 1px solid #343D50; }
.tabla-exp td { padding: .45rem .5rem; border-bottom: 1px solid #262E3E; }
.tabla-exp td.num { text-align: right; }
.tabla-exp tr.mejor td { color: #F7D7E0; font-weight: 600; }
.tabla-exp td.sube { color: #9FDDAA; }

div[data-testid="stImage"] img { border-radius: 4px; }
div[data-testid="stSliderThumbValue"], div[data-testid="stSliderTickBarMin"],
div[data-testid="stSliderTickBarMax"] { display: none; }
</style>
""", unsafe_allow_html=True)


# Datos y modelos

def huella(ruta):
    info = Path(ruta).stat()
    return f"{info.st_size}-{int(info.st_mtime)}"


@st.cache_resource
def _modelos(tags, firmas):
    torch.set_num_threads(2)
    return {t: M.cargar(t, RAIZ / "pesos") for t in tags}


def cargar_modelos():
    return _modelos(tuple(TAGS), tuple(huella(RAIZ / "pesos" / f"{t}.pt") for t in TAGS))


@st.cache_resource
def _test(firma):
    d = np.load(DATOS / "test.npz")
    t = {k: d[k] for k in d.files}
    t["probs"] = t["probs"].astype(np.float32)
    t["pred"] = t["probs"].argmax(-1)
    return t


def cargar_test():
    return _test(huella(DATOS / "test.npz"))


@st.cache_resource
def subidas():
    return {}


@st.cache_data
def tablas_equipo():
    return (pd.read_csv(DATOS / "efecto_guia_f1.csv"),
            pd.read_csv(DATOS / "atencion_validacion.csv"))


T = cargar_test()
N_TEST = len(T["archivo"])


def rgb_de(clave):
    origen, ref = clave.split(":", 1)
    if origen == "t":
        return _rgb_test(int(ref))
    return M.leer(io.BytesIO(subidas()[ref]))


@st.cache_data(max_entries=256)
def _rgb_test(i):
    return M.leer(DATOS / "imagenes" / T["archivo"][i])


@st.cache_data(max_entries=600)
def miniatura(clave):
    return np.array(Image.fromarray(rgb_de(clave)).resize((112, 112), Image.Resampling.LANCZOS))


FIRMA_PESOS = "|".join(huella(RAIZ / "pesos" / f"{t}.pt") for t in TAGS)


@st.cache_data(max_entries=512)
def _probs_subida(sha, firma):
    x = M.a_tensor(M.leer(io.BytesIO(subidas()[sha])))
    salida = np.zeros((len(TAGS), 8), np.float32)
    with torch.inference_mode():
        for j, tag in enumerate(TAGS):
            logits, _ = M.pasada(cargar_modelos()[tag], M.VARIANTES[tag][0], x)
            salida[j] = logits.softmax(-1)[0].numpy()
    return salida


def probs_de(clave):
    origen, ref = clave.split(":", 1)
    return T["probs"][:, int(ref)] if origen == "t" else probs_subida(ref)


def probs_subida(sha):
    return _probs_subida(sha, FIRMA_PESOS)


def real_de(clave):
    origen, ref = clave.split(":", 1)
    return int(T["real"][int(ref)]) if origen == "t" else None


def codigo_de(clave):
    origen, ref = clave.split(":", 1)
    if origen == "t":
        return f"T-{int(ref):04d}"
    nombre = st.session_state.get("nombres", {}).get(ref, ref[:8])
    return nombre if len(nombre) <= 18 else nombre[:16] + "…"


@st.cache_data(max_entries=128)
def _mapas(tag, clave, firma):
    arq, variante = M.VARIANTES[tag]
    return A.mapas(cargar_modelos()[tag], arq, variante, M.a_tensor(rgb_de(clave)))


def mapas_de(tag, clave):
    return _mapas(tag, clave, FIRMA_PESOS)


# Estado

ss = st.session_state
ss.setdefault("vista", "Mesa")
ss.setdefault("lote", "Demostración")
ss.setdefault("pos", {"Demostración": 0, "Test completo": 0, "Mis imágenes": 0})
ss.setdefault("pagina", {"Demostración": 0, "Test completo": 0, "Mis imágenes": 0})
ss.setdefault("nombres", {})
ss.setdefault("mis_claves", [])
ss.setdefault("filtro", "Todas")

if "_ir_a" in ss:
    destino = ss.pop("_ir_a")
    ss.vista = destino["vista"]
    if "lote" in destino:
        ss.lote = destino["lote"]
        ss.filtro = "Todas"
        ss.pos[destino["lote"]] = 0
        ss.pagina[destino["lote"]] = 0


def claves_lote(lote):
    if lote == "Demostración":
        return [f"t:{i}" for i in T["demo"]]
    if lote == "Test completo":
        return [f"t:{i}" for i in range(N_TEST)]
    return list(ss.mis_claves)


def votos_de(clave):
    return probs_de(clave).argmax(-1)


def filtrar(claves, filtro):
    if filtro == "Con desacuerdo":
        return [c for c in claves if len(set(votos_de(c))) > 1]
    if filtro == "Con algún error":
        return [c for c in claves if real_de(c) is not None and (votos_de(c) != real_de(c)).any()]
    return claves


def mover(paso, total):
    ss.pos[ss.lote] = int(np.clip(ss.pos[ss.lote] + paso, 0, total - 1))
    ss.pagina[ss.lote] = ss.pos[ss.lote] // POR_PAGINA


def ir_a(i):
    ss.pos[ss.lote] = i


def cambiar_pagina(paso, total_paginas):
    ss.pagina[ss.lote] = int(np.clip(ss.pagina[ss.lote] + paso, 0, total_paginas - 1))


def ir_a_subir():
    ss.vista = "Subir imágenes"


def al_cambiar_filtro():
    ss.pos[ss.lote] = 0
    ss.pagina[ss.lote] = 0


# Piezas de interfaz

def miles(n):
    return f"{n:,}".replace(",", ".")


def pct(x, dec=2):
    return f"{100 * x:.{dec}f} %".replace(".", ",")


def punto(c):
    return f'<i style="background:{COLORES[c]}"></i>'


def franja(p):
    partes = "".join(
        f'<span title="{M.CLASES_ES[c]} {100 * v:.1f} %" style="width:{100 * v:.2f}%;background:{COLORES[c]}"></span>'
        for c, v in enumerate(p) if v > 0.002)
    return f'<div class="franja">{partes}</div>'


def firma(votos):
    return '<div class="firma">' + "".join(
        f'<span style="background:{COLORES[v]}"></span>' for v in votos) + "</div>"


def leyenda():
    return '<div class="leyenda">' + "".join(
        f"<span>{punto(c)}{M.CLASES_ES[c]}</span>" for c in range(8)) + "</div>"


def jurado_html(clave):
    p = probs_de(clave)
    real = real_de(clave)
    bloques = []
    for arq, tags in GRUPOS:
        filas = []
        for tag in tags:
            j = TAGS.index(tag)
            c = int(p[j].argmax())
            falla = real is not None and c != real
            variante = "guiada" if "guiada" in tag else ("" if arq == "normal" else "sin guía")
            marca = " ✕" if falla else ""
            filas.append(
                f'<div class="voto"><span class="var">{variante}</span>{franja(p[j])}'
                f'<span class="veredicto{" falla" if falla else ""}">{M.CLASES_ES[c]} '
                f'<b>{100 * p[j, c]:.0f} %</b>{marca}</span></div>')
        bloques.append(f'<div class="grupo"><div class="arq">{M.NOMBRE_ARQ[arq]}</div>{"".join(filas)}</div>')

    votos = p.argmax(-1)
    cuenta = np.bincount(votos, minlength=8)
    mayor = int(cuenta.argmax())
    if cuenta[mayor] == len(TAGS):
        texto = f"Los 7 modelos coinciden: <b>{M.CLASES_ES[mayor]}</b>."
    else:
        otras = ", ".join(f"{M.CLASES_ES[c]} ({cuenta[c]})" for c in np.argsort(-cuenta)[1:] if cuenta[c])
        texto = f"{cuenta[mayor]} de 7 modelos dicen <b>{M.CLASES_ES[mayor]}</b>. También votan por {otras}."
    if real is not None:
        aciertos = int((votos == real).sum())
        texto += f"<br>El patólogo la etiquetó como <b>{M.CLASES_ES[real]}</b>; aciertan {aciertos} de 7."
    return "".join(bloques) + f'<div class="consenso">{texto}</div>'


def grafico_recuento(claves):
    probs = np.stack([probs_de(c) for c in claves])
    votos = probs.argmax(-1)
    orden = ["normal_sin_guia", "cbam_sin_guia", "cbam_guiada", "self_sin_guia",
             "self_guiada", "atencion_sin_guia", "atencion_guiada"]
    filas = [(ETIQUETA[t], np.bincount(votos[:, TAGS.index(t)], minlength=8)) for t in orden]
    reales = [real_de(c) for c in claves]
    if all(r is not None for r in reales):
        filas = [("Etiqueta real", np.bincount(reales, minlength=8))] + filas
    nombres = [f[0] for f in filas][::-1]
    cuentas = np.array([f[1] for f in filas])[::-1]
    n = len(claves)

    fig = go.Figure()
    for c in range(8):
        fig.add_bar(
            y=nombres, x=100 * cuentas[:, c] / n, orientation="h", name=M.CLASES_ES[c],
            marker=dict(color=COLORES[c], line=dict(width=0)),
            customdata=cuentas[:, c],
            hovertemplate=f"<b>{M.CLASES_ES[c]}</b><br>%{{y}}: %{{customdata}} células (%{{x:.1f}} %)<extra></extra>")
    fig.update_layout(
        barmode="stack", bargap=0.38, height=60 + 34 * len(nombres), showlegend=False,
        margin=dict(l=0, r=22, t=4, b=24),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        separators=",.", font=dict(family="Schibsted Grotesk, sans-serif", color="#C9CFDB", size=12),
        xaxis=dict(range=[0, 100], tickvals=[0, 25, 50, 75, 100], ticksuffix=" %", showgrid=False, zeroline=False, tickfont=dict(size=11)),
        yaxis=dict(showgrid=False, tickfont=dict(size=12)),
        hoverlabel=dict(bgcolor="#242B3A", font_family="Schibsted Grotesk"),
    )
    return fig, cuentas, nombres


def consenso(p):
    votos = np.bincount(p.argmax(-1), minlength=8).astype(float)
    return int(np.argmax(votos + 1e-3 * p.mean(0)))


def tabla_conteo(claves):
    cons = np.bincount([consenso(probs_de(c)) for c in claves], minlength=8)
    reales = [real_de(c) for c in claves]
    con_real = all(r is not None for r in reales)
    real = np.bincount(reales, minlength=8) if con_real else None
    filas = []
    for c in range(8):
        if cons[c] == 0 and (real is None or real[c] == 0):
            continue
        celda_real = f'<td class="num">{real[c]}</td>' if con_real else ""
        filas.append(f'<tr><td>{punto(c)}{M.CLASES_ES[c]}</td><td class="num"><b>{cons[c]}</b></td>{celda_real}</tr>')
    cab_real = '<th class="num">Real</th>' if con_real else ""
    total_real = f'<td class="num">{len(claves)}</td>' if con_real else ""
    return ('<table class="tabla-conteo"><thead><tr><th>Clase</th><th class="num">Consenso</th>'
            f'{cab_real}</tr></thead><tbody>{"".join(filas)}</tbody>'
            f'<tfoot><tr><td>Total</td><td class="num">{len(claves)}</td>{total_real}</tr></tfoot></table>'
            '<p class="nota" style="margin-top:.4rem">Consenso: la clase que elige la mayoría de los 7 '
            'modelos para cada célula.</p>')


CORTO_MODELO = {
    "normal_sin_guia": "CNN",
    "cbam_sin_guia": "CBAM",
    "cbam_guiada": "CBAM<br>guiada",
    "self_sin_guia": "Self-Att.",
    "self_guiada": "Self-Att.<br>guiada",
    "atencion_sin_guia": "Cross-Att.",
    "atencion_guiada": "Cross-Att.<br>guiada",
}
ORDEN_MODELOS = ["normal_sin_guia", "cbam_sin_guia", "cbam_guiada", "self_sin_guia",
                 "self_guiada", "atencion_sin_guia", "atencion_guiada"]


def tinte(hex_color, alfa):
    r, g, b = (int(hex_color[k:k + 2], 16) for k in (1, 3, 5))
    return f"rgba({r},{g},{b},{alfa:.2f})"


def tabla_modelos(claves):
    votos = np.stack([probs_de(c) for c in claves]).argmax(-1)
    cuentas = {t: np.bincount(votos[:, TAGS.index(t)], minlength=8) for t in ORDEN_MODELOS}
    reales = [real_de(c) for c in claves]
    real = np.bincount(reales, minlength=8) if all(r is not None for r in reales) else None
    tope = max(max(v.max() for v in cuentas.values()), real.max() if real is not None else 0, 1)

    cab = '<th class="clase">Clase</th>' + ('<th class="num col-real">Real</th>' if real is not None else "")
    cab += "".join(f'<th class="num">{CORTO_MODELO[t]}</th>' for t in ORDEN_MODELOS)
    filas = []
    for c in range(8):
        color = COLORES[c]
        celdas = f'<td class="clase">{punto(c)}{M.CLASES_ES[c]}</td>'
        if real is not None:
            celdas += f'<td class="num col-real"><span class="cifra">{real[c]}</span></td>'
        for t in ORDEN_MODELOS:
            v = int(cuentas[t][c])
            fondo = tinte(color, 0.08 + 0.42 * v / tope) if v else "transparent"
            extra = ""
            clase = "num"
            if real is not None and v != real[c]:
                dif = v - int(real[c])
                extra = f'<span class="dif">{dif:+d}</span>'
                clase += " distinto"
            elif v == 0:
                clase += " cero"
            celdas += (f'<td class="{clase}"><span class="caja" style="background:{fondo}">'
                       f'<span class="cifra">{v}</span>{extra}</span></td>')
        filas.append(f"<tr>{celdas}</tr>")

    n = len(claves)
    pie = '<tr class="total"><td class="clase">Total</td>' + (f'<td class="num col-real">{n}</td>' if real is not None else "")
    pie += "".join(f'<td class="num">{n}</td>' for _ in ORDEN_MODELOS) + "</tr>"
    if real is not None:
        aciertos = [int((votos[:, TAGS.index(t)] == np.array(reales)).sum()) for t in ORDEN_MODELOS]
        mejor = max(aciertos)
        pie += '<tr class="aciertos"><td class="clase">Aciertos</td><td class="col-real"></td>' + "".join(
            f'<td class="num"><span class="acierto{" top" if a == mejor else ""}">{a}<small>/{n}</small></span>'
            f'<span class="barrita"><i style="width:{100 * a / n:.1f}%"></i></span></td>' for a in aciertos) + "</tr>"
    return (f'<div class="envoltura-modelos"><table class="tabla-modelos"><thead><tr>{cab}</tr></thead>'
            f'<tbody>{"".join(filas)}</tbody><tfoot>{pie}</tfoot></table></div>')


def imagen_mesa(clave, arq, cabezas, corte, ver_mapa, intensidad):
    rgb = rgb_de(clave)
    if not ver_mapa:
        return rgb

    def compuesto(tag):
        lista = [m for n, m in mapas_de(tag, clave) if arq in ("normal", "cbam") or n in cabezas]
        if not lista:
            lista = [m for _, m in mapas_de(tag, clave)]
        norm = [(m - m.min()) / max(m.max() - m.min(), 1e-8) for m in lista]
        return A.superponer(rgb, np.mean(norm, 0), intensidad)

    if arq == "normal":
        return compuesto("normal_sin_guia")
    sufijo = {"cbam": "cbam", "self": "self", "atencion": "atencion"}[arq]
    return A.dividir(compuesto(f"{sufijo}_sin_guia"), compuesto(f"{sufijo}_guiada"), corte)


# Cabecera

izq, der = st.columns([1.6, 1], vertical_alignment="bottom")
with izq:
    st.markdown(
        '<div class="cabecera"><h1>Mesa de células</h1>'
        '<p>Ocho tipos de células de sangre periférica clasificadas por una CNN y tres mecanismos de '
        'atención, cada uno con y sin guía morfológica. Grupo 12, Deep Learning.</p></div>',
        unsafe_allow_html=True)
with der:
    st.segmented_control("Vista", ["Subir imágenes", "Mesa", "Experimento"], key="vista",
                         required=True, label_visibility="collapsed")

st.write("")


# Vista mesa

def vista_mesa():
    a, b, _ = st.columns([1.15, 1.6, 1.2], vertical_alignment="bottom")
    with a:
        st.segmented_control("Lote", ["Demostración", "Test completo", "Mis imágenes"], key="lote",
                             required=True, on_change=al_cambiar_filtro)
    with b:
        st.segmented_control("Mostrar", ["Todas", "Con desacuerdo", "Con algún error"], key="filtro",
                             required=True, on_change=al_cambiar_filtro)
    claves = filtrar(claves_lote(ss.lote), ss.filtro)
    if not claves:
        if ss.lote == "Mis imágenes" and not ss.mis_claves:
            st.info("Todavía no has subido imágenes. Cárgalas en la pestaña «Subir imágenes» y dale "
                    "«Procesar imágenes»; al terminar vuelves aquí con el conteo.")
            st.button("Ir a Subir imágenes", type="primary", on_click=ir_a_subir)
        else:
            st.info("Ninguna imagen de este lote cumple el filtro. Cambia a «Todas».")
        return

    pos = min(ss.pos[ss.lote], len(claves) - 1)
    ss.pos[ss.lote] = pos
    clave = claves[pos]

    col_rec, col_cel, col_jur = st.columns([1.0, 1.25, 1.05], gap="large")

    with col_rec:
        st.markdown('<p class="titulo-col">Recuento del lote</p>'
                    f'<p class="nota">{miles(len(claves))} células. Cada barra es la fórmula que entrega '
                    'un modelo; la primera, cuando existe, es la del patólogo.</p>',
                    unsafe_allow_html=True)
        st.markdown(tabla_conteo(claves), unsafe_allow_html=True)
        fig, cuentas, nombres = grafico_recuento(claves)
        st.plotly_chart(fig, config={"displayModeBar": False}, key="recuento")
        st.markdown(leyenda(), unsafe_allow_html=True)

    with col_cel:
        real = real_de(clave)
        etiqueta = (f'<span class="real">{punto(real)}{M.CLASES_ES[real]} según el patólogo</span>'
                    if real is not None else '<span class="real">Sin etiqueta</span>')
        st.markdown(f'<div class="ficha"><span class="codigo">{html.escape(codigo_de(clave))}</span>'
                    f'{etiqueta}<span class="nota" style="margin:0">{miles(pos + 1)} de {miles(len(claves))}</span></div>',
                    unsafe_allow_html=True)

        arq = st.segmented_control("Mapa de", M.ARQUITECTURAS, format_func=M.NOMBRE_ARQ.get,
                                   default="cbam", key="arq_mapa", required=True)
        cabezas = []
        if arq in ("self", "atencion"):
            cabezas = st.pills("Cabezas", A.CABEZAS_GUIADAS, selection_mode="multi",
                               default=["Núcleo", "Citoplasma", "Contorno"], key=f"cabezas_{arq}",
                               help="En la variante guiada, las cabezas 1, 2 y 3 se supervisaron hacia "
                                    "núcleo, citoplasma y contorno. En la variante sin guía son las mismas "
                                    "cabezas, pero aprendieron sin guía.")
        corte, intensidad, ver_mapa = 0.5, 0.65, True
        espacio_img = st.empty()
        if arq != "normal":
            st.markdown('<div class="rotulos"><span>Sin guía</span><span>Guiada</span></div>',
                        unsafe_allow_html=True)
            corte = st.slider("Corte sin guía / guiada", 0.0, 1.0, 0.5, 0.01, label_visibility="collapsed",
                              key="corte", width=450)
        else:
            st.markdown('<p class="nota">La CNN no tiene un módulo de atención. El mapa es Grad-CAM '
                        'sobre su último bloque convolucional, para la clase que predice.</p>',
                        unsafe_allow_html=True)
        k1, k2, k3 = st.columns([1.1, 0.75, 1.3], vertical_alignment="center")
        with k1:
            ver_mapa = st.toggle("Mostrar mapa", value=True, key="ver_mapa")
        k2.markdown('<p class="nota" style="margin:0;text-align:right">Intensidad</p>', unsafe_allow_html=True)
        with k3:
            intensidad = st.slider("Intensidad del mapa", 0.2, 1.0, 0.65, 0.05, key="intensidad",
                                   disabled=not ver_mapa, label_visibility="collapsed")
        img = imagen_mesa(clave, arq, cabezas, corte, ver_mapa, intensidad)
        espacio_img.image(img, width=450)

    with col_jur:
        st.markdown('<p class="titulo-col">Cómo la califica cada modelo</p>'
                    '<p class="nota">La franja reparte la probabilidad entre las ocho clases. '
                    'Pasa el cursor sobre ella para ver cada valor.</p>', unsafe_allow_html=True)
        st.markdown(jurado_html(clave), unsafe_allow_html=True)

    # carrete
    st.write("")
    total_pag = (len(claves) + POR_PAGINA - 1) // POR_PAGINA
    pagina = min(ss.pagina[ss.lote], total_pag - 1)
    if not (pagina * POR_PAGINA <= pos < (pagina + 1) * POR_PAGINA) and ss.get("_pos_previa") != pos:
        pagina = pos // POR_PAGINA
        ss.pagina[ss.lote] = pagina
    ss["_pos_previa"] = pos

    n1, n2, n3, n4 = st.columns([0.9, 0.9, 5, 1.6], vertical_alignment="center")
    n1.button("Anterior", on_click=mover, args=(-1, len(claves)), disabled=pos == 0, width="stretch")
    n2.button("Siguiente", on_click=mover, args=(1, len(claves)), disabled=pos == len(claves) - 1,
              width="stretch")
    n3.markdown('<p class="nota" style="margin:0">La línea de colores bajo cada miniatura muestra el voto '
                'de los 7 modelos. Si tiene más de un color, no se pusieron de acuerdo.</p>',
                unsafe_allow_html=True)
    with n4:
        p1, p2, p3 = st.columns([1, 1.4, 1], vertical_alignment="center")
        p1.button("‹", key="pag_ant", on_click=cambiar_pagina, args=(-1, total_pag), disabled=pagina == 0,
                  width="stretch")
        p2.markdown(f'<p class="nota" style="margin:0;text-align:center">{pagina + 1} / {total_pag}</p>',
                    unsafe_allow_html=True)
        p3.button("›", key="pag_sig", on_click=cambiar_pagina, args=(1, total_pag),
                  disabled=pagina >= total_pag - 1, width="stretch")

    inicio = pagina * POR_PAGINA
    columnas = st.columns(POR_PAGINA, gap="small")
    for k, col in enumerate(columnas):
        i = inicio + k
        if i >= len(claves):
            break
        c = claves[i]
        with col:
            st.image(miniatura(c), width="stretch")
            st.markdown(firma(votos_de(c)), unsafe_allow_html=True)
            st.button(codigo_de(c), key=f"mini_{ss.lote}_{i}", on_click=ir_a, args=(i,),
                      type="primary" if i == pos else "secondary", width="stretch")

    st.write("")
    st.markdown('<p class="titulo-col">Conteo por clase en cada modelo</p>'
                '<p class="nota">Cuántas células del lote asigna cada modelo a cada clase; el color se intensifica '
                'con el número. Cuando el lote tiene etiqueta, las celdas que no coinciden con la columna Real '
                'quedan marcadas con la diferencia, y abajo se ve cuántas acierta cada modelo.</p>',
                unsafe_allow_html=True)
    st.markdown(tabla_modelos(claves), unsafe_allow_html=True)



# Vista subir imágenes

def vista_subir():
    izq, der = st.columns([1.5, 1], gap="large")
    with izq:
        st.markdown('<p class="titulo-col">Sube tus imágenes</p>'
                    '<p class="nota">Cada imagen debe tener una sola célula centrada, como las que entrega el '
                    'analizador CellaVision. Una foto del frotis completo no sirve: los modelos se entrenaron '
                    'con recortes de una célula. Formatos JPG, PNG, BMP o TIFF.</p>', unsafe_allow_html=True)
        archivos = st.file_uploader("Imágenes", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
                                    accept_multiple_files=True, label_visibility="collapsed",
                                    key=f"subidor_{ss.get('subidor', 0)}")
        archivos = archivos or []
        n = len(archivos)
        texto = ("Ninguna imagen seleccionada." if n == 0 else
                 f"{n} imagen seleccionada." if n == 1 else f"{n} imágenes seleccionadas.")
        st.markdown(f'<p class="nota" style="margin:.3rem 0 .6rem">{texto}</p>', unsafe_allow_html=True)
        procesar = st.button("Procesar imágenes", type="primary", disabled=n == 0)

        if procesar:
            barra = st.progress(0.0, text="Preparando…")
            nuevas = []
            for k, f in enumerate(archivos):
                barra.progress(k / n, text=f"Clasificando {k + 1} de {n}: {f.name}")
                datos = f.getvalue()
                sha = hashlib.sha1(datos).hexdigest()[:16]
                subidas()[sha] = datos
                ss.nombres[sha] = Path(f.name).stem
                try:
                    probs_subida(sha)
                except Exception:
                    st.warning(f"No se pudo leer {f.name}; se dejó por fuera.")
                    continue
                if f"s:{sha}" not in nuevas:
                    nuevas.append(f"s:{sha}")
            barra.progress(1.0, text="Listo")
            if nuevas:
                ss.mis_claves = nuevas
                ss.subidor = ss.get("subidor", 0) + 1
                ss["_ir_a"] = {"vista": "Mesa", "lote": "Mis imágenes"}
                st.rerun()

    with der:
        if archivos:
            st.markdown('<p class="titulo-col">Vista previa</p>', unsafe_allow_html=True)
            columnas = st.columns(4, gap="small")
            for k, f in enumerate(archivos[:16]):
                with Image.open(f) as im:
                    columnas[k % 4].image(im.convert("RGB").resize((112, 112)), caption=Path(f.name).stem[:12],
                                          width="stretch")
            if n > 16:
                st.markdown(f'<p class="nota">y {n - 16} más.</p>', unsafe_allow_html=True)
        elif ss.mis_claves:
            st.markdown(f'<p class="nota">Ya hay {len(ss.mis_claves)} imágenes procesadas en el lote «Mis '
                        'imágenes». Si procesas otras, las reemplazan.</p>', unsafe_allow_html=True)
            st.button("Ver en la Mesa", on_click=abrir_mis_imagenes)


def abrir_mis_imagenes():
    ss.vista = "Mesa"
    ss.lote = "Mis imágenes"
    ss.filtro = "Todas"
    ss.pos["Mis imágenes"] = 0
    ss.pagina["Mis imágenes"] = 0


# Vista experimento

def f1_por_clase(real, pred):
    f1 = []
    for c in range(8):
        tp = ((pred == c) & (real == c)).sum()
        den = (pred == c).sum() + (real == c).sum()
        f1.append(2 * tp / den if den else 0)
    return np.array(f1)


ARQ_EQUIPO = {"cbam": "CNN + CBAM", "self": "CNN + Self-Attention", "atencion": "CNN + Cross-Attention"}
CAPA = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", separators=",.",
            font=dict(family="Schibsted Grotesk, sans-serif", color="#C9CFDB"),
            hoverlabel=dict(bgcolor="#242B3A", font_family="Schibsted Grotesk"))


def coma(x, dec=2, signo=False):
    return (f"{x:+.{dec}f}" if signo else f"{x:.{dec}f}").replace(".", ",")


def vista_experimento():
    real = T["real"].astype(int)
    filas = []
    for tag in ORDEN_MODELOS:
        pred = T["pred_corrida"][TAGS.index(tag)]
        f1 = f1_por_clase(real, pred)
        filas.append(dict(tag=tag, modelo=ETIQUETA[tag], acc=(pred == real).mean(), f1=f1.mean(),
                          errores=int((pred != real).sum()), f1_clase=f1))
    df = pd.DataFrame(filas).set_index("tag")
    mejor = df.f1.idxmax()
    efecto, concentracion = tablas_equipo()
    efecto = efecto.set_index("arquitectura")

    izq, der = st.columns([1, 1], gap="large")
    with izq:
        st.markdown('<p class="titulo-col">Desempeño en test</p>'
                    '<p class="nota">2.562 imágenes que ningún modelo vio durante el entrenamiento. '
                    'El F1 macro pesa igual las ocho clases, por eso es la métrica principal.</p>',
                    unsafe_allow_html=True)
        cuerpo = "".join(
            f'<tr class="{"mejor" if t == mejor else ""}"><td>{r.modelo}</td>'
            f'<td class="num">{pct(r.acc)}</td><td class="num">{pct(r.f1)}</td>'
            f'<td class="num">{r.errores}</td></tr>' for t, r in df.iterrows())
        st.markdown('<table class="tabla-exp"><thead><tr><th>Modelo</th><th style="text-align:right">'
                    'Accuracy</th><th style="text-align:right">F1 macro</th><th style="text-align:right">'
                    f'Errores</th></tr></thead><tbody>{cuerpo}</tbody></table>', unsafe_allow_html=True)
        difieren = int((T["pred_corrida"] != T["pred"]).sum())
        st.markdown('<p class="nota" style="margin-top:.5rem">Predicciones de la corrida final del notebook. '
                    f'La app, que clasifica en CPU, coincide con ellas en todas menos {difieren} de las '
                    f'{miles(T["pred"].size)} predicciones, por la precisión mixta usada en GPU.</p>',
                    unsafe_allow_html=True)

        st.write("")
        st.markdown('<p class="titulo-col">Qué pasó al agregar la guía</p>'
                    '<p class="nota">Imágenes que la variante sin guía fallaba y la guiada acierta '
                    '(corregidas), y al revés (nuevos errores).</p>', unsafe_allow_html=True)
        nombres, corregidas, nuevos, persisten = [], [], [], []
        for arq in ["cbam", "self", "atencion"]:
            base = T["pred_corrida"][TAGS.index(f"{arq}_sin_guia")] == real
            guia = T["pred_corrida"][TAGS.index(f"{arq}_guiada")] == real
            nombres.append(M.NOMBRE_ARQ[arq])
            corregidas.append(int((~base & guia).sum()))
            nuevos.append(int((base & ~guia).sum()))
            persisten.append(int((~base & ~guia).sum()))
        fig = go.Figure()
        fig.add_bar(y=nombres, x=[-v for v in nuevos], orientation="h", name="Nuevos errores",
                    marker_color="#F08AA6", customdata=nuevos,
                    hovertemplate="%{y}: %{customdata} nuevos errores<extra></extra>")
        fig.add_bar(y=nombres, x=corregidas, orientation="h", name="Corregidas",
                    marker_color="#7CCF8A", hovertemplate="%{y}: %{x} corregidas<extra></extra>")
        tope = max(nuevos + corregidas) + 8
        marcas = list(range(0, tope, 20))
        fig.update_layout(
            barmode="relative", height=210, bargap=0.4, margin=dict(l=0, r=0, t=4, b=0), **CAPA,
            xaxis=dict(range=[-tope, tope], tickvals=[-m for m in marcas[:0:-1]] + marcas,
                       ticktext=[str(m) for m in marcas[:0:-1]] + [str(m) for m in marcas],
                       showgrid=False, zeroline=True, zerolinecolor="#4A5468"),
            yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, config={"displayModeBar": False}, key="cambios")
        texto = ", ".join(f"{n} {p}" for n, p in zip(nombres, persisten))
        st.markdown(f'<p class="nota">Errores que siguen en ambas variantes: {texto}.</p>',
                    unsafe_allow_html=True)

        st.write("")
        st.markdown('<p class="titulo-col">Hacia dónde mira la atención</p>'
                    '<p class="nota">Porcentaje de la atención que cae dentro de cada región, medido en '
                    'validación sobre las pseudo-máscaras. La guía se diseñó para subir estos valores.</p>',
                    unsafe_allow_html=True)
        conc = concentracion.copy()
        filas_c = []
        for modelo in ["CNN + CBAM", "CNN + Self-Attention", "CNN + Cross-Attention"]:
            sub = conc[conc.modelo == modelo]
            for region in ["Célula", "Núcleo", "Citoplasma", "Contorno"]:
                par = sub[sub.region == region].set_index("guiada").masa_pct
                if len(par) < 2:
                    continue
                cambio = par[True] - par[False]
                filas_c.append(f'<tr><td>{modelo.replace("CNN + ", "")}</td><td>{region}</td>'
                               f'<td class="num">{coma(par[False], 1)} %</td>'
                               f'<td class="num">{coma(par[True], 1)} %</td>'
                               f'<td class="num sube">{coma(cambio, 1, True)} pp</td></tr>')
        st.markdown('<table class="tabla-exp"><thead><tr><th>Modelo</th><th>Región</th>'
                    '<th style="text-align:right">Sin guía</th><th style="text-align:right">Guiada</th>'
                    f'<th style="text-align:right">Cambio</th></tr></thead><tbody>{"".join(filas_c)}</tbody>'
                    '</table>', unsafe_allow_html=True)

    with der:
        st.markdown('<p class="titulo-col">Efecto de la guía en el F1 macro</p>'
                    '<p class="nota">Guiada menos sin guía, en puntos porcentuales, con su intervalo de '
                    'confianza del 95 %. Si el intervalo cruza el cero, el cambio no es concluyente.</p>',
                    unsafe_allow_html=True)
        nombres_e, deltas, bajos, altos = [], [], [], []
        for arq in ["cbam", "self", "atencion"]:
            fila = efecto.loc[ARQ_EQUIPO[arq]]
            nombres_e.append(M.NOMBRE_ARQ[arq])
            deltas.append(fila.delta_pp)
            bajos.append(fila.ic_inf_pp)
            altos.append(fila.ic_sup_pp)
        colores = ["#F08AA6" if a < 0 else ("#7CCF8A" if b > 0 else "#B8BFCC") for b, a in zip(bajos, altos)]
        fig = go.Figure()
        for n, d, b, a, col in zip(nombres_e, deltas, bajos, altos, colores):
            fig.add_scatter(x=[b, a], y=[n, n], mode="lines", line=dict(color=col, width=4),
                            hoverinfo="skip", showlegend=False)
            fig.add_scatter(x=[d], y=[n], mode="markers+text", showlegend=False,
                            marker=dict(size=13, color=col, line=dict(width=2, color="#1A1F2B")),
                            text=[f"{coma(d, 2, True)} pp"], textposition="top center",
                            textfont=dict(size=12, color="#ECE7DE"),
                            hovertemplate=f"{n}: {coma(d, 2, True)} pp<br>IC 95 %: [{coma(b, 2, True)}, "
                                          f"{coma(a, 2, True)}]<extra></extra>")
        lim = max(abs(min(bajos)), abs(max(altos))) + 0.6
        fig.update_layout(height=250, margin=dict(l=0, r=10, t=28, b=0), **CAPA,
                          xaxis=dict(range=[-lim, lim], ticksuffix=" pp", zeroline=True, zerolinecolor="#6A7488",
                                     zerolinewidth=1.5, showgrid=False),
                          yaxis=dict(autorange="reversed", showgrid=False))
        st.plotly_chart(fig, config={"displayModeBar": False}, key="efecto_ic")

        st.markdown('<p class="titulo-col">Cambio de F1 por clase con la guía</p>'
                    '<p class="nota">Puntos porcentuales, guiada menos sin guía. Rosado: la guía empeoró '
                    'esa clase; verde: la mejoró.</p>', unsafe_allow_html=True)
        delta = np.array([100 * (df.loc[f"{a}_guiada"].f1_clase - df.loc[f"{a}_sin_guia"].f1_clase)
                          for a in ["cbam", "self", "atencion"]])
        lim = max(abs(delta).max(), 1)
        fig = go.Figure(go.Heatmap(
            z=delta.T, x=["CBAM", "Self-Attention", "Cross-Attention"], y=M.CLASES_ES,
            zmin=-lim, zmax=lim, colorscale=[[0, "#F08AA6"], [0.5, "#242B3A"], [1, "#7CCF8A"]],
            text=[[coma(v, 1, True) for v in fila] for fila in delta.T], texttemplate="%{text}",
            textfont=dict(size=13), showscale=False, xgap=3, ygap=3,
            hovertemplate="%{y}, %{x}: %{z:+.2f} pp<extra></extra>"))
        fig.update_layout(height=400, margin=dict(l=0, r=0, t=4, b=0), **CAPA,
                          yaxis=dict(autorange="reversed"), xaxis=dict(side="top"))
        st.plotly_chart(fig, config={"displayModeBar": False}, key="delta_f1")

        st.markdown(
            '<p class="nota" style="font-size:.86rem;color:#B8BFCC">La guía usa pseudo-máscaras de célula, '
            'núcleo, citoplasma y contorno para empujar la atención hacia esas regiones, y lo consigue: '
            'en las tres arquitecturas sube la proporción de atención dentro de las regiones, sobre todo en '
            'CBAM, que pasa a concentrarse en la célula en lugar del fondo. Ese cambio no se traduce en mejor '
            'clasificación. En CBAM el F1 macro baja de forma clara, con un intervalo completamente por '
            'debajo de cero. En Self-Attention y Cross-Attention los cambios son pequeños y sus intervalos '
            'incluyen el cero, así que no se puede afirmar que la guía mejore o empeore esos modelos. El '
            'mejor modelo sigue siendo Self-Attention sin guía.</p>', unsafe_allow_html=True)


if ss.vista == "Subir imágenes":
    vista_subir()
elif ss.vista == "Mesa":
    vista_mesa()
else:
    vista_experimento()
