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
    "normal_original": "CNN",
    "cbam_original": "CBAM",
    "self_original": "Self-Attention",
    "atencion_original": "Cross-Attention",
    "cbam_guiada_desde_cero": "CBAM guiada",
    "self_guiada_desde_cero": "Self-Attention guiada",
    "atencion_guiada_desde_cero": "Cross-Attention guiada",
}
GRUPOS = [
    ("normal", ["normal_original"]),
    ("cbam", ["cbam_original", "cbam_guiada_desde_cero"]),
    ("self", ["self_original", "self_guiada_desde_cero"]),
    ("atencion", ["atencion_original", "atencion_guiada_desde_cero"]),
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
.voto { display: grid; grid-template-columns: 4.4rem 1fr 9.6rem; align-items: center; gap: .55rem;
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
.tabla-exp { width: 100%; border-collapse: collapse; font-size: .88rem; }
.tabla-exp th, .tabla-exp td { border-left: none !important; border-right: none !important; }
.tabla-exp th { text-align: left; font-weight: 500; color: #8D96A8; padding: .4rem .5rem;
                border-bottom: 1px solid #343D50; }
.tabla-exp td { padding: .45rem .5rem; border-bottom: 1px solid #262E3E; }
.tabla-exp td.num { text-align: right; }
.tabla-exp tr.mejor td { color: #F7D7E0; font-weight: 600; }

div[data-testid="stImage"] img { border-radius: 4px; }
div[data-testid="stSliderThumbValue"], div[data-testid="stSliderTickBarMin"],
div[data-testid="stSliderTickBarMax"] { display: none; }
</style>
""", unsafe_allow_html=True)


# Datos y modelos

@st.cache_resource
def cargar_modelos():
    torch.set_num_threads(2)
    return {t: M.cargar(t, RAIZ / "pesos") for t in TAGS}


@st.cache_resource
def cargar_test():
    d = np.load(DATOS / "test.npz")
    t = {k: d[k] for k in d.files}
    t["probs"] = t["probs"].astype(np.float32)
    t["pred"] = t["probs"].argmax(-1)
    return t


@st.cache_resource
def subidas():
    return {}


@st.cache_data
def tablas_equipo():
    return (pd.read_csv(DATOS / "resumen_errores_siete_modelos.csv"),
            pd.read_csv(DATOS / "resumen_comparacion_errores.csv"))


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


@st.cache_data(max_entries=512)
def probs_subida(sha):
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
def mapas_de(tag, clave):
    arq, variante = M.VARIANTES[tag]
    return A.mapas(cargar_modelos()[tag], arq, variante, M.a_tensor(rgb_de(clave)))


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


def abrir(lote, clave):
    visibles = filtrar(claves_lote(lote), ss.filtro)
    if clave not in visibles:
        ss.filtro = "Todas"
        visibles = claves_lote(lote)
    i = visibles.index(clave)
    ss.lote = lote
    ss.pos[lote] = i
    ss.pagina[lote] = i // POR_PAGINA
    ss.vista = "Mesa"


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
            variante = "guiada" if "guiada" in tag else ("" if arq == "normal" else "original")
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
    orden = ["normal_original", "cbam_original", "cbam_guiada_desde_cero", "self_original",
             "self_guiada_desde_cero", "atencion_original", "atencion_guiada_desde_cero"]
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
        return compuesto("normal_original")
    sufijo = {"cbam": "cbam", "self": "self", "atencion": "atencion"}[arq]
    return A.dividir(compuesto(f"{sufijo}_original"), compuesto(f"{sufijo}_guiada_desde_cero"), corte)


# Cabecera

izq, der = st.columns([1.6, 1], vertical_alignment="bottom")
with izq:
    st.markdown(
        '<div class="cabecera"><h1>Mesa de células</h1>'
        '<p>Ocho tipos de células de sangre periférica clasificadas por una CNN y tres mecanismos de '
        'atención, cada uno con y sin guía morfológica. Grupo 12, Deep Learning.</p></div>',
        unsafe_allow_html=True)
with der:
    st.segmented_control("Vista", ["Subir imágenes", "Mesa", "Espacio", "Experimento"], key="vista",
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
        with st.expander("Conteo de cada modelo"):
            tabla = pd.DataFrame(cuentas[::-1], index=nombres[::-1], columns=M.CLASES_CORTO)
            st.dataframe(tabla, width="stretch")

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
                                    "núcleo, citoplasma y contorno. En la original son las mismas "
                                    "cabezas, pero aprendieron sin guía.")
        corte, intensidad, ver_mapa = 0.5, 0.65, True
        espacio_img = st.empty()
        if arq != "normal":
            st.markdown('<div class="rotulos"><span>Original</span><span>Guiada</span></div>',
                        unsafe_allow_html=True)
            corte = st.slider("Corte original / guiada", 0.0, 1.0, 0.5, 0.01, label_visibility="collapsed",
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


# Vista espacio

def vista_espacio():
    a, v, b = st.columns([1.6, 0.9, 1.2], vertical_alignment="bottom")
    with a:
        arq = st.segmented_control("Espacio de características de", M.ARQUITECTURAS,
                                   format_func=M.NOMBRE_ARQ.get, default="self", key="arq_espacio",
                                   required=True)
    with v:
        variante = st.segmented_control("Variante", ["Original", "Guiada"], default="Original",
                                        key="var_espacio", required=True, disabled=arq == "normal")
    tag = f"{arq}_original" if arq == "normal" or variante == "Original" else f"{arq}_guiada_desde_cero"
    with b:
        color = st.segmented_control("Color", ["Clase real", "Predicción", "Errores"], default="Clase real",
                                     key="color_espacio", required=True)

    j = TAGS.index(tag)
    xy = T["coords"][j]
    real = T["real"].astype(int)
    pred = T["pred"][j]
    errores = np.where(pred != real)[0]

    fig = go.Figure()
    if color == "Errores":
        bien = np.where(pred == real)[0]
        fig.add_scattergl(x=xy[bien, 0], y=xy[bien, 1], mode="markers", name="Acierto",
                          customdata=bien, marker=dict(size=4, color="#5A6377", opacity=0.55),
                          hovertemplate="T-%{customdata:04d}<extra>acierto</extra>")
        for c in range(8):
            idx = errores[pred[errores] == c]
            if len(idx):
                fig.add_scattergl(
                    x=xy[idx, 0], y=xy[idx, 1], mode="markers", name=f"Predijo {M.CLASES_ES[c]}",
                    customdata=idx, text=[M.CLASES_ES[r] for r in real[idx]],
                    marker=dict(size=9, color=COLORES[c], symbol="x", line=dict(width=0)),
                    hovertemplate=f"T-%{{customdata:04d}}<br>Real: %{{text}}<br>Predijo: {M.CLASES_ES[c]}<extra></extra>")
    else:
        ref = real if color == "Clase real" else pred
        for c in range(8):
            idx = np.where(ref == c)[0]
            fig.add_scattergl(
                x=xy[idx, 0], y=xy[idx, 1], mode="markers", name=M.CLASES_ES[c], customdata=idx,
                text=[M.CLASES_ES[p] for p in pred[idx]] if color == "Clase real" else
                [M.CLASES_ES[r] for r in real[idx]],
                marker=dict(size=6, color=COLORES[c], opacity=0.8, line=dict(width=0)),
                hovertemplate=(f"T-%{{customdata:04d}}<br>Real: {M.CLASES_ES[c]}<br>Predijo: %{{text}}<extra></extra>"
                               if color == "Clase real" else
                               f"T-%{{customdata:04d}}<br>Predijo: {M.CLASES_ES[c]}<br>Real: %{{text}}<extra></extra>"))
        fig.add_scattergl(x=xy[errores, 0], y=xy[errores, 1], mode="markers", name="Error",
                          customdata=errores, hoverinfo="skip",
                          marker=dict(size=10, color="rgba(0,0,0,0)", line=dict(width=1.2, color="#F2EEE6")))

    sel = ss.get("sel_espacio")
    if sel is not None:
        fig.add_scattergl(x=[xy[sel, 0]], y=[xy[sel, 1]], mode="markers", hoverinfo="skip", showlegend=False,
                          marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(width=2.5, color="#F08AA6")))

    fig.update_layout(
        height=640, margin=dict(l=0, r=0, t=8, b=0), dragmode="pan",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        separators=",.", font=dict(family="Schibsted Grotesk, sans-serif", color="#C9CFDB"),
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
        legend=dict(orientation="h", y=-0.02, x=0, font=dict(size=12), itemclick="toggle"),
        hoverlabel=dict(bgcolor="#242B3A", font_family="Schibsted Grotesk"),
    )

    graf, panel = st.columns([2.2, 1], gap="large")
    with graf:
        evento = st.plotly_chart(fig, key=f"umap_{tag}_{color}", on_select="rerun", selection_mode="points",
                                 config={"displayModeBar": False, "scrollZoom": True})
        puntos = (evento or {}).get("selection", {}).get("points", []) if evento else []
        if puntos:
            dato = puntos[0].get("customdata")
            nuevo = int(dato[0] if isinstance(dato, (list, tuple)) else dato)
            if nuevo != ss.get("sel_espacio"):
                ss.sel_espacio = nuevo
                st.rerun()

    with panel:
        acc = (pred == real).mean()
        st.markdown(
            f'<p class="titulo-col">{ETIQUETA[tag]}</p>'
            f'<p class="nota">Cada punto es una de las {miles(N_TEST)} imágenes de test, ubicada con UMAP a partir '
            f'del vector de 64 valores que el modelo entrega a su capa final. Si dos células quedan cerca, '
            f'el modelo las ve parecidas. Acierta en el {pct(acc)} y se equivoca en {len(errores)}.</p>'
            , unsafe_allow_html=True)
        sel = ss.get("sel_espacio")
        if sel is None:
            st.markdown('<p class="nota">Haz clic en un punto para ver la célula. Arrastra para moverte y '
                        'usa la rueda del ratón para acercarte.</p>', unsafe_allow_html=True)
        else:
            clave = f"t:{sel}"
            im, bt = st.columns([1.3, 1], vertical_alignment="bottom")
            im.image(rgb_de(clave), width="stretch")
            bt.markdown(f'<div class="ficha"><span class="codigo">{codigo_de(clave)}</span></div>',
                        unsafe_allow_html=True)
            bt.button("Abrir en la mesa", type="primary", on_click=abrir, args=("Test completo", clave),
                      width="stretch")
            st.markdown(jurado_html(clave), unsafe_allow_html=True)

    st.markdown('<p class="nota">El granulocito inmaduro está en casi todos los errores: se confunde sobre '
                'todo con el neutrófilo y, en menor medida, con el basófilo y el monocito. Cambia de modelo '
                'para ver cómo cada uno separa esas nubes.</p>', unsafe_allow_html=True)


# Vista experimento

def f1_macro(real, pred):
    f1 = []
    for c in range(8):
        tp = ((pred == c) & (real == c)).sum()
        den = (pred == c).sum() + (real == c).sum()
        f1.append(2 * tp / den if den else 0)
    return np.array(f1)


def vista_experimento():
    real = T["real"].astype(int)
    filas = []
    for j, tag in enumerate(TAGS):
        pred = T["pred"][j]
        f1 = f1_macro(real, pred)
        filas.append(dict(tag=tag, modelo=ETIQUETA[tag], acc=(pred == real).mean(), f1=f1.mean(),
                          errores=int((pred != real).sum()), f1_clase=f1))
    df = pd.DataFrame(filas)
    orden = ["normal_original", "cbam_original", "cbam_guiada_desde_cero", "self_original",
             "self_guiada_desde_cero", "atencion_original", "atencion_guiada_desde_cero"]
    df = df.set_index("tag").loc[orden]
    mejor = df.f1.idxmax()

    izq, der = st.columns([1.05, 1], gap="large")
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
        st.markdown('<p class="nota" style="margin-top:.5rem">Valores recalculados en CPU con precisión '
                    'completa. Coinciden imagen por imagen con los del equipo, salvo una imagen en '
                    'Self-Attention guiada, que en GPU con precisión mixta daba 97,46 %.</p>',
                    unsafe_allow_html=True)

        st.write("")
        _, cambios = tablas_equipo()
        cambios = cambios.set_index("arquitectura").loc[["cbam", "self", "atencion"]]
        st.markdown('<p class="titulo-col">Qué pasó al agregar la guía</p>'
                    '<p class="nota">Imágenes que la variante original fallaba y la guiada acierta '
                    '(corregidas), y al revés (nuevos errores).</p>', unsafe_allow_html=True)
        nombres = [M.NOMBRE_ARQ[a] for a in cambios.index]
        fig = go.Figure()
        fig.add_bar(y=nombres, x=-cambios.error_nuevo, orientation="h", name="Nuevos errores",
                    marker_color="#F08AA6", customdata=cambios.error_nuevo,
                    hovertemplate="%{y}: %{customdata} nuevos errores<extra></extra>")
        fig.add_bar(y=nombres, x=cambios.error_corregido, orientation="h", name="Corregidas",
                    marker_color="#7CCF8A", hovertemplate="%{y}: %{x} corregidas<extra></extra>")
        fig.add_scatter(y=nombres, x=[0] * 3, mode="markers", showlegend=False, hoverinfo="skip",
                        marker=dict(size=1, color="rgba(0,0,0,0)"))
        tope = int(cambios[["error_nuevo", "error_corregido"]].values.max()) + 10
        fig.update_layout(
            barmode="relative", height=210, bargap=0.4, margin=dict(l=0, r=0, t=4, b=0),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            separators=",.", font=dict(family="Schibsted Grotesk, sans-serif", color="#C9CFDB"),
            xaxis=dict(range=[-tope, tope], tickvals=[-60, -40, -20, 0, 20, 40, 60],
                       ticktext=["60", "40", "20", "0", "20", "40", "60"], showgrid=False, zeroline=True,
                       zerolinecolor="#4A5468"),
            yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.2),
            hoverlabel=dict(bgcolor="#242B3A"))
        st.plotly_chart(fig, config={"displayModeBar": False}, key="cambios")
        persisten = ", ".join(f"{M.NOMBRE_ARQ[a]} {int(v)}" for a, v in cambios.error_persistente.items())
        st.markdown(f'<p class="nota">Errores que siguen en ambas variantes: {persisten}.</p>',
                    unsafe_allow_html=True)

    with der:
        st.markdown('<p class="titulo-col">Cambio de F1 por clase con la guía</p>'
                    '<p class="nota">Puntos porcentuales, guiada menos original. Rosado: la guía empeoró '
                    'esa clase.</p>', unsafe_allow_html=True)
        delta = np.array([100 * (df.loc[f"{a}_guiada_desde_cero"].f1_clase - df.loc[f"{a}_original"].f1_clase)
                          for a in ["cbam", "self", "atencion"]])
        lim = max(abs(delta).max(), 1)
        fig = go.Figure(go.Heatmap(
            z=delta.T, x=["CBAM", "Self-Attention", "Cross-Attention"], y=M.CLASES_ES,
            zmin=-lim, zmax=lim, colorscale=[[0, "#F08AA6"], [0.5, "#242B3A"], [1, "#7CCF8A"]],
            text=[[f"{v:+.1f}".replace(".", ",") for v in fila] for fila in delta.T], texttemplate="%{text}",
            textfont=dict(size=13), showscale=False, xgap=3, ygap=3,
            hovertemplate="%{y}, %{x}: %{z:+.2f} pp<extra></extra>"))
        fig.update_layout(height=420, margin=dict(l=0, r=0, t=4, b=0),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          separators=",.", font=dict(family="Schibsted Grotesk, sans-serif", color="#C9CFDB"),
                          yaxis=dict(autorange="reversed"), xaxis=dict(side="top"))
        st.plotly_chart(fig, config={"displayModeBar": False}, key="delta_f1")

        st.markdown(
            '<p class="nota" style="font-size:.86rem;color:#B8BFCC">La guía usa pseudo-máscaras de célula, '
            'núcleo, citoplasma y contorno para empujar la atención hacia esas regiones. En la mesa se ve '
            'que lo logra: CBAM guiada se concentra en la célula mientras la original reparte su atención '
            'por el fondo. Pero esa concentración no se tradujo en mejor clasificación: las tres '
            'arquitecturas guiadas quedan por debajo de su versión original en test.</p>',
            unsafe_allow_html=True)


if ss.vista == "Subir imágenes":
    vista_subir()
elif ss.vista == "Mesa":
    vista_mesa()
elif ss.vista == "Espacio":
    vista_espacio()
else:
    vista_experimento()
