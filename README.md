# Mesa de células

Interfaz del proyecto final de Deep Learning del Grupo 12: clasificación de ocho tipos de
células de sangre periférica con una CNN de referencia y tres mecanismos de atención (CBAM,
Self-Attention y Cross-Attention multiescala), cada uno entrenado con y sin guía morfológica.

## Vistas

**Subir imágenes.** Se cargan imágenes propias (una célula por imagen, JPG, PNG, BMP o TIFF) y el
botón «Procesar imágenes» las pasa por los siete modelos. Al terminar, la app abre la Mesa con ese
lote y el conteo por clase.

**Mesa.** Se elige un lote (80 imágenes de demostración, las 2.562 de test o las imágenes procesadas).
A la izquierda está el conteo por clase (consenso de los siete modelos y etiqueta real cuando
existe) y el recuento de cada modelo. En el centro, la célula con el mapa de atención de la arquitectura elegida; el
corte deslizable compara la variante original con la guiada. A la derecha, la distribución de
probabilidad que asigna cada uno de los siete modelos.

**Experimento.** Accuracy y F1 macro en test, efecto de la guía en el F1 macro con su intervalo de
confianza del 95 %, errores corregidos y nuevos al agregar la guía, cambio de F1 por clase y
concentración de la atención en núcleo, citoplasma, contorno y célula.

## Mapas

| Arquitectura | Mapa mostrado |
| --- | --- |
| CNN | Grad-CAM sobre el tercer bloque convolucional (45 × 45) |
| CBAM | Mapa espacial del módulo (45 × 45) |
| Self-Attention | Atención recibida por posición, por cabeza (45 × 45) |
| Cross-Attention | Atención recibida en el mapa fino, por cabeza (90 × 90) |

La atención recibida es el promedio, sobre todas las consultas, del peso que llega a cada
posición. Es la misma cantidad que se supervisó en las variantes guiadas, donde las cabezas 1,
2 y 3 se dirigieron a núcleo, citoplasma y contorno.

## Archivos

- `modelos.py`: arquitecturas idénticas a las del notebook de entrenamiento y preprocesamiento
  (360 × 360, bilineal, normalización con media y desviación del entrenamiento).
- `atencion.py`: extracción y superposición de mapas.
- `pesos/`: los siete `state_dict` entrenados.
- `datos/test.npz`: probabilidades de los siete modelos para el test, calculadas con
  `herramientas/precalcular.py` y `herramientas/empaquetar.py`, y las predicciones de la corrida.
- `datos/efecto_guia_f1.csv`, `datos/atencion_validacion.csv`: tablas de la corrida final.
- `datos/imagenes/`: las 2.562 imágenes de test.

Los pesos son los de la corrida final del notebook V6 (`completo_b85e22e4a007`). Las predicciones
recalculadas en CPU coinciden con las de la corrida en todas menos 6 de las 17.934 (siete modelos
por 2.562 imágenes), por la precisión mixta usada en GPU.

## Ejecutar en local

Requiere Python 3.10 a 3.12. En Windows basta con doble clic en `correr_windows.bat`; en Mac o
Linux, `./correr_mac_linux.sh`. La primera vez instala todo (unos 5 minutos); después abre la app
en el navegador en `http://localhost:8501`. A mano:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run app.py
```

## Datos

Imágenes del dataset PBC (Acevedo et al., 2020, *Data in Brief* 30, 105474), publicado con
licencia CC BY 4.0. Tipografía Schibsted Grotesk, licencia SIL Open Font.
