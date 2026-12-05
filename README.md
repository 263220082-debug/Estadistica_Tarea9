# Preferencias por energia residencial sustentable

Proyecto de la **Actividad 9 de Estadistica Aplicada** de la Maestria en Inteligencia Artificial. Aplica un analisis conjoint de eleccion a un escenario ficticio de planes de energia residencial.

> **Importante:** el dataset es sintetico y se genera localmente con una semilla fija. No contiene respuestas de personas reales y no se descargo de Kaggle. Los resultados sirven para demostrar el metodo, no para describir preferencias del mercado.

## Contenido

| Archivo | Descripcion |
|---|---|
| [`analisis_conjoint_energia.py`](analisis_conjoint_energia.py) | Genera los datos, estima el modelo, crea las graficas y produce el informe DOCX. |
| [`dataset_sintetico_conjoint_energia.csv`](dataset_sintetico_conjoint_energia.csv) | Dataset de alternativas y elecciones sinteticas. |
| [`Actividad_9_Estadistica_Aplicada_Informe.docx`](Actividad_9_Estadistica_Aplicada_Informe.docx) | Informe entregable con metodologia, resultados, tablas y graficas. |
| [`figuras_conjoint/`](figuras_conjoint/) | Graficas PNG generadas por el script. |
| [`TAREA-09-ESTADISTICA-APLICADA-SEP-DIC-2025.docx`](TAREA-09-ESTADISTICA-APLICADA-SEP-DIC-2025.docx) | Enunciado original de la actividad. |

## Escenario y dataset

La empresa ficticia **Brisa Solar** ofrece planes mensuales que varian por:

- Precio: $149, $249 o $349 MXN.
- Origen de energia: red verde o solar.
- Funciones de la app: sin app, monitoreo basico o analitica avanzada.
- Instalacion: autoinstalacion o incluida.

Se simulan 240 respondentes, 8 tareas de eleccion por respondente y 4 alternativas por tarea (tres planes y la opcion de no contratar): **1,920 tareas y 7,680 filas**. La variable `chosen` indica la alternativa elegida. La semilla de aleatoriedad es `20261205`.

## Requisitos

- Python 3.10 o posterior.
- Paquetes: `numpy`, `pandas`, `scipy`, `matplotlib` y `python-docx`.

Instala los paquetes con:

```bash
python -m pip install numpy pandas scipy matplotlib python-docx
```

## Reproducir

Desde la carpeta del proyecto, ejecuta:

```bash
python analisis_conjoint_energia.py
```

El script crea o actualiza el CSV, el informe DOCX y las figuras en `figuras_conjoint/`. No necesita conexion a internet ni descarga datos externos.

## Metodo

Se estima un modelo **logit condicional** para elecciones discretas. La utilidad de cada alternativa incluye el precio mensual (escalado por $100 MXN), energia solar, nivel de app, instalacion incluida y la opcion de no contratar. Los errores estandar se calculan agrupados por respondente, ya que cada persona contesta varias tareas.

La disposicion a pagar (DAP) por cada mejora se calcula como el cociente entre su coeficiente y el coeficiente del precio. Es una interpretacion del escenario simulado, no una recomendacion de precio para un producto real.

## Resultados de la simulacion

| Atributo | Coeficiente estimado | DAP mensual estimada |
|---|---:|---:|
| Precio (por cada $100 MXN) | -0.622 | — |
| Energia solar | 0.813 | $131 MXN |
| App con monitoreo basico | 0.316 | $51 MXN |
| App con analitica avanzada | 0.590 | $95 MXN |
| Instalacion incluida | 0.443 | $71 MXN |
| No contratar | -0.156 | — |

La DAP expresa el intercambio estimado frente al nivel de referencia correspondiente, manteniendo constantes los demas atributos. Los resultados proceden de datos simulados cuyos parametros de utilidad se fijaron al generar las elecciones.

## Figuras

### Coeficientes estimados

![Preferencias estimadas por atributo, con intervalos de confianza](figuras_conjoint/figura_1_coeficientes.png)

### Disposicion a pagar

![Disposicion a pagar mensual estimada, con intervalos de confianza](figuras_conjoint/figura_2_disposicion_pagar.png)

### Sensibilidad al precio

![Probabilidad condicional de elegir el plan objetivo a distintos precios](figuras_conjoint/figura_3_sensibilidad_precio.png)

La sensibilidad al precio corresponde a un escenario especifico con competidores fijos y opcion de no contratar; no representa cuota de mercado.

## Limitaciones

- Los parametros de utilidad son establecidos por el generador; no son estimaciones de una encuesta real.
- El modelo base representa preferencias promedio y no modela segmentos o heterogeneidad individual.
- Las probabilidades y la DAP dependen del diseno sintetico y de los competidores definidos en el script.
- Para conclusiones de mercado harian falta datos reales, un diseno experimental adecuado y validacion frente a decisiones observadas.
