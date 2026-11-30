# v0.7 — versión de 8 páginas (30 nov 2026)

`v0.6/` queda intacta: es la versión con toda la teoría en el cuerpo. Esta carpeta es la versión corta.
Compilar: `latexmk -pdf main.tex`. Hoy: cuerpo de 6,4 páginas (límite 8), 30 con apéndices, sin referencias rotas.

## Cuerpo

| § | Título | Contenido | Enunciados |
|---|---|---|---|
| 1 | Introduction | Prosa, sin rótulos: contexto, fallo en Airbnb (fig. 1, pág. 2), explicación, propuesta, resultados | — |
| 2.1 | Setting | Modelo, notación y la tarea | — |
| 2.2 | Group Effects Fitted with the Check Loss | El efecto ajustado es un estadístico de orden; por qué dos arreglos no bastan | Lema 2.1 (Li y Osher), Cor. 2.2, Prop. 2.3 |
| 3.1 | A Family of Rules | La media posterior a todo nivel; qué piden los datos (fig. 2 y 3) | Teo. 3.1 (dualidad), Teo. 3.2 (extremos) |
| 3.2 | Training and Calibration | Familia, entrenamiento, backbone, calibración (alg. 1) | Def. 3.3, Teo. 3.4 (cobertura) |
| 4 | Experiments | Cinco párrafos: preguntas y datos, comparadores y métrica, ley k/(m+1), pérdida (tabla 2, fig. 4), ablación (tabla 3) | — |
| 5 | Related Work | Dos párrafos | — |
| 6 | Conclusion | Un párrafo, con las limitaciones | — |

Resumen: unas 100 palabras más la frase de resultados. Cuerpo: unas 3.700 palabras (v0.6: 9.200).

## Pasada de estilo (30 nov, última)

A pedido del autor, el cuerpo sigue la forma de los artículos de ejemplo de `Sheaf/Papers/`: introducción en prosa,
títulos de sección neutros, subsecciones numeradas solo donde cambia el tema y ningún `\paragraph` con rótulo. Los
experimentos abren con las tres preguntas que responden (¿aparece la ley de cobertura?, ¿predice mejor la familia?,
¿qué parte del método aporta?) y las contestan en ese orden.

- Salieron del cuerpo al apéndice: la desigualdad oráculo (corolario en C, etiqueta
  `thm:oracle`; el cuerpo la cita en una frase).
- Salieron del cuerpo sin reemplazo: el párrafo de simulación (queda la tabla en F), el conteo celda a celda y la
  comparación entre el modelo mixto y la regla de dos pasos (la cubre la definición de cada comparador).
- Archivos: `sec/5_discussion.tex` se partió en `sec/5_related.tex` y `sec/6_conclusion.tex`. La versión anterior de
  las cinco secciones está en `_antes_pasada_estilo/` (no se compila; se puede borrar).
- Los apéndices se citan como "Appendix X" (`\crefalias` tras `\appendix`). Se quitó de `references.bib` una nota
  que salía impresa en la lista de referencias y nombraba una versión anterior.
- Macros de `numbers.tex` que el cuerpo ya no usa (los scripts las siguen escribiendo): `\NumCells`, `\FamAhead`,
  `\FamOne`, `\EmbOne`, `\TebMean`, `\LevelGap*`, `\Sim*`, `\HeadGainLow/Mid`, `\BackGainLow/Mid/High`.

## Apéndices

A demostraciones de la sección 2 · B demostraciones de la familia · C demostraciones del método · D datos (fuentes,
preprocesamiento y la mejor regla con una observación) · E implementación · F resultados.
No hay tabla de notación ni apéndice de pesos: los quitó el usuario el 30 nov (los pesos siguen en `v0.6`, apéndice H,
y en el código como `FAMK_*`). Tampoco están la lista de contribuciones ni las preguntas de investigación.

## Apéndice de demostraciones (pasada del 30 nov, tarde)

Las demostraciones quedaron cortas: argumento más referencia para los pasos clásicos. De 27 a 12 páginas (A, B y C);
el PDF pasó de 54 a 40. Lo que solo está ya en `v0.6` (con demostración completa):

- concavidad estricta de la verosimilitud; derivadas y rango de la media posterior; caso τn entero;
- media EB en niveles extremos (parte (c) del teorema de la escala y su corolario); riesgo del predictor bloqueado;
- desarrollo de segundo orden del bloqueo (aquí basta O(σ), con una demostración nueva de cinco líneas);
- envolvente convexa de la familia con una observación (aquí es una observación sin demostración) y su tabla;
- corolario de cobertura dada la muestra de apoyo; lema de CVaR; coeficientes aleatorios;
- del apéndice de pesos: lema de derivadas, desigualdad oráculo, backbones aprendidos y pesos de kriging.

Referencias añadidas y verificadas en línea (revista, volumen, páginas): David y Nagaraja (2003), Saumard y Wellner
(2014), Shaked y Shanthikumar (2007), Brascamp y Lieb (1976), Koenker (2005), Angelopoulos y Bates (2023),
van der Vaart y Wellner (1996), Steinwart y Christmann (2011), Johnson, Kotz y Balakrishnan (1994), Yuan y Lin
(2006), Stein (1981).

## Apéndice F recortado (30 nov, noche)

Queda solo lo que respalda una afirmación del cuerpo: cobertura cruda a 0.95 y cobertura tras calibrar; pérdida por
tamaño hasta m = 10; reglas cerradas; las tres tablas por celda de las cajas negras; ablaciones y backbone;
simulación; tiempos. Fuera (siguen en `v0.6`): escalas e influencia, cobertura cruda a 0.05 y su figura, terciles
(y con ellos el lema de regret y cobertura condicional), cobertura con un solo desplazamiento, resumen de cajas
negras, las cinco tablas por dataset, la figura de pérdida por tamaño, las cuatro tablas exploratorias, la figura
de simulación y la cobertura por tamaño en simulación.

## Añadido el 30 nov, tras la pasada de estilo

- **Tabla 2**: filas de Aurora y de la regla t en el bloque de reglas cerradas, con ‡. En la corrida final esos dos
  métodos solo se evalúan en la etapa `real` (diez episodios por grupo), no en los episodios pareados de las cajas
  negras; `make_tables.py` los lee de las celdas `real` de `cells.json`. Hoy Aurora sale de la primera corrida
  (`real_main.md`, 28,4 % de media; la mejor de sus dos versiones) y la regla t no tiene corrida: huecos rojos. Los
  dos protocolos coinciden en los métodos que comparten (diferencia máxima 0,4 puntos; macro `\ProtoGap`).
  Para que queden pareados habría que añadir `AURORA`, `AURORA_KNN` y `TRULE` a `CLOSED` en
  `run_blackbox_v06.py` y quitar `TEB_V06_RULES=0`; no está probado.
- **Diagnósticos** (`scripts/episodes.py`, tabla `tab_diagnostics.tex` en el apéndice F, dos frases en la sección 4):
  cobertura de la familia en las categorías de tamaño natural (exactamente m + 1 filas) y cruces entre los tres
  niveles. Salen de los `.npz` por episodio, que guardan el residuo firmado. Semilla 0: desviación media 0,005
  (máxima 0,011) en Airbnb, Wages y Vehicles; cruces 0,5 % frente a 3,0 % de la red y 1,7 % de LightGBM.
  Con la corrida final los escribe `make_tables.py` (necesita `--data` con los `.npz` de datos).
- **Impact Statement** propio, en tono afirmativo: a quién sirve mal lo que hay, qué corrige el método y una sola
  frase de cautela (la garantía es marginal; auditar subgrupos).
- **Nombre del método: hockey-stick shrinkage (HSS)**, decidido por el autor. Se presenta en el resumen, en la
  introducción y al final de la sección 3.2; las tablas y figuras dicen HSS (y HSS-p, HSS-c, HSS-size, HSS-A, HSS-B,
  HSS-lin, HSS-T… en el apéndice). "The family" queda para el objeto matemático, también en la tabla 3, que separa
  la familia como cabeza del backbone. Las claves de los archivos de resultados no cambian (`FAM1_BB`, `FAM1`, …):
  solo cambian los rótulos en `make_tables.py`, `prov_figures.py`, `paperfigs.py`, `make_figures.py` y `episodes.py`.
- **Introducción**: las tres contribuciones quedan nombradas en la prosa (consecuencias de la fórmula de la mediana
  para predicción; estructura de la familia; el método).

## Figuras nuevas y lecturas (30 nov, noche)

- **Figura 1 rehecha** (`paperfigs.fig_band`, datos de `scripts/band_data.py` en `figdata/band_airbnb.json`): tres
  paneles en el espacio de los datos (residuo del segundo anuncio contra el del primero, con la banda entre los
  cuantiles ajustados 0,05 y 0,95 de un anfitrión visto una vez) para la moda posterior, la media posterior y HSS, y
  un cuarto con la cobertura por número de anuncios (GPBoost y HSS, de los experimentos). Dentro de la banda: 18 %,
  63 % y 89 % (nominal 90 %); son números finales, calculados aquí sobre residuos de un ajuste lineal agrupado, con
  el modelo mixto de solo intercepto. La versión de cuatro paneles de cobertura sigue en `paperfigs.fig_story`.
  Paleta elegida por el autor: gris y negro con azul para HSS (`palette="grey"`; las otras tres, en
  `figures/opciones_fig1/`). El panel derecho usa el mismo lenguaje que los otros tres (línea continua 0,95, discontinua 0,05, banda
  entre ambas) con la cobertura por número de anuncios; la banda de GPBoost va opaca sobre la de HSS para que los
  colores no se mezclen.
- **Figura 3**: se superpone en azul la regla que aprende HSS con una observación en cada dataset
  (`band_data.py --curves`, `figdata/oneshot_hss/`). Para redibujarla: `make_figures.fig_oneshot`.
- **Bandas del 90 %** (semilla 0): todas las calibradas contienen 0,90; la de HSS es 33 % más estrecha que la del
  predictor agrupado, frente a 25 % de la red. Frase en la sección 4 y columnas en `tab_diagnostics.tex`.
- **Lecturas** (PDF en `Sheaf/Papers/`): se citan Gibbs, Cherian y Candès (2025, corrección del sesgo de cobertura),
  Li e Ignatiadis (ICML 2025, encogimiento hacia predicciones) y Jana et al. (COLT 2023, Bayes empírico por ERM).
  Lee, Barber y Willett pasa a su versión publicada (ACM J. Data Sci., 2026): **verificar el nombre completo de la
  revista**, el PDF solo trae la abreviatura.

## Correcciones de precisión (30 nov, 21 h)

Tras contrastar el texto con las tablas de la primera corrida y con la documentación de lqmm y de Nava y Sigrist:
el estadístico de orden se atribuye a las modas posteriores y a GPBoost, no a las redes con embedding (su cobertura
cruda con una observación es 0,85 a 0,93, macro `\RawEmbOne`); la Tabla 2 dice "GPBoost, linear"; se cita la
calibración conformal que sugieren Nava y Sigrist; el predictor de lqmm se describe como el extremo lineal de la
familia; el corolario del oráculo lleva el error de optimización. Pendiente con corridas: comparador tipo lqmm,
GPBoost con árboles, más diseños y réplicas de simulación, intervalos pareados en la Tabla 2.

## Números

- **Finales**: tabla de datasets, figura 3 y tabla de formas (curvas de una observación, calculadas aquí sobre los
  cinco datasets, `figdata/oneshot/`), cobertura cruda de GPBoost y de la moda exacta (primera corrida, tres
  asignaciones).
- **Provisionales (naranja)**: precisión de la familia (una asignación, `repo/results/diag`), filas de GPBoost y
  CatBoost de la tabla 2 (primera corrida), curva azul de la figura 1 y simulación (familia de la primera corrida).

## Regenerar

```
python scripts/prov_figures.py --numbers        # figuras y tabla provisionales, y los números del texto
python scripts/make_tables.py --data ../repo/data --oneshot figdata/oneshot
# con la corrida final (agregar antes con: experiments/aggregate_v06.py --ref FAM1_BB)
python scripts/make_tables.py  --results RUTA/results --data ../repo/data --oneshot figdata/oneshot
python scripts/make_figures.py --results RUTA/results --oneshot figdata/oneshot
```

Con la corrida final, `make_tables.py` escribe `tables/tab_main8.tex` y `tables/numbers_auto.tex` (que pisa los
números provisionales de `numbers.tex`) y `make_figures.py` escribe `fig1_coverage.pdf` y `fig_bars.pdf`. En los
resultados el método del paper es `FAM1_BB`.

## Cambios del 30 nov, última pasada

- Tabla 3 nueva (`tables/tab_headbackbone.tex`): dos backbones cruzados con dos cabezas, por nivel, con columna de
  colas. Es exacta: en cada fila la cabeza o el backbone es el mismo en todos los folds. La tabla 2 volvió a ser solo
  competidores frente al método. El párrafo "Head and backbone" lee sus números de la tabla 3.
- Figura 1: cuatro paneles que cuentan la historia (`paperfigs.fig_story`): GPBoost, moda exacta y media exacta
  en negro, una regla punteada, y la familia entrenada en azul. Sin rótulos de grupo. Es una `figure*` normal, al
  tope de la página 2. El autor pidió este diseño tras descartar dos versiones de una columna.
- Pesos: siguen fuera. Análisis pareado con una semilla: +1,1 puntos de media, mejor en 26 de 57 celdas y peor en 5;
  la decisión final espera a las tres semillas.

## Pendiente (al 30 nov, noche)

Esperando datos:
- Corrida de tres semillas: llena la tabla 2, las dos figuras provisionales, los números del texto y el apéndice F.
  Agregar con `aggregate_v06.py --ref FAM1_BB`.
- Simulación con la familia de esta versión (`run_sim_v06.py` no se ha corrido).

Decisiones del autor:
- Un backbone fijo (árboles al nivel tau) o selección entre cinco: la pérdida es casi la misma (33,0 frente a 33,1).
- TabPFN/TabICL: correrlo donde quepa o justificar su ausencia en limitaciones.
- Subir Aurora y la regla t a la tabla principal; cobertura según tamaño real del grupo; cruces de cuantiles.
- Datasets reservados (imdb, news, spotify): opcionales desde que salieron los pesos.
- Qué hacer con la página y media libre del cuerpo (sugerencia: reservarla para el modelo tabular preentrenado y
  lo que añada la corrida final).

Del manuscrito:
- Apéndice E recortado (30 nov): ahora abre con el protocolo de evaluación, que el cuerpo remitía ahí y no estaba
  escrito. Las versiones de librerías son las del registro de la primera corrida (provisional). Salieron dos notas:
  el embedding con cabeza lineal (no está en el código) y el modelo tabular preentrenado (decisión pendiente, arriba).
- Apéndice D: versión y licencia de vehículos, términos de Rossmann, cómo se eligieron los cinco datasets.
- Hardware: i5-12450H y RTX 3050 de 4 GB (ASUS TUF F15), ya en el pie de la tabla de tiempos; faltan la RAM, si las
  redes usaron la GPU y los tiempos. Estilo oficial de ICML 2027 cuando salga.
- Nadie más ha leído las demostraciones; las dos reescritas (bloqueo, extensión de la mediana) van primero.
