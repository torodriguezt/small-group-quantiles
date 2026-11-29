# Hoja de ruta hacia v0.5 (ICML 2027)

Escrita el 29 de noviembre de 2026. Fechas de ICML según icml.cc ese día: resumen el 14 de enero, paper el 22 de enero de 2027 (confírmalas cuando salga el call). Quedan 54 días.

Todo lo que se afirma aquí sale de los scripts de `prototypes/codigo/` y está en `prototypes/resultados/`. Al final hay una lista de lo que **no** está verificado.

## 1. Qué cambió respecto a la revisión de ayer

Ayer concluí que TEB perdía contra el BLUP y contra el método de dos pasos cuando todos usan la misma capa de calibración. Eso es cierto **en la simulación del paper**, cuyos diseños son casi todos de desplazamiento puro de localización. **En datos reales el resultado se invierte**:

- El BLUP calibrado es el más débil en Airbnb y en vehículos, y empata con TEB en el último lugar en Rossmann.
- El de dos pasos empata o pierde contra la familia ALD entrenada (sección 2, R6).
- El TEB de v0.4 es irregular: gana en Airbnb y en vehículos al nivel 0.95, y falla en Rossmann y en vehículos al nivel 0.05.

Ningún extremo acierta siempre. La conclusión es que el paper debe tratar de **una familia que contiene ambos extremos y de cómo elegir dentro de ella**, no de "TEB contra BLUP".

Mi primera corrida con datos reales daba ventaja al BLUP por un error mío: usé como parte fija una regresión cuantílica agrupada en lugar del ajuste EB del paper. Con la parte fija correcta, TEB mejora entre 3 y 6 puntos en ese conjunto de datos.

## 2. Resultados encontrados

### R1. Teorema nuevo: dos extremos de una misma familia

La media posterior ALD–gaussiana `M(r; σ, s²)` no es solo "un estadístico de orden suavizado". Según sus hiperparámetros recorre todo el espectro:

- **σ → 0:** el estadístico de orden `r_(⌈τn⌉)` (ya estaba, Prop A.9).
- **s → ∞ con κ = s/σ fijo:** `M = s·m_n(κ) + λ_n(κ)·r̄ + O(1/s)`, es decir, la **media encogida** del grupo. El peso es `λ_n(κ) = 1 − Var(T) = nκ·Cov(T, 1{T>0})`, con `T` de densidad proporcional a `exp{−nκ ρ_τ(−t)} φ(t)`, y recorre todo (0, 1).
- **En medio:** reglas con forma de palo de hockey.

Consecuencia: el predictor del modelo mixto gaussiano (BLUP más offset) está en la clausura de la familia, para cualquier τ y cualquier tamaño.

Enunciado y prueba completos: [teorema_dos_extremos.tex](teorema_dos_extremos.tex) (PDF al lado). Comprobaciones numéricas:
- Con s = 300, la regresión de `M` sobre `Σr_i` tiene R² > 0.999999 y la pendiente coincide con `λ_n(κ)` a tres decimales en siete configuraciones.
- En el modelo mixto gaussiano, optimizando los hiperparámetros la familia reproduce el riesgo de Bayes (diferencia menor al 1%) para τ = 0.5 con m ≤ 10 y τ = 0.9 con m ≤ 5.

### R2. Lema de rango (asimetría)

Para cualquier dato, `−n(1−τ)h < M < nτh` con `h = s²/σ`, y la moda cae en el intervalo cerrado. Lo mismo vale para un embedding aditivo entrenado con pinball y weight decay λ: `−n(1−τ)/λ ≤ u_g ≤ nτ/λ`. En τ = 0.95 una categoría puede subir 19 veces más de lo que puede bajar.

En las escalas ajustadas, un grupo con una observación puede bajar como mucho 1.26 desviaciones del efecto aleatorio en el proxy de Airbnb (0.63 con temperatura 2) y 0.19 en la simulación con la temperatura de TEB.

### R3. Concentración de la influencia

En las escalas EB y τ = 0.95, el residuo máximo recibe el 96%, 94% y 88% de la influencia total `Σ ∂M/∂r_i` para n = 3, 5 y 10. Con temperatura 4 sigue recibiendo 87%, 81% y 68%.

### R4. Lo que la recalibración sola no arregla

En el modelo mixto gaussiano, el mejor estadístico de orden con su mejor offset tiene entre 70% y 90% más exceso de riesgo que la regla de Bayes. Recalibrar a GPBoost por tamaño corrige la cobertura, no la eficiencia.

### R5. Hecho empírico: la regla óptima con una observación es un palo de hockey

Con miles de grupos se puede estimar directamente la curva `Q_τ(r₂ | r₁)` entre dos residuos del mismo grupo. En los tres conjuntos de datos:

- **Cuantil alto:** pendiente pequeña (entre 0 y 0.4) para `r₁` bajo y entre 0.8 y 0.9 para `r₁` alto.
- **Cuantil bajo:** la imagen especular.
- **Mediana:** aproximadamente lineal.

| Datos | τ | Pendiente bajo la mediana de r₁ | Pendiente sobre la mediana | Recta (% vs. agrupado) | Palo de hockey de pendiente 1 |
|---|---|---|---|---|---|
| Vehículos | 0.95 | −0.03 | 0.80 | −15.6 | −23.9 |
| Airbnb (proxy) | 0.95 | 0.32 | 0.93 | −30.7 | −32.0 |
| Rossmann | 0.95 | 0.38 | 0.84 | −27.9 | −28.4 |
| Vehículos | 0.05 | 0.53 | 0.24 | −6.6 | −5.5 |
| Airbnb (proxy) | 0.05 | 0.69 | 0.23 | −16.6 | −16.5 |
| Rossmann | 0.05 | 0.79 | 0.63 | −24.3 | −22.5 |

Además la dispersión predictiva `Q95 − Q05` tiene forma de U en `r₁`: los grupos difieren en escala, no solo en localización. Por eso una recta (BLUP) no basta, y por eso la forma de la moda posterior (identidad recortada) resulta razonable en datos reales. Salidas: `prototypes/resultados/datos_reales/oneshot_*.txt`.

### R6. Método candidato: entrenar la familia por tamaño

En lugar de fijar `s²` en el valor EB y mover una sola temperatura, se eligen los tres hiperparámetros `(b, s, κ)` de la regla centrada

    g(r) = b + M(r − b; s/κ, s²) − M(0; s/κ, s²)

por clase de tamaño, minimizando la pérdida pinball leave-one-out en los otros folds. Después se calibra un offset conformal por tamaño, como en v0.4.

**Simulación del paper** (exceso de pinball ×100, media de 2 réplicas, misma capa de calibración para todos):

| Diseño | τ | TEB v0.4 | BLUP | Dos pasos | Familia entrenada |
|---|---|---|---|---|---|
| normal | 0.10 | 2.75 | 2.10 | 2.10 | 2.11 |
| normal | 0.95 | 1.87 | 1.28 | 1.28 | 1.29 |
| t3 | 0.10 | 2.74 | 2.18 | 2.19 | 2.01 |
| t3 | 0.95 | 1.59 | 1.40 | 1.39 | 1.17 |
| skewed_het | 0.10 | 3.59 | 5.56 | 4.99 | 3.59 |
| skewed_het | 0.95 | 1.60 | 1.65 | 1.02 | 1.13 |
| group_scale | 0.10 | 4.14 | 5.61 | 5.62 | 4.13 |
| group_scale | 0.95 | 3.42 | 4.53 | 4.53 | 3.40 |

La familia entrenada nunca queda más de 1% por detrás del mejor entre TEB y BLUP, y les gana a ambos con colas pesadas. Contra el de dos pasos, la única diferencia apreciable en contra es `skewed_het` a 0.95 (12%). En la simulación solo se usó el canal A (ver abajo).

**Datos reales** (tarea "m-shot": predecir una fila de un grupo a partir de otras m; pérdida pinball relativa al predictor sin información de grupo, en %; todos los métodos con offset conformal por tamaño):

| Datos | τ | m | Grupos | Est. de orden | BLUP | Dos pasos | TEB v0.4 | Familia entrenada |
|---|---|---|---|---|---|---|---|---|
| Airbnb (proxy) | 0.05 | 1 | 2367 | +15.1 | −6.1 | −16.8 | **−19.4** | −19.2 |
| Airbnb (proxy) | 0.05 | 5 | 421 | −32.0 | −23.7 | −31.0 | −35.6 | **−36.6** |
| Airbnb (proxy) | 0.5 | 1 | 2367 | −33.7 | −35.7 | −35.8 | −35.9 | **−36.5** |
| Airbnb (proxy) | 0.5 | 5 | 421 | −49.4 | −49.5 | −49.7 | −50.7 | **−50.9** |
| Airbnb (proxy) | 0.95 | 1 | 2367 | −31.5 | −31.8 | −32.3 | −31.6 | **−32.6** |
| Airbnb (proxy) | 0.95 | 5 | 421 | −53.1 | −49.1 | −48.8 | −53.1 | **−53.4** |
| Vehículos | 0.05 | 1 | 8217 | +8.4 | −0.2 | **−7.6** | −4.1 | −7.4 |
| Vehículos | 0.05 | 5 | 3164 | 0.0 | −1.4 | −8.0 | −3.2 | **−8.1** |
| Vehículos | 0.5 | 1 | 8217 | −14.3 | −15.0 | −15.8 | −19.7 | **−22.7** |
| Vehículos | 0.5 | 5 | 3164 | −21.0 | −19.7 | −20.2 | −22.7 | **−23.3** |
| Vehículos | 0.95 | 1 | 8217 | +37.4 | −3.7 | −14.5 | −19.6 | **−21.6** |
| Vehículos | 0.95 | 5 | 3164 | −21.6 | −11.9 | −20.5 | **−25.5** | −25.3 |
| Rossmann | 0.05 | 1 | 1115 | −9.4 | −20.4 | −25.3 | −20.2 | **−25.4** |
| Rossmann | 0.05 | 5 | 1115 | −40.3 | −34.5 | −41.6 | −39.2 | **−42.4** |
| Rossmann | 0.5 | 1 | 1115 | −27.7 | −32.0 | −31.9 | −21.1 | **−32.7** |
| Rossmann | 0.5 | 5 | 1115 | −43.3 | −43.8 | −43.9 | −43.4 | **−44.5** |
| Rossmann | 0.95 | 1 | 1115 | −6.1 | −25.4 | −28.7 | −25.8 | **−31.3** |
| Rossmann | 0.95 | 5 | 1115 | −42.0 | −38.6 | −42.4 | −40.7 | **−44.8** |

Tabla completa (45 celdas, 9 métodos, m = 1, 2, 3, 5, 10): `prototypes/resultados/datos_reales/TABLA_FINAL.txt`. Resumen sobre las 42 celdas con al menos 200 grupos:

| Método | Pérdida media vs. agrupado | Celdas a menos de 1 punto del mejor |
|---|---|---|
| Familia entrenada (con selección de canal) | −31.8% | 42 de 42 |
| TEB v0.4 | −29.7% | 19 de 42 |
| Dos pasos | −29.5% | 18 de 42 |
| Moda con temperatura ajustada | −28.4% | 6 de 42 |
| BLUP | −25.6% | 8 de 42 |
| Estadístico de orden | −24.1% | 3 de 42 |

"Selección de canal" significa lo siguiente. La familia se entrena con dos juegos de residuos y, por tamaño, se usa el que tenga menor pérdida leave-one-out en los otros folds:
- **Canal A:** residuos del ajuste EB al nivel τ (el del paper).
- **Canal B:** el soporte se resume con residuos "libres de nivel" (modelo mixto gaussiano) y la consulta se puntúa con la parte fija de la regresión cuantílica de dos pasos.

Los datos eligen distinto según el caso: en vehículos a 0.05 casi siempre B; en vehículos a 0.5 siempre A; en Rossmann a 0.05 y 0.95, B para tamaños pequeños y A para grandes. Sin selección, el canal A queda a menos de 1 punto del mejor en 35 de 42 celdas y el B en 31.

### R7. Cobertura m-shot sin el supuesto de tamaño

Si la tarea se define como "predecir una observación más de un grupo a partir de m de las suyas", el teorema de cobertura vale solo con grupos i.i.d. y observaciones intercambiables dentro del grupo. Calibración y prueba salen de la misma población (grupos con al menos m+1 observaciones). El supuesto de tamaño no informativo solo hace falta para trasladar la garantía al split estático. Enunciado y prueba: Proposición 5 de la nota.

En la corrida real, la cobertura por tamaño de la familia entrenada se desvía del nivel nominal 0.012 como máximo y 0.002 en promedio (42 celdas).

### R8. Calibrado por tamaño no implica calibrado dado el soporte

Cobertura con una observación, por tercil de la media del soporte (bajo / medio / alto), nivel 0.95:

| Datos | Est. de orden | BLUP | TEB v0.4 | Familia entrenada |
|---|---|---|---|---|
| Vehículos | 0.86 / 0.99 / 1.00 | 0.93 / 0.98 / 0.94 | 0.94 / 0.96 / 0.96 | 0.95 / 0.96 / 0.95 |
| Rossmann | 0.88 / 0.98 / 0.99 | 0.93 / 0.96 / 0.96 | 0.98 / 0.96 / 0.91 | 0.95 / 0.95 / 0.96 |
| Airbnb (proxy) | 0.92 / 0.96 / 0.97 | 0.95 / 0.96 / 0.95 | 0.95 / 0.95 / 0.94 | 0.94 / 0.95 / 0.96 |

Es un diagnóstico barato que distingue la forma correcta de la regla, más allá de la cobertura por tamaño.

## 3. El paper que sale de aquí

**Mensaje.** Los efectos de grupo aprendidos con la check loss (efectos aleatorios cuantílicos, aproximaciones de Laplace, embeddings con pinball) predicen un único estadístico de orden, descalibrado según el tamaño. La misma familia posterior contiene, en el otro extremo, la media encogida del modelo mixto. Los datos reales piden reglas intermedias (palo de hockey) y ningún extremo sirve siempre. Entrenar los tres hiperparámetros de la familia por tamaño, con la pérdida que importa, y calibrar un offset por tamaño da un predictor con cobertura garantizada que no pierde contra ninguno de los dos extremos.

**Contribuciones.**
1. Diagnóstico exacto: moda = estadístico de orden con cobertura k/(n+1); lema de rango; concentración de la influencia (R2, R3, y lo que ya tenía v0.4).
2. Teorema de los dos extremos (R1) y qué no arregla la recalibración (R4).
3. Hecho empírico del palo de hockey en datos reales (R5).
4. Método: familia entrenada por tamaño más offsets conformales, con cobertura m-shot en muestra finita (R7) y una desigualdad oráculo frente al BLUP calibrado, al estadístico de orden calibrado y al TEB de v0.4.
5. Evaluación m-shot en varios conjuntos de datos (R6, R8).

**Qué sale del texto principal.** §3.4 (la sustituye R4), el Teorema 4.4 informal (lo sustituye la desigualdad oráculo), los coeficientes aleatorios (apéndice A.8) y el teorema de la parte fija aprendida (queda en una observación). El Teorema 3.6 se reduce a "dónde cae la verosimilitud marginal dentro de la familia".

**Trabajo previo que hay que citar y separar.**
- Ignatiadis, Saha, Sun y Muralidharan (JASA 2023, "Aurora", arXiv:1911.05970). Es el antecedente más cercano del método; lo leí completo el 29 de noviembre (ver "Diferencias con Aurora" abajo).
- Bersson y Hoff (2024, conformal "FAB" para áreas pequeñas, arXiv:2204.08122): cobertura por grupo tomando prestada información. Con garantía por grupo, un método conformal necesita n ≥ τ/(1−τ) observaciones del grupo para dar una cota finita (19 al nivel 0.95). Eso justifica que el objetivo alcanzable con n = 1–3 sea la cobertura por tamaño.
- Bai et al. (2021, arXiv:2106.05515): sesgo de subcobertura de la regresión cuantílica, de orden d/n. La ley k/(n+1) es la versión exacta por grupo.
- Fisch et al. (ICML 2021), Nava y Sigrist (2026), ya anotados ayer.

### Diferencias con Aurora (leído el paper completo)

**Qué hace Aurora.** N unidades con el mismo número K de réplicas. Para estimar la media μ_i de cada unidad con error cuadrático pequeño, retiene una réplica, la regresa sobre los estadísticos de orden de las otras K−1 a través de las unidades (con k vecinos o regresión lineal) y promedia sobre la réplica retenida. Prueba que la versión de k vecinos alcanza el riesgo de Bayes con K−1 réplicas, y que la lineal iguala al mejor estimador lineal en estadísticos de orden (media, mediana, media recortada, con encogimiento). Su Figura 3 muestra que los pesos aprendidos se adaptan al ruido: iguales con ruido normal, concentrados en la mediana con Laplace, en mínimo y máximo con uniforme.

**Qué coincide con lo nuestro.**
- El principio de entrenamiento: retener una fila y aprender entre grupos a predecirla desde las otras. No es nuestro, y es anterior a Aurora (Johns 1957 y 1986, Krutchkoff 1967, Coey y Cunningham 2019).
- La idea de que los datos decidan qué estadísticos de orden importan. Nuestro teorema de los dos extremos es la versión paramétrica.

**Qué es distinto.**

| | Aurora | Lo nuestro |
|---|---|---|
| Objetivo | Estimar un parámetro (la media) con pérdida cuadrática | Predecir un cuantil de una observación nueva con pinball |
| Régimen | K igual para todos; teoría y experimentos con K de 4 a 100 | Tamaños desiguales, m = 1–3, con covariables |
| Clase de reglas | No paramétrica, o lineal en los estadísticos de orden | Familia cerrada de 3 parámetros (más la rama lineal) |
| Garantía | Regret asintótico en N | Cobertura por tamaño en muestra finita |
| Diagnóstico de los modelos mixtos cuantílicos | No aplica | k/(n+1), lema de rango, dos extremos |

Dos puntos finos. Con m = 1, "lineal en los estadísticos de orden" es una recta, justo la forma que los datos reales rechazan (en vehículos a 0.95: recta −15.6%, palo de hockey −23.9%); la versión de k vecinos sí podría aprenderlo. Y en sus extensiones mencionan objetivos de la forma E[h(Z)] (por ejemplo la varianza) y covariables, pero no cuantiles, predicción ni cobertura.

**Consecuencia para el paper.** El método, visto solo, es "Aurora con pinball, una familia paramétrica y calibración conformal". No se puede vender el principio de entrenamiento como aporte. Los dos baselines tipo Aurora (`AURORA` lineal y `AURORA_KNN`) ya están en el código de la raíz del repositorio (`teb/`, `experiments/`). Si `AURORA_KNN` empata con la familia, el aporte del método se reduce a "versión paramétrica, interpretable y con garantía", y el paper se sostiene en el análisis.

## 4. Plan por semanas

| Semana | Fechas | Objetivo | Entregable |
|---|---|---|---|
| 1 | 30 nov – 6 dic | Fijar el método y el protocolo | Familia entrenada dentro del paquete `teb/` con tests; arnés m-shot; las tablas de R6 reproducidas con 3 semillas de folds |
| 2 | 7 – 13 dic | Baselines que pedirá un revisor | GPBoost cuantílico (Fisher–Laplace y TKC), red con embeddings y pinball, LightGBM o CatBoost; todos con offsets por tamaño |
| 3 | 14 – 20 dic | Datos | Al menos 6 conjuntos de datos; rejilla completa. **Punto de control el 20 de diciembre** |
| 4 | 21 – 27 dic | Teoría y simulación | Dos extremos (revisado por ti), desigualdad oráculo, cobertura m-shot; simulación con 10 réplicas y dos diseños nuevos |
| 5 | 28 dic – 3 ene | Figuras, tablas, ablaciones | Primer borrador completo de 8 páginas |
| 6 | 4 – 10 ene | Revisión interna | Otra pasada mía como revisor estricto; trabajo relacionado |
| 7 | 11 – 22 ene | Cierre | Resumen el 14; pulido, apéndice y código hasta el 22 |

### Semana 1 en detalle (lo que decide si el método queda limpio)

1. **Un canal o dos.** Probar si un solo canal alcanza a la selección: por ejemplo, el canal B con la parte fija refinada, o entrenar la parte fija junto con la regla. Si no, se queda la selección por leave-one-out, que es legítima para la garantía porque se decide con los otros folds.
2. **Incluir el extremo lineal exacto.** Parametrizar con α = 1/s en [0, α_max] y definir la regla en α = 0 como `b + λ_m(κ)·media(r − b)`. Así el conjunto de parámetros es compacto y contiene al BLUP.
3. **Optimización robusta.** Hoy uso una rejilla de 35 puntos más Nelder–Mead desde tres arranques; a veces termina en el borde. Cambiar por rejilla fina en (α, κ) con `b` perfilado.
4. **Clases de tamaño y tamaños grandes.** Hoy: 1, 2, 3, 4–5, 6–10, 11+. La regla debe llevar su propio intercepto entrenado (si no, el offset común entre clases descalibra; me pasó).
5. **Semillas.** Repetir todo con 3 asignaciones de folds y reportar intervalos por bootstrap de grupos.

### Baselines en el protocolo m-shot

Un método de caja negra necesita ver las filas de soporte de los grupos de prueba, así que se reajusta incluyéndolas (un ajuste por fold y repetición). Cada baseline se reporta crudo, con un shift global y con offsets por tamaño. Añadir también una regresión cuantílica sobre estadísticos de orden al estilo Aurora, para adelantarse a la objeción "esto es Aurora con pinball".

### Datos

- Ya probados: `vehicles.csv` (20 594 modelos, 60% con una sola fila), Rossmann (1 115 tiendas, pocas observaciones simuladas por submuestreo), proxy de Airbnb.
- Por añadir: tu Airbnb original en lugar del proxy, Wages y AUimport (ya en tu Tabla 1) y dos más con muchos grupos pequeños. Los tres primeros son los `.csv.gz` del repositorio de Sigrist (2023, arXiv:2307.02071), que es la cita correcta del benchmark; ya están en `raw/` y coinciden con la Tabla 1. En `airbnb.csv.gz` la columna `price` ya es el logaritmo del precio.
- Dejar fuera de la tabla principal Labor y Orthodont.

### Simulación

Mantener los cuatro diseños con 10 réplicas y añadir dos: tamaño informativo (ya vi que con efecto fuerte la cobertura de los grupos de una observación cae a 0.91) y un diseño de localización y escala que reproduzca el palo de hockey.

## 5. Punto de control del 20 de diciembre

Seguir hacia ICML si, en al menos 5 conjuntos de datos reales:
1. la familia entrenada queda a menos de 1 punto del mejor método en al menos el 85% de las celdas;
2. le gana por 2 puntos o más al mejor entre BLUP, dos pasos y GPBoost con offsets por tamaño en al menos el 40% de las celdas;
3. la cobertura por tamaño se mantiene a ±0.01 del nivel.

Si no se cumple, el material alcanza para un paper de diagnóstico (R1–R5 más la capa de calibración) en TMLR o UAI.

## 6. Riesgos

1. **Novedad frente a Aurora.** Mitigación: baseline explícito y énfasis en el teorema de los dos extremos, que Aurora no tiene.
2. **Complejidad del método** (dos canales más selección). Mitigación: semana 1.
3. **Un GBDT con estadísticas del objetivo puede empatar.** Entonces el mensaje pasa a ser teoría más calibración, y el punto de control lo detecta.
4. **Tiempo.** Baselines y datos son el cuello de botella; si falta tiempo, recortar a GPBoost y una red.

## 7. Lo que no está verificado

- La familia entrenada es un prototipo: una sola asignación de folds en datos reales (V = 4, 10 repeticiones de episodios; 5 en Rossmann) y 2 réplicas en simulación.
- Los valores z de las tablas son pareados por grupo e ignoran la aleatoriedad del ajuste.
- BLUP, dos pasos, moda y estadístico de orden son implementaciones mías. Faltan GPBoost, redes y GBDT.
- Airbnb es el proxy público de Nueva York, no tus datos.
- La selección de canal no se probó en la simulación.
- La prueba del teorema está escrita y comprobada numéricamente, pero nadie más la ha leído.
- La limpieza de `vehicles.csv` (filtros de precio, año y kilometraje; grupo = fabricante + modelo) es una primera versión.
- La desigualdad oráculo está por escribir.

## 8. Cómo reproducir

Desde la raíz del repositorio, con un Python que tenga numpy, scipy y pandas (`CODE=prototypes/teb_v04_codigo`):

    python prototypes/codigo/prep_vehicles.py vehicles.csv vehicles.npz
    python prototypes/codigo/prep_rossmann.py rossmann-store-sales rossmann.npz
    python prototypes/codigo/real_final.py $CODE vehicles.npz vehicles 0.95 salida.json 4 10
    python prototypes/codigo/tabla_final.py <carpeta con los json>
    python prototypes/codigo/oneshot_curve.py vehicles.npz vehicles
    python prototypes/codigo/sim_gteb.py $CODE normal,skewed_het,group_scale,t3 0.1,0.95 2 sim.jsonl 4
    python prototypes/codigo/cf_compare.py $CODE normal,skewed_het,group_scale,t3 0.1,0.95 2 base.jsonl
    python prototypes/codigo/linear_limit.py $CODE
    python prototypes/codigo/lambda_check.py

`tabla_final.py` espera archivos llamados `airbnb_<τ>.json`, `vehicles_<τ>.json` y `rossmann_<τ>.json`. Una corrida de vehículos tarda unos 10 minutos por nivel; las demás, de 1 a 4.

Los `.npz` no están en el proyecto: se regeneran en segundos con los dos scripts `prep_*`. El proxy de Airbnb es el `listings.csv.gz` de Inside Airbnb (Nueva York, 14-09-2026), que tampoco está en el proyecto; `real_final.py` y `oneshot_curve.py` lo leen directamente si se les pasa esa ruta.

Nombres en las tablas de `prototypes/resultados/`: `gTEB` = canal A, `gTEB3` = canal B, `SEL` = selección entre ambos, `AGG` = regresión cuantílica por tamaño sobre la media encogida, la media TEB y la L-escala (una alternativa de apilamiento que queda casi igual que `SEL`).
