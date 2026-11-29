# v0.4: cambios respecto a v0.3

**Contenido de la carpeta:** `main.tex`, `references.bib`, `main.pdf` (16 págs.: unas 6 de texto principal, luego bibliografía y apéndice).

**Cómo compilar:** `pdflatex → bibtex → pdflatex ×2`. Compila sin errores, sin referencias indefinidas y sin overfull boxes. Si pones `icml2025.sty` (o el `.sty` vigente renombrado) en la carpeta, usa la plantilla oficial anónima. Esa rama no la pude probar porque no tengo el `.sty`.

**Origen:** no encontré la fuente LaTeX de v0.3 en la máquina, así que v0.4 está reescrita a partir del PDF. Las pruebas que no cambian están transcritas con la notación nueva.

**Marcas en rojo:** todo `[TODO: …]` en rojo depende de experimentos por rehacer o de referencias que faltan. No inventé ningún número. Los únicos datos empíricos que se conservan son los diagnósticos (61 % de GPBoost y 52/66/73 % de la moda exacta) y la Tabla 1 de datasets.

---

## 1. Nueva historia (punto 1 de la hoja de ruta)

**Título:** *Order Statistics in Disguise: Calibrated Quantile Prediction for Many Small Groups*. Alternativas:
- *Why Quantile Random Effects Fail on Small Groups, and a Calibrated Fix*
- *Calibrated Quantile Prediction for Rare Categories*

"Calibrated" ya está respaldado por un teorema (Thm 4.3).

**Arco:**
1. **Fenómeno:** descalibración de cuantiles extremos por tamaño de grupo.
2. **No es error de aproximación:** la moda exacta falla igual.
3. **No es exclusivo de los mixed models:** la Prop 3.4 muestra que FL de GPBoost, h-likelihood y un embedding con pinball + weight decay optimizan el mismo objetivo.
4. **Un shift global no lo arregla** (Remark 3.5).
5. **Análisis exacto:** dos mecanismos, la moda y la escala.
6. **TEB con garantía de cobertura por tamaño.**

**El método queda en uno solo.** TEB = media posterior exacta + temperatura `c` elegida por LOO cerrado + cross-fitting por grupos + un offset por tamaño de grupo (conformal).
- Se elimina la temperatura de estimación `t` y todo lo que colgaba de ella.
- TEB-c deja de ser un caso aparte: TEB es un único método.

### Mapa de resultados v0.3 → v0.4

| v0.3 | v0.4 | Cambio |
|---|---|---|
| Prop 3.1 | Prop 3.1 | Notación (`S_k^0` en lugar de `R_k`) y citas Hans / Reed–Jorgensen |
| Prop 3.2, Cor 3.3 | Prop 3.2, Cor 3.3 | Se cita a Li & Osher |
| Prop A.4 (FL = ridge-QR) | **Prop 3.4 en el texto principal** | Se añade el embedding y el caso n=1: clip(r, −(1−τ)h, τh) |
| Remark A.10 (shift global) | **Remark 3.5 en el texto principal** | Sin cambios de fondo |
| Thm 3.4 (a)+(b) | **Thm 3.6** (a) igual, (b) cota nueva, (c) límite extremo | Ver A1/A2 abajo |
| Thm 3.4(b) / A.7(b) (locking σ→0) | Prop A.9 | Pasa a ser un resultado de apoyo |
| A.7(c) | Thm 3.6(c) + Cor A.8 | Ahora en el texto principal; la cadena "σ̂ = O(1−τ) ⇒ M → T_ζ(r₍ₙ₎)" queda probada |
| A.7(d) | Prop A.10 | Igual |
| Def 3.5 + Alg 1 (con t) | Def 4.1 + Alg 1 (sin t, con folds y offsets) | Método nuevo |
| Thm 3.6 / A.13 (asintótico, offset global) | Thm 4.4 (informal) + Thm A.14 | Offsets por tamaño y cross-fitting |
| — | **Thm 4.3 (cobertura dado el tamaño, muestra finita)** | Nuevo |
| — | **Prop A.12 (LOO honesto, insesgado)** | Nuevo |
| — | **Lemma 3.7 (exceso de pinball)** | Nuevo; reemplaza la heurística "whatever the noise law" |
| A.18, A.19, A.20 | Lemma A.16, Thm A.17, Remark A.18 | Se añade el cross-fitting anidado |
| A.21, A.22 | Prop A.19, A.20 | Pruebas acortadas con citas |

---

## 2. Saltos lógicos (A)

**A1. Escala y locking.**
- La cadena "σ̂ pequeña ⇒ locking" no estaba probada en el régimen relevante, porque el Thm 3.4(b) era un límite σ→0.
- Ahora el Thm 3.6 dice: (b) σ̂ es O(1−τ) y (c) en ese régimen, σ/(1−τ)→ζ, la media EB converge a T_ζ(r₍ₙ₎), es decir, depende solo del residuo máximo del grupo.
- El Cor A.8 encadena ambas partes.
- La frase del abstract cambia de "onto that order statistic" a "depends on a group only through its most extreme residual".

**A2. Cota de escala no vacía.** Hay dos casos nuevos de la misma desigualdad (válida para todo ν):
- **ν = 0:** `σ̂ ≤ (2/N) Σ ρ_τ(r_gi)`. No es vacía nunca, porque κ(0) = 1 − G/(2N) ≥ 1/2. La escala EB es como mucho el doble del check loss de entrenamiento de la parte fija.
- **ν_g = m_g⁺ = max(r₍ₙ₎, 0):** solo los grupos con algún residuo positivo reducen κ, y en τ extremos son pocos. Da σ̂ = O(1−τ) con residuos fijos.

Descarté la variante con ν_g = M_g que te propuse en la revisión. Es autorreferente: en régimen de locking S_g(M_g) ≈ σ, así que no informa.

**Pendiente:** calcular κ(m⁺) y las dos cotas en los datasets reales (reemplaza la Tabla 11).

**A3. "Whatever the noise law".**
- Eliminado.
- En su lugar, el Lemma 3.7 da el exceso de pinball exacto, con 0 ≤ Δ(ε) ≤ c_τ|ε| y Δ(ε) ≤ ½ f̄ ε².
- La Prop A.3(iv) cuantifica lo que paga la moda bajo el modelo de trabajo.
- El texto dice explícitamente que el modelo de trabajo no se asume y que por eso c se elige fuera de muestra.

**A4. LOO "exacto".**
- Pasa a llamarse "closed-form LOO".
- Con cross-fitting, el LOO sobre el fold retenido es honesto: la Prop A.12 lo da como insesgado en muestra finita, condicional en los otros folds.

---

## 3. Cross-fitting por grupos y garantía de cobertura (2.1)

**Diseño:**
- Hay V folds de grupos.
- Para el fold v, θ̂ = (β, σ, s²) y la temperatura ĉ se ajustan **solo con los otros folds**.
- Offsets: cada grupo del fold v con ≥ m+1 observaciones de entrenamiento aporta **un** score. Se sortean m+1 filas, se retiene una y se predice desde las otras m.
- δ_m = el score de rango ⌈τ(G_m+1)⌉.

**Thm 4.3.** Da τ ≤ P(y₀ ≤ q̂) ≤ τ + 1/(G_m+1):
- condicional en los tamaños y folds;
- en muestra finita;
- para cualquier ley del ruido y cualquier learner.

Supuesto (Assumption 4.2): grupos independientes, **tamaño de grupo no informativo** y split aleatorio dentro del grupo.
- Ese es ahora el supuesto clave, y Airbnb probablemente lo viola (anfitriones particulares frente a profesionales).
- Remark A.15 da una variante de "tamaño exacto" que solo usa grupos con exactamente m+1 observaciones y requiere un supuesto más débil.

**El criterio para elegir c cambió** (ec. 2). Ahora lleva un offset por clase de tamaño en lugar de un δ global, para que el Thm A.14 diga "no peor que EB con su **mejor recalibración por tamaño**".

**Parte fija aprendida: hace falta cross-fitting anidado** (Remark A.18). El esquema de v0.3 (columna cross-fitted y luego EB con todos los datos) **no** da la garantía exacta, porque la columna de los otros folds depende del fold v. Cuesta V(V−1) ajustes del learner, que es barato con LightGBM.

**Tamaños con pocos grupos.**
- Si G_m < τ/(1−τ) (19 grupos a τ = 0.95), el offset es +∞.
- En la práctica se calibran exactamente los m ≤ m̄ con ≥ 100 grupos por fold.
- Por encima de m̄ hay un offset común que **no** cubre el Thm 4.3.

### Cambios de código necesarios
1. Bucle de V folds de grupos (sugerencia V = 5). En cada fold: ajuste exacto EB en los otros folds y selección de c con la ec. (2), que lleva offsets por clase de tamaño.
2. Scores LOO submuestreados por tamaño en el fold retenido, con un score por grupo; offsets con rango conformal; offset común para m > m̄.
3. Cross-fitting anidado del learner cuando hay parte fija aprendida.
4. Eliminar la grilla `t`.
5. Baselines nuevos (sección 5):
   - moda exacta con λ y δ elegidos por el mismo LOO (cerrado vía Lemma A.1);
   - recalibración Mondrian por tamaño para **todos** los competidores;
   - MLP con entity embedding + pinball + weight decay tuneado;
   - GBDT tuneados.
6. Métricas: error de cobertura por tamaño (ponderado y peor caso) e IC por bootstrap de grupos.

---

## 4. Pruebas acortadas o sustituidas por citas (C)
- **Concavidad (Lemma A.3(iii) de v0.3):** ahora sale de Prékopa (1973). Para la concavidad estricta se mantiene la identidad, comprimida a un párrafo.
- **Lemma A.2 de v0.3 (moda = mediana):** cita a Li & Osher (2009) y una prueba sin casos, porque un solo conteo cubre x<0, 0≤x≤n y x>n.
- **Lemma A.8 de v0.3 (cota de entropía):** cita a Bobkov & Madiman (2011) más un esbozo 1-D.
- **Prop 3.1:** se citan Hans (2009) y Reed & Jorgensen (2004), para que la forma cerrada no se lea como novedad fuerte.
- **A.21/A.22:** citan Mangasarian–Meyer (1979), Burke–Ferris (1993) y Koenker–Bassett (1978); las pruebas quedan en 3–4 líneas.

**Eliminado:**
- Thm A.23 y Lemma A.24 (inferencia del estimador EB);
- Props A.16/A.17 (límites de t);
- B.7 y Tabla 15;
- A.7 "Extensions": los factores por tamaño pasan a ser el método, y el *mean stage* queda pendiente como variante elegida por LOO.

**Se conserva** la Prop A.6(iv) de v0.3, ahora Prop A.3(iv), porque la usa la §3.4.

---

## 5. Notación (D)

| v0.3 | v0.4 | Motivo |
|---|---|---|
| `R_k` (sumas parciales) | `S_k^0` (intercepto de la pieza k de S) | chocaba con el riesgo 𝓡 |
| `a_k, b_k` en (6) | `z_k^-, z_k^+` | chocaban con a⁺, a⁻ |
| `ψ = (β, log σ, log s²)` | `θ` | ψ_τ queda solo para la derivada del check loss (definida en §2) |
| `L(β,σ,s)`, `L_g(β,σ_t,s)` | `L(β,σ,s²)` | siempre s² como argumento |
| `h = s²/σ` solo en el apéndice | definido en §2 | aparece en μ_k y en la Prop 3.2 |
| multiplier / estimation temperature / prediction factor / prediction temperature | solo "temperature c" (t eliminado) | un nombre por objeto |
| `N(0,s²)` | `𝒩(0,s²)` | N es el número de observaciones |
| `P(·)` | `ℙ(·)` | |
| `L(w)` en Lemma A.8, `κ` en A.17 | eliminados | dobles significados |
| folds `k` | folds `v`, número `V`, conteos `G_m^{(v)}` | k ya es el índice del estadístico de orden |
| "TEB" = familia completa y también TEB-c | "TEB" = un único método | |
| "1-Lipschitz … (Theorem A.19)" | Lemma A.16 | referencia equivocada |

Además:
- Las macros de notación del preámbulo son la única fuente de verdad.
- La **Tabla 2 (apéndice A.1)** recoge toda la notación.
- Contadores alias, para que `\cref` escriba "Proposition", "Lemma", etc. Con contador compartido, cleveref 0.21 y el kernel 2025 escribían "Theorem" para todo.

---

## 6. Pendientes

1. **Experimentos (§5 y apéndice B):** hay que rehacer todos los números con el protocolo nuevo, que tiene RQ1–RQ4, recalibración global y Mondrian para todos y bootstrap por grupos.
2. **Figura 1:** regenerarla en `figures/fig1_coverage_airbnb.pdf` con el panel de TEB nuevo y uno del embedding.
3. **Datasets:** añadir ≥ 3 con mediana n_g ≤ 3 y N ≥ 20k.
4. **Diagnóstico de la Assumption 4.2(ii):** comprobar si el tamaño es informativo en Airbnb y añadir un diseño simulado con tamaño informativo.
5. **Diagnósticos del Thm 3.6:** κ(m⁺), las dos cotas y la cercanía de la media EB a T_ζ(r₍ₙ₎).
6. **Referencias `todo_*`:**
   - curvatura TKC;
   - fuente de los grouped datasets;
   - benchmark de alta cardinalidad;
   - confirmar la cita del criterio FL de GPBoost (puse Sigrist 2023 con TODO).
7. **Elegir V y m̄** (sugerencia: V = 5 y m̄ = el mayor tamaño con ≥ 100 grupos de calibración por fold).
8. **Plantilla ICML oficial.**

## 7. Lo que debes verificar tú
- **Bibliografía:** todas las entradas de `references.bib` están escritas de memoria. Revisa volumen y páginas, sobre todo Simchoni & Rosset (2023), Galarza et al. (2017), Wu & Martin (2023), Dunn et al. (2023) y Lee et al. (2023), que figura como arXiv sin número.
- **Enunciados citados:** el de Bobkov & Madiman (h(X) ≤ −log‖f‖∞ + q para log-cóncavas) y la escala de la fórmula de Li & Osher. Comprobé a mano que con τ = 1/2 los centros coinciden.
- **Thm 4.3:** el argumento es estándar (split conformal más intercambiabilidad por submuestreo), pero el teorema es nuevo. Léelo con cuidado, sobre todo la Assumption 4.2(iii) frente a tu regla de split ("un tercio al test, redondeado hacia abajo, al menos uno"); el número de filas de test depende solo del tamaño total, lo cual es compatible.
- **Thm A.14(ii):** la prueba está a nivel de esbozo riguroso (Glivenko–Cantelli más continuidad de M en θ), igual que el A.13 de v0.3.
