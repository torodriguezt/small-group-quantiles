# Corridas en el servidor de emergencia (solo CPU)

Carpeta autocontenida: lleva su propia copia del código (`codigo/`), su entorno (`instalar.sh`) y sus resultados
(`results/`). No necesita GPU ni Docker. La prioridad es la Tabla 1; los extras van después.

| Script | Qué corre | Salida |
|---|---|---|
| `correr_tabla1.sh prueba` / `todo` | Tabla 1 (`tab:sim-by-G`): 7 diseños × 4 niveles × 30 réplicas × G = 25, 50, 100, 400, 2000 | `results/sim_G/` |
| `correr_extras.sh sim` | (1) regla t, media encogida y HSS-τ en la misma simulación, con las mismas semillas | `results/sim_G_closed/` |
| `correr_extras.sh modas` | (2) familia de modas entrenada con (3) y (3) el 2×2 moda/media × verosimilitud marginal/(3) | `results/main_modes/` |

La frontera precisión–latencia (4) no necesita cómputo: ya está dibujada en el portátil
(`v0.8/figures/provisional/fig_frontier_draft.pdf` y `fig_frontier_by_dataset_draft.pdf`;
`python3 scripts/fig_frontier.py` la rehace).

## En el portátil

```
cd repo
bash emergencia/actualizar_codigo.sh      # copia teb/, los scripts y los tests a emergencia/codigo/ (ya hecho el 6 dic)
bash emergencia/preparar_entradas.sh      # solo para "modas": datos y residuos guardados (unos 440 MB) a entradas/
rsync -a --exclude .venv emergencia/ usuario@servidor:emergencia/
```

## En el servidor

```
cd emergencia
bash instalar.sh                          # una vez: .venv con torch CPU, gpboost 1.8.0, lightgbm 4.7.0
bash correr_tabla1.sh prueba              # tests y un registro por G; imprime los segundos de cada G
bash correr_tabla1.sh todo                # las 4.200 corridas, en segundo plano
bash correr_extras.sh prueba              # cuando quieras: tests nuevos y una corrida chica de cada extra
bash correr_extras.sh sim                 # después de la Tabla 1, o con WORKERS=<los núcleos libres>
bash correr_extras.sh modas
```

- Cada script corre en segundo plano (`nohup`), escribe su log en `logs/` e imprime cómo seguirlo y pararlo.
- Si se corta, vuelve a lanzarlo: salta los registros que ya están en `results/`.
- Las réplicas van en orden (todas las de la réplica 0, luego la 1, ...), así que un corte deja réplicas enteras.
- `WORKERS=n` fija los procesos. Por defecto: núcleos − 1, y a lo sumo un proceso por cada 4 GB de RAM.
- `REP0=a REP1=b` corre solo las réplicas a..b−1 y `GS="25 50"` solo esos G.
- La Tabla 1 y los extras se pueden lanzar a la vez si repartes los núcleos con `WORKERS`.

## Reparto con wegener

Los arrays 4833–4837 de wegener (la misma Tabla 1) siguen en cola. Si los dos computadores calculan el mismo
registro, `sim_by_G_table.py` se queda con el primero y descarta la clave si los controles difieren. Para no repetir
trabajo:
- o aquí todo y en wegener cancelas los arrays (`scancel 4832 4833 4834 4835 4836 4837`);
- o repartes por réplicas: aquí `REP0=15 REP1=30 bash correr_tabla1.sh todo`, y en wegener cancelas las tareas de
  las réplicas 15 a 29, que son las tareas 420–839 de cada array (28 tareas por réplica):
  `scancel 4833_[420-839] 4834_[420-839] 4835_[420-839] 4836_[420-839] 4837_[420-839]`.

Nada de eso está hecho: decídelo tú.

## Traer los resultados y armar las tablas

```
bash emergencia/traer_resultados.sh usuario@servidor:emergencia     # en el portátil, a repo/results
cd v0.8
python3 scripts/sim_by_G_table.py         # Tabla 1 y su versión del apéndice
python3 scripts/sim_closed_table.py       # (1): tables/tab_sim_by_G_closed.tex, borrador fuera del paper
python3 scripts/modes_2x2.py              # (2) y (3): tables/tab_modes_2x2.tex, borrador fuera del paper
```

## Qué es cada método nuevo

- **(1)** `TRULE_GB` (regla t), `MEAN_GB` (media encogida entrenada con la pinball) y `FAMPT_GB` (HSS-τ: forma fija
  en p = τ, las dos escalas entrenadas). Se ajustan sobre los mismos datos, la misma parte fija de GPBoost, los mismos
  episodios y los mismos subconjuntos de calibración que la Tabla 1. Cada registro trae su propio HSS, y la tabla
  compara cada cabeza con el HSS de su registro. Comprobado en un test: el HSS y los controles de esta corrida son
  idénticos a los de la corrida principal.
- **(2)** `MODEFAM_GB`: la moda posterior de la misma densidad que define la familia,
  `g(r) = moda_p(r; c) − moda_p(0; c)` con `c = sκ`. Tiene dos parámetros (p, c) y se entrena con (3), sin rama
  lineal. Con una observación es la identidad recortada `clip(r, c(p−1), cp)`. `MODEFAMPT_GB` es lo mismo con p = τ.
- **(3)** El 2×2: filas moda y media; columnas verosimilitud marginal (`MODE_GB`, `EB_GB`) y (3) con p = τ
  (`MODEFAMPT_GB`, `FAMPT_GB`). Una tercera columna agrega la forma entrenada (`MODEFAM_GB`, `FAMR_GB` = HSS).
  Todo sale de los residuos guardados de `bb_heads`/`ho_heads`, con el stream de episodios de las ablaciones de
  `main_closed`. `FAMR_GB`, `FAMPT_GB`, `MODE_GB` y `EB_GB` deben coincidir con `results/main_closed`, y
  `modes_2x2.py` lo comprueba.
