# Primera corrida completa (29 de noviembre de 2026)

Copia de las salidas de `bash correr_todo.sh` (todas las etapas, `WORKERS=8`, i5-12450H). Los originales están en
`results/`, que no se sube a git. Qué se arregló, los tiempos y la discusión de los resultados están en
[../BITACORA.md](../BITACORA.md).

| Archivo | Qué es |
|---|---|
| `checkpoint.md` | Criterios del punto de control y veredicto (NO-GO) |
| `real_main.md`, `real_summary.md` | Datos reales, métodos de forma cerrada (5 datasets, 3 niveles, 3 semillas) |
| `blackbox.md` | GPBoost, LightGBM, CatBoost y redes contra `FAM`, mismos episodios |
| `sim.md` | Simulación: 7 diseños, 4 niveles, 10 réplicas |
| `fig_*.pdf` | Figuras de `experiments/figures.py` |
| `theory_checks.txt` | Comprobaciones numéricas del teorema de los dos extremos |
| `resumen.txt` | Estado y segundos de cada etapa |
| `versiones.txt` | Paquetes de Python usados |

Antes de leerlo: el criterio 1 de `checkpoint.md` solo compara contra los métodos de forma cerrada. Incluyendo la
caja negra, `FAM` queda a ≤1 punto del mejor en 32/69 celdas; `Emb-MLP` le gana en vehículos y Rossmann (ver la
bitácora).
