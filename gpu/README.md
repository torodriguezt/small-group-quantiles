# gpu/

TabPFN-3.5 y TabICLv2 sobre los mismos episodios del paper. Esto se corre en una máquina alquilada con GPU; nada
de aquí hace falta para el resto del repositorio.

Los episodios salen de las mismas semillas que `experiments/run_blackbox.py`, así que cada predicción de estos
modelos se compara con la de HSS, GPBoost o la red sobre exactamente el mismo anfitrión, el mismo soporte y la
misma consulta. Lo revisé con la semilla 0 en Wages y Rossmann y coinciden fila por fila.

Cada modelo se ajusta una vez por semilla, fold y repetición, y de ese ajuste salen los tres niveles. En total son
180 ajustes por modelo.

## Archivos

- `fm_models.py`: los dos modelos, más uno de juguete (`Dummy`) para probar en el portátil sin GPU.
- `run_fm.py`: la corrida. Guarda en `results/fm/` con el mismo formato que las cajas negras.
- `smoke_test.py`: un ajuste suelto, para ver tiempo y memoria antes de lanzar todo.
- `run_gpu.sh`: la corrida completa, de Wages (el más chico) a Vehicles (el más grande).

## En la máquina alquilada

Necesitas Python 3.10 o más nuevo, porque TabPFN no instala en 3.9. Las imágenes de PyTorch de Vast.ai ya traen
CUDA.

Copia el repositorio y solo estos cinco archivos de datos: `airbnb`, `wages`, `auimport`, `vehicles` y `rossmann`
(en `data/`). Los reservados (imdb, news, spotify) no se suben.

```
pip install -r gpu/requirements.txt
export TABPFN_TOKEN=...        # TabPFN pide aceptar su licencia en ux.priorlabs.ai; el token sale de ahí
```

Hazlo antes de alquilar, así no pagas minutos peleando con el login. TabICL baja sus pesos de Hugging Face sin
token.

Primero la prueba:

```
python gpu/smoke_test.py --data data/wages.npz
python gpu/smoke_test.py --data data/vehicles.npz
```

La segunda es la que importa: Vehicles tiene el contexto más grande (unas 130.000 filas), así que su tiempo por
ajuste multiplicado por 180 te da el techo de la corrida. Si se queda sin memoria, para ahí.

Si todo bien:

```
bash gpu/run_gpu.sh
```

Si la máquina se cae, vuelve a lanzarlo; salta lo que ya terminó.

Al final trae de vuelta `results/fm/` y `results/fm_log.txt`, borra los datos y destruye la máquina (detenerla no
basta: en Vast.ai el disco se sigue cobrando).

## Cosas que no pude comprobar sin instalar

- Si TabPFN acepta una semilla. Si no, el código sigue sin ella.
- La llamada exacta de TabICL para pedir cuantiles; la saqué de su tutorial.
- Qué hace cada modelo con una categoría de hasta 39.000 valores. Va como columna categórica de pandas: TabPFN dice
  respetarla tenga los valores que tenga, TabICL la convierte en un número.

## Pendiente

Sumar `results/fm/` a `experiments/aggregate_v06.py` para que los dos modelos entren en la Tabla 2.
