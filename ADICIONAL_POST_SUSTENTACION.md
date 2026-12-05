# Adicional post-sustentación

> **Añadido después de la sustentación del 3 de diciembre de 2026.** Nada de este archivo hizo parte
> de la entrega ni de la presentación. El informe (`informe/`), los resultados entregados
> (`results/`) y el comportamiento por defecto de todas las versiones quedan iguales.

Este archivo agrega dos cosas:

1. CUDA en el contraste entre versiones. Las pruebas de CUDA se corrieron en Colab (T4) y sus datos
   están en `cuda/bh_cuda.ipynb` (con salidas) y en `results/cuda/`, pero cuando se compararon las
   versiones entre sí (`results/demo_pc/`, "Mediciones comunes") CUDA quedó por fuera.
2. Una comparación C vs Python con el **mismo** criterio de apertura, con una opción nueva en
   `c_core/` (`CRITERIO_HOJA=theta`).

## 1. Contraste de todas las versiones, incluida CUDA

Prueba común: `uniform`, N = 200 000, θ = 0.5, dt = 1e-3, 20 pasos. Tiempo total **sin la lectura
del archivo** (`total − lectura` de cada `times.csv` o `bench.csv`). CPU: i7-11800H, 8 núcleos /
16 hilos, WSL2. GPU: Tesla T4 en Google Colab, 128 hilos por bloque.

| Versión | Configuración | Tiempo (s) | Speedup | Fuente |
| --- | --- | --- | --- | --- |
| S2 Python secuencial | 1 proceso | 28.07 | 1.00 (contra S2) | `results/demo_pc/secuencial/` (promedio de 3) |
| S3 multiprocessing, árbol compartido | 16 procesos | 4.86 | 5.78 (contra S2) | `results/demo_pc/mp_shared/uniform_N200000_bench.csv` |
| S4 MPI | 16 rangos | 5.61 | 5.00 (contra S2) | `results/demo_pc/mpi/uniform_N200000_bench.csv` |
| C1 C secuencial | 1 hilo | 45.06 | 1.00 (contra C1) | `results/omp/secuencial_uniform_N200000_times.csv` |
| C2 OpenMP | 16 hilos | 7.67 | 5.88 (contra C1) | `results/omp/uniform_N200000_bench.csv` (promedio de 3) |
| **C3 CUDA, orden `morton`** | T4, 200 000 hilos | **2.30** | **19.6 (contra C1)** | `results/cuda/uniform_N200000_morton_b128_times.csv` |
| C3 CUDA, orden `original` | T4, 200 000 hilos | 6.72 | 6.7 (contra C1) | `results/cuda/uniform_N200000_original_b128_times.csv` |

Desglose de CUDA (`morton`): ordenamiento 0.033 s, construcción en la CPU 0.274 s, recorrido en la
GPU 1.768 s e integración 0.002 s. Con `original` solo cambia el recorrido: 6.282 s.

Lectura de la tabla:

- **CUDA es la más rápida.** Con orden `morton` tarda 2.30 s: 3.3 veces menos que OpenMP con 16
  hilos y 2.1 veces menos que la mejor versión de Python (multiprocessing con 16 procesos). Contra su
  propio secuencial (C1) el speedup es 19.6.
- **El orden de los hilos pesa tanto como el hardware.** Con `original`, la misma GPU tarda 6.72 s,
  casi lo mismo que OpenMP. Los cálculos son idénticos; solo cambia qué partículas comparten warp
  y, con eso, la divergencia.
- **CUDA y C hacen el mismo trabajo** (el recorrido de `cuda/bh_cuda.cu` es el de `c_core/`, con
  las hojas siempre abiertas), así que la comparación CUDA contra C1/C2 es directa. Contra Python no
  lo es: Python hace la mitad de las interacciones (sección 2). Aun así, CUDA queda por debajo de
  todas las versiones de Python.
- **Límite de Amdahl en CUDA.** La construcción del árbol en la CPU (≈ 12% del total) no se
  paraleliza en la GPU: aunque el recorrido fuera instantáneo, la mejora quedaría en ≈ 8–10 veces
  sobre el tiempo actual.
- **Precisión.** CUDA calcula en `float32` en la GPU y pasa las 5 pruebas del verificador con los
  umbrales de `float32` (`--float32`); en las pruebas con θ = 0.5 y de energía da los mismos valores
  que C (mediana de fuerzas 1.72e-3, deriva de energía 6.14e-3). Ver `informe/sebastian_cuda.md`.

Nota: no hay corrida de CUDA con N = 20 000, así que el contraste se hace solo con 200 000.

## 2. C vs Python con el mismo criterio de apertura

### Qué cambia y por qué

Con el mismo θ, C y Python no calculan exactamente lo mismo:

- **Python** (`py_core/bh_core.py`, `aceleracion_de`) aplica el criterio `lado / d < θ` también a
  las hojas: una hoja lejana cuenta como **una** masa en su centro de masa.
- **C** (`c_core/bh_fuerzas.c`, `aceleracion_de`) abre siempre las hojas y suma sus partículas una
  por una.

Por eso C sale más preciso pero más lento que Python, y en las mediciones entregadas el secuencial de
C (45.1 s) parece peor que el de Python (28.1 s). No es un error de C: hace el doble de
interacciones.

Para poder comparar las dos implementaciones haciendo el mismo trabajo se agregó la variable de
entorno `CRITERIO_HOJA`:

```bash
make -C c_core
./c_core/bh --input data/uniform_N20000_s42.txt --steps 20 --out /tmp/c              # como se entregó
CRITERIO_HOJA=theta ./c_core/bh --input data/uniform_N20000_s42.txt --steps 20 --out /tmp/ct
```

- Sin la variable, todo queda igual: las aceleraciones con N = 20 000 son idénticas byte a byte a
  las de antes del cambio. `c_omp/` y `cuda/` no leen la variable, así que tampoco cambian.
- Con `CRITERIO_HOJA=theta`, `aceleracion_de` evalúa primero el criterio θ en cualquier nodo (hoja o
  no); si la celda no se acepta y es hoja, suma sus partículas; si no es hoja, la abre. Es el mismo
  orden de decisiones de Python. La celda que contiene a la partícula se sigue abriendo siempre.
- El programa imprime `hojas = abiertas` o `hojas = theta` para que quede claro con cuál corrió.

Código: `c_core/bh_fuerzas.c` (`hojas_con_theta`, `leer_criterio_hoja`, `aceleracion_de`),
`c_core/bh_core.h` y `c_core/bh.c`.

### Interacciones por cálculo de fuerzas

`uniform`, θ = 0.5, contadas con el valor de retorno de `aceleracion_de`:

| N | C (hojas abiertas) | C con `CRITERIO_HOJA=theta` | Python |
| --- | --- | --- | --- |
| 20 000 | 20.96 millones | 9.40 millones | ≈ 9.4 millones (197 millones / 21 cálculos) |
| 200 000 | 291.2 millones | 142.0 millones | ≈ 142 millones (2 982 millones / 21 cálculos) |

Con el mismo criterio, C hace las mismas interacciones que Python (las cifras de Python salen de
"Mediciones comunes" del informe, 20 pasos + el cálculo inicial).

### Corrección

Verificador (`python common/verify.py correr --cmd "./c_core/bh"`, N = 2000):

| Prueba | Umbral | C (hojas abiertas) | C con `CRITERIO_HOJA=theta` | Python (S2) |
| --- | --- | --- | --- | --- |
| Fuerzas, θ = 0 | 1e-6 | 1.42e-14 | 1.42e-14 | 1.49e-14 |
| Fuerzas, θ = 0.5 (mediana) | 1e-2 | 1.72e-3 | 3.23e-3 | 3.25e-3 |
| Trayectoria, 10 pasos | 1e-6 | 2.78e-17 | 2.78e-17 | 2.78e-17 |
| Energía en reposo | 1e-5 | 3.37e-8 | 3.37e-8 | 3.37e-8 |
| Energía en movimiento | 2e-2 | 6.14e-3 | 9.18e-3 | 8.87e-3 |
| Resultado | | PASA | PASA | PASA |

Error relativo de la aceleración inicial contra la suma directa O(N²) (`./c_core/bh --theta 0`),
N = 20 000, θ = 0.5, mediana y percentil 99:

| Distribución | C (hojas abiertas) | C con `CRITERIO_HOJA=theta` | Python |
| --- | --- | --- | --- |
| `uniform` | 1.27e-3 / 6.88e-3 | 1.94e-3 / 9.48e-3 | 1.94e-3 / 9.44e-3 |
| `clusters` | 4.45e-3 / 9.50e-3 | 5.04e-3 / 1.12e-2 | 5.05e-3 / 1.12e-2 |
| `corner` | 1.06e-2 / 1.48e-2 | 1.11e-2 / 1.46e-2 | 1.07e-2 / 1.36e-2 |

C aproxima bien el resultado esperado en los dos modos: con hojas abiertas es igual o más preciso que
Python, y con `CRITERIO_HOJA=theta` reproduce el error de Python. Las diferencias pequeñas que
quedan vienen de que los árboles no son idénticos (el cubo raíz de Python empieza en la esquina
mínima de las posiciones y el de C está centrado). En `corner` las tres versiones superan la mediana
de 1e-2: es el error propio de θ = 0.5 con casi todas las partículas en un volumen diminuto, no de
una implementación.

### Tiempo con el mismo trabajo

`uniform`, 20 pasos, tiempo sin la lectura; N = 20 000 con 3 repeticiones (promedio) y 200 000 con
1. **Máquina distinta a la de la demo**: contenedor Linux en la nube (Intel Xeon @ 2.30 GHz,
4 vCPU), gcc 13.3 `-O2`, Python 3 con numpy 2.5 y numba 0.68. Las tres columnas se midieron en la
misma máquina y en la misma sesión, así que se comparan entre sí, no con las cifras de la sección 1.

| N | C (hojas abiertas) | C con `CRITERIO_HOJA=theta` | Python (S2) | Python / C con θ en hojas |
| --- | --- | --- | --- | --- |
| 20 000 | 2.13 s | 1.52 s | 1.68 s | 1.10 |
| 200 000 | 33.25 s | 22.40 s | 24.77 s | 1.11 |

- Con hojas abiertas, C tarda más que Python porque hace el doble de interacciones.
- Con el mismo criterio, **C es ≈ 1.1 veces más rápido que Python** (Python compilado con numba),
  coherente con el 1.2–1.3 por interacción que el informe midió en el computador de la demo.
- El cambio de criterio reduce las interacciones a menos de la mitad, pero el tiempo solo baja 1.4–1.5
  veces: cada aproximación de una hoja exige calcular la distancia a su centro de masa y la prueba de
  la caja, que antes no se hacían.

Para repetir la medición en otra máquina:

```bash
python common/gen.py --dist uniform --n 200000 --seed 42
./c_core/bh --input data/uniform_N200000_s42.txt --steps 20 --out /tmp/c
CRITERIO_HOJA=theta ./c_core/bh --input data/uniform_N200000_s42.txt --steps 20 --out /tmp/ct
python py_core/bh_core.py --input data/uniform_N200000_s42.txt --steps 20 --out /tmp/py
```
