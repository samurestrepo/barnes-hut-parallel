# Visor de la simulación

Muestra la simulación **real** de nuestras versiones (no una animación aparte). El programa graba
cada K pasos la posición de cada partícula y **quién calculó su fuerza** (hilo de OpenMP o rango de
MPI); `visor.html` lo reproduce en 3D, con un color por trabajador y una barra con los segundos que
trabajó cada uno. Funciona sin internet: es un solo archivo HTML sin dependencias.

## Uso en la presentación

```bash
bash visor/grabar.sh          # en WSL, desde ~/bh-demo (no /mnt/c). ~10 min con 8 hilos
```

En Windows: doble clic en `visor/visor.html` (o `explorer.exe visor/visor.html` desde WSL) y
arrastra un `.bin` a cada panel. Espacio = reproducir/pausa, arrastrar = girar, rueda = zoom.

| Panel A | Panel B | Qué se ve |
| --- | --- | --- |
| `omp_corner_static` | `omp_corner_dynamic` | static: cada hilo recibe un bloque contiguo en orden Morton, es decir una región del espacio (se ven "países" de colores); al que le toca el cúmulo trabaja más y el desbalance sube. dynamic,64: colores mezclados y barras parejas |
| `omp_clusters_static` | `omp_clusters_dynamic` | los dos cúmulos cruzándose, con el mismo contraste |
| `mpi_corner_espacio` | `mpi_corner_cantidad` | espacio: un rango se queda con casi todo el cúmulo; cantidad: N/P partículas por rango (requiere el parche de MPI) |

## Cómo se graba (sin cambiar la física ni las mediciones)

- `CUADROS=K` activa la grabación; sin la variable el programa hace exactamente lo de siempre
  (verificador y `bench.py` no cambian). Probado: `final.txt` idéntico byte a byte con y sin `CUADROS`.
- OpenMP: `c_omp/cuadros.c`. En el bucle de fuerzas cada hilo anota `dueno[i] = yo`
  (`c_omp/bh_omp.c`, `fuerzas_omp`): cada `i` lo escribe un solo hilo, sin carrera. Se escribe entre
  pasos y el tiempo de escritura se descuenta del total.
- MPI: `visor/mpi_cuadros.patch` (para que Samuel lo revise y aplique con `git apply`). Usa
  `visor/cuadros.py`. Juntar las posiciones en el rango 0 son **colectivas**: todos los rangos
  deciden si toca grabar con la misma condición (`paso % K == 0`); si solo el 0 entrara, se quedaría
  esperando en el `Gatherv` (deadlock). Por eso `mpirun -x CUADROS`.

## Formato de `*_cuadros.bin` (little-endian)

| Parte | Contenido |
| --- | --- |
| Encabezado, 56 bytes | `"BHCU"`, int32 versión = 1, int32 N, int32 trabajadores T, int32 K, float32 dt, 32 bytes de etiqueta (`"omp static"`, `"mpi espacio"`...) |
| Cada cuadro | int32 paso, float32 × T segundos de fuerzas por trabajador desde el cuadro anterior, float32 × 3N posiciones (x y z) en el orden de la entrada, uint8 × N trabajador dueño de cada partícula |

Tamaño de un cuadro = 4 + 4T + 13N bytes (N = 20 000: 260 KB).
