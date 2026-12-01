/* cuadros.h — grabación de la simulación para el visor (visor/visor.html).
 *
 *   CUADROS=10 ./c_omp/bh_omp ... --out salida/omp      ->  salida/omp_cuadros.bin
 *
 * Si la variable CUADROS no existe, no se graba nada y el programa se comporta igual
 * que siempre (el verificador y las mediciones no cambian). Cada CUADROS pasos se
 * guarda un "cuadro": posición de cada partícula, el hilo que calculó su fuerza y
 * los segundos de fuerzas de cada hilo desde el cuadro anterior. Formato completo en
 * visor/LEEME.md; Python (MPI) escribe el mismo formato con visor/cuadros.py. */
#ifndef CUADROS_H
#define CUADROS_H
#include <stdio.h>
#include "../c_core/bh_core.h"

typedef struct {
    FILE          *f;           /* NULL = grabación apagada */
    int            n, trabajadores, cada;
    float         *xyz;         /* 3N, en el orden de la ENTRADA (cada partícula conserva su lugar) */
    unsigned char *dueno;       /* N, en el orden de la entrada */
    double        *previos;     /* segundos acumulados por hilo en el cuadro anterior */
    double         segundos;    /* tiempo gastado escribiendo: se descuenta del total */
} Cuadros;

/* Abre PREFIJO_cuadros.bin si CUADROS=K está definida. `etiqueta` se muestra en el visor. */
Cuadros cuadros_abrir(const char *prefijo, int n, int trabajadores, double dt, const char *etiqueta);

/* Escribe un cuadro si `paso` es múltiplo de K. `dueno_ordenado[i]` es el hilo de la
 * partícula i en el orden ACTUAL (Morton); `p->id[i]` dice su lugar en la entrada. */
void cuadros_quizas(Cuadros *c, int paso, const Particulas *p,
                    const unsigned char *dueno_ordenado, const double *segundos_por_hilo);

void cuadros_cerrar(Cuadros *c);
#endif
