/* cuadros.c — ver cuadros.h. Todo es secuencial y se hace ENTRE pasos, fuera de las
 * fases medidas: no cambia la física ni los tiempos por fase. */
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "cuadros.h"

static void escribir_encabezado(Cuadros *c, double dt, const char *etiqueta) {
    char marca[4] = {'B', 'H', 'C', 'U'};
    int  enteros[4] = {1, c->n, c->trabajadores, c->cada};   /* versión, N, hilos, cada */
    float paso_dt = (float)dt;
    char texto[32] = {0};                                     /* etiqueta de 32 bytes, rellena con ceros */
    strncpy(texto, etiqueta, sizeof texto - 1);
    fwrite(marca, 1, 4, c->f);
    fwrite(enteros, sizeof(int), 4, c->f);
    fwrite(&paso_dt, sizeof(float), 1, c->f);
    fwrite(texto, 1, sizeof texto, c->f);
}

Cuadros cuadros_abrir(const char *prefijo, int n, int trabajadores, double dt, const char *etiqueta) {
    Cuadros c = {0};
    const char *v = getenv("CUADROS");
    if (v == NULL || atoi(v) <= 0) return c;                  /* apagado: f = NULL */
    char ruta[4096];
    snprintf(ruta, sizeof ruta, "%s_cuadros.bin", prefijo);
    c.f = fopen(ruta, "wb");
    if (!c.f) { fprintf(stderr, "no se puede escribir %s\n", ruta); exit(1); }
    c.n = n; c.trabajadores = trabajadores; c.cada = atoi(v);
    c.xyz      = reservar((size_t)3 * n * sizeof(float));
    c.dueno    = reservar((size_t)n);
    c.previos  = calloc(trabajadores, sizeof(double));
    escribir_encabezado(&c, dt, etiqueta);
    printf("grabando un cuadro cada %d pasos en %s\n", c.cada, ruta);
    return c;
}

void cuadros_quizas(Cuadros *c, int paso, const Particulas *p,
                    const unsigned char *dueno_ordenado, const double *segundos_por_hilo) {
    if (c->f == NULL || paso % c->cada != 0) return;
    double t0 = omp_get_wtime();
    for (int i = 0; i < p->n; i++) {           /* vuelve al orden de la entrada con id[i] */
        int k = p->id[i];
        c->xyz[3 * k] = (float)p->x[i]; c->xyz[3 * k + 1] = (float)p->y[i]; c->xyz[3 * k + 2] = (float)p->z[i];
        c->dueno[k] = dueno_ordenado[i];
    }
    float *carga = malloc(c->trabajadores * sizeof(float));
    for (int h = 0; h < c->trabajadores; h++) {   /* solo lo trabajado desde el cuadro anterior */
        carga[h] = (float)(segundos_por_hilo[h] - c->previos[h]);
        c->previos[h] = segundos_por_hilo[h];
    }
    fwrite(&paso, sizeof(int), 1, c->f);
    fwrite(carga, sizeof(float), c->trabajadores, c->f);
    fwrite(c->xyz, sizeof(float), 3 * (size_t)p->n, c->f);
    fwrite(c->dueno, 1, p->n, c->f);
    free(carga);
    c->segundos += omp_get_wtime() - t0;
}

void cuadros_cerrar(Cuadros *c) {
    if (c->f == NULL) return;
    fclose(c->f);
    free(c->xyz); free(c->dueno); free(c->previos);
}
