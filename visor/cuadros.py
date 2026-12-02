"""cuadros.py — escribe *_cuadros.bin desde Python (para MPI o multiprocessing).

Mismo formato que c_omp/cuadros.c (ver visor/LEEME.md), así visor/visor.html sirve
para cualquier versión. Solo lo usa el proceso que tiene todas las partículas (el
rango 0 en MPI). Si la variable CUADROS no existe, no hace nada.

    from cuadros import Grabador
    g = Grabador(prefijo, n, trabajadores, dt, "mpi cantidad")   # en todos los rangos
    if g.toca(paso): ...                                         # misma respuesta en todos
    g.escribir(paso, xyz, dueno, segundos)                       # solo el rango 0
    g.cerrar()
"""
import os
import struct

import numpy as np


class Grabador:
    def __init__(self, prefijo, n, trabajadores, dt, etiqueta, escribe=True):
        # `escribe=False` en los rangos != 0: saben cuándo toca (para la colectiva) pero no abren archivo.
        self.cada = int(os.environ.get("CUADROS", "0") or 0)
        self.n, self.trabajadores = n, trabajadores
        self.f = None
        self.previos = np.zeros(trabajadores)
        if self.cada <= 0 or not escribe:
            return
        self.f = open(f"{prefijo}_cuadros.bin", "wb")
        etiqueta_b = etiqueta.encode("utf-8")[:31].ljust(32, b"\0")
        self.f.write(b"BHCU" + struct.pack("<4if", 1, n, trabajadores, self.cada, dt) + etiqueta_b)
        print(f"grabando un cuadro cada {self.cada} pasos en {prefijo}_cuadros.bin")

    def toca(self, paso):
        """True si en este paso se graba. Depende solo de `paso` y de CUADROS: es igual en todos los rangos."""
        return self.cada > 0 and paso % self.cada == 0

    def escribir(self, paso, xyz, dueno, segundos_acumulados):
        """xyz: N×3 y dueno: N, en el ORDEN DE LA ENTRADA. segundos_acumulados: uno por trabajador."""
        if self.f is None:
            return
        acumulados = np.asarray(segundos_acumulados, dtype=np.float64)
        carga = (acumulados - self.previos).astype("<f4")   # solo lo trabajado desde el cuadro anterior
        self.previos = acumulados
        self.f.write(struct.pack("<i", paso))
        self.f.write(carga.tobytes())
        self.f.write(np.ascontiguousarray(xyz, dtype="<f4").tobytes())
        self.f.write(np.ascontiguousarray(dueno, dtype=np.uint8).tobytes())

    def cerrar(self):
        if self.f is not None:
            self.f.close()
