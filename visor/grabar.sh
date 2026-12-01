#!/usr/bin/env bash
# Graba las simulaciones que se muestran en la presentación con visor/visor.html.
#
#   bash visor/grabar.sh                 (WSL, desde la raíz del repo en ~/, nunca en /mnt/c)
#   HILOS=16 N=50000 bash visor/grabar.sh
#
# Deja en salida/visor/ un *_cuadros.bin por corrida. Con 8 hilos y N = 20 000 tarda
# unos 10 minutos en total. Los .bin pesan 20–40 MB y no se suben al repo.
set -e

HILOS=${HILOS:-8}            # hilos de OpenMP (el PC de la demo tiene 8 núcleos / 16 hilos)
N=${N:-20000}                # partículas
PY=${PY:-python3}            # en el PC de la demo: el python del venv (~/venv-bh/bin/python)
DT=2.5e-4                    # distribuciones concentradas: dt pequeño (CONTRATO.md)

mkdir -p salida/visor data
make -C c_omp
$PY common/gen.py --dist clusters --n "$N" --vel 0.3   # dos cúmulos que se cruzan
$PY common/gen.py --dist corner --n "$N"               # 95% de las partículas en un rincón
CLUSTERS=data/clusters_N${N}_s42_v.txt
CORNER=data/corner_N${N}_s42.txt

# OpenMP: el mismo programa con dos repartos de las fuerzas, sin recompilar.
for reparto in static dynamic,64; do
    nombre=${reparto%%,*}
    OMP_SCHEDULE=$reparto CUADROS=20 ./c_omp/bh_omp --input "$CLUSTERS" --steps 3000 --dt $DT \
        --workers "$HILOS" --out salida/visor/omp_clusters_$nombre
    OMP_SCHEDULE=$reparto CUADROS=10 ./c_omp/bh_omp --input "$CORNER" --steps 1000 --dt $DT \
        --workers "$HILOS" --out salida/visor/omp_corner_$nombre
done

# MPI: solo si ya se aplicó visor/mpi_cuadros.patch (git apply visor/mpi_cuadros.patch).
# -x CUADROS pasa la variable a todos los rangos: todos deben saber en qué paso se graba.
if grep -q grabar_cuadro mpi/bh_mpi.py; then
    for particion in espacio cantidad; do
        CUADROS=10 mpirun -x CUADROS -n 4 $PY mpi/bh_mpi.py --input "$CORNER" --steps 300 --dt $DT \
            --particion $particion --out salida/visor/mpi_corner_$particion
    done
fi

ls -lh salida/visor/*_cuadros.bin
echo "Abre visor/visor.html (doble clic en Windows) y arrastra dos .bin, uno por panel."
