# barnes-hut-parallel

Gravitational N-body simulation with the Barnes-Hut algorithm, parallelized four ways: Python multiprocessing, MPI (mpi4py), C with OpenMP, and CUDA. Includes a shared verifier, scaling benchmarks, and per-phase GPU timings.

Final project for *Programación Concurrente y Distribuida* (Concurrent and Distributed Programming), Universidad de Caldas, 2026-2. Code comments and the other documents are in Spanish.

## Results

200,000 particles (uniform distribution), 20 steps, θ = 0.5, on a laptop with an Intel i7-11800H (8 cores, 16 threads):

| Version | Sequential | Best time | Workers | Speedup |
| --- | --- | --- | --- | --- |
| Python multiprocessing (shared tree) | 28.3 s | 5.10 s | 16 processes | **5.55×** |
| MPI (mpi4py) | 28.3 s | 6.28 s | 16 ranks | **4.51×** |
| C + OpenMP | 45.5 s | 8.08 s | 16 threads | **5.63×** |

How it scales (speedup):

| Workers | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| multiprocessing | 1.03 | 1.86 | 3.13 | 4.25 | 5.55 | 5.42 |
| MPI | 1.01 | 1.72 | 2.65 | 3.58 | 4.51 | 3.26 |
| OpenMP | 1.03 | 1.79 | 2.93 | 4.50 | 5.63 | 5.49 |

![Total time, speedup, efficiency and Karp-Flatt metric for 200,000 particles](results/demo_pc/conjunta_N200000_escalado.png)

How to read these numbers:

- Each version is compared with its own sequential program: Python compiled with Numba (28.3 s) or C (45.5 s). The Python baseline and the OpenMP times are averages of 3 runs; the others are single runs.
- The multiprocessing version parallelizes only the force calculation (the tree walk), because it takes about 96% of the sequential time. Each process writes its own rows, so no locks are needed.
- Beyond 8 workers the gain is small: the extra ones share physical cores. With 32 there are more workers than hardware threads, and every version gets slower.
- MPI scales worse because rank 0 gathers, sorts and redistributes the particles on every step.

The CUDA version ran on a different machine (Google Colab, Tesla T4), so it is not in the table. The same simulation takes about 2.3 s there, not counting the time to read the input file. Sorting the particles makes its tree walk 3.6 times faster (1.77 s instead of 6.28 s).

Full measurements: [`results/demo_pc/`](results/demo_pc/README.md), [`results/omp/`](results/omp) and [`results/cuda/`](results/cuda).

## What it does

N point particles attract each other through gravity (G = 1, softened by ε). Each time step:

1. Build an **octree** over all particles; every cell stores its total mass and center of mass.
2. Compute the force on each particle by walking the tree: a cell that is far enough away (cell size / distance < θ) is treated as a single particle at its center of mass. This cuts the cost from O(N²) to O(N log N).
3. Update velocities and positions with the **leapfrog** (kick-drift-kick) integrator.

N ranges from 20,000 to 200,000 particles.

## Implementations

| Folder | Version | Parallelization challenge | Owner |
| --- | --- | --- | --- |
| `py_mp/` | Python + multiprocessing | Share or rebuild the tree across processes (shared memory vs. local rebuild, decided by measurement) | Samuel |
| `mpi/` | Python + mpi4py | Partition space with a Morton curve; each rank receives only the remote tree branches it needs | Samuel |
| `c_omp/` | C + OpenMP | Lock-free parallel tree construction from Morton order; load balancing across threads | Sebastian |
| `cuda/` | CUDA (Google Colab, T4) | Flattened tree, sorted particles, recursion-free traversal, low warp divergence | Sebastian |

Shared code lives in `common/` (input generator, verifier, benchmark scripts), `py_core/` (sequential Python tree) and `c_core/` (sequential flattened tree in C). `visor/` replays a recorded simulation in the browser, colored by the worker that computed each force.

## How to run

On Linux or WSL2, with Python 3, GCC, Make and Open MPI installed (on Ubuntu: `sudo apt install build-essential python3-venv openmpi-bin libopenmpi-dev`). On WSL2, clone inside the Linux disk (`~/`), not under `/mnt/c`, where reading the input is about 35 times slower.

```bash
git clone https://github.com/samurestrepo/barnes-hut-parallel.git
cd barnes-hut-parallel
python3 -m venv .venv && source .venv/bin/activate
pip install numpy numba mpi4py matplotlib

# Input data and output folder
python common/gen.py --dist uniform --n 20000 --seed 42
mkdir -p salida
```

Run any version. They share the same basic options:

```bash
# Python, sequential
python py_core/bh_core.py --input data/uniform_N20000_s42.txt --steps 20 --out salida/seq

# Python multiprocessing
python py_mp/bh_mp.py --tree shared --workers 4 --input data/uniform_N20000_s42.txt --steps 20 --out salida/mp

# MPI (on Windows with MS-MPI, use: mpiexec -n 4)
mpirun --oversubscribe -n 4 python mpi/bh_mpi.py --input data/uniform_N20000_s42.txt --steps 20 --out salida/mpi

# C, sequential and OpenMP
make -C c_core && make -C c_omp
./c_core/bh --input data/uniform_N20000_s42.txt --steps 20 --out salida/c
./c_omp/bh_omp --workers 4 --input data/uniform_N20000_s42.txt --steps 20 --out salida/omp
```

Each run writes its time per phase to `salida/<name>_times.csv`. The first Python run takes longer to start because Numba compiles the code.

To reproduce the results above, generate the input with `--n 200000`. For CUDA, open [`cuda/bh_cuda.ipynb`](cuda/bh_cuda.ipynb) in Google Colab with a T4 GPU.

## Correctness

A version is correct when its accelerations match an O(N²) direct sum on small N within the error expected for its θ, its trajectory matches a direct integration, and total energy is conserved within tolerance. `common/verify.py` checks all of this for every version:

```bash
python common/verify.py correr --cmd "python py_mp/bh_mp.py --tree shared" --workers 4
python common/verify.py correr --cmd "mpirun --oversubscribe -n 4 python mpi/bh_mpi.py"
python common/verify.py correr --cmd "./c_omp/bh_omp" --workers 4
```

## Input format

Plain text, N rows × 7 columns: `x y z vx vy vz m`. `common/gen.py` generates three distributions: `uniform`, `clusters` and `corner` (95% of the particles packed in one corner, to stress load balancing).

## Authors and contributions

- **Samuel Restrepo Ramírez:** shared tools (`common/`), sequential Python tree, multiprocessing and MPI versions.
- **Juan Sebastian Molina:** sequential C tree, OpenMP and CUDA versions, and the simulation viewer.

Built with Claude Code under our direction: the design, the decisions and the verification criteria are ours.
