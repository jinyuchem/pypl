#!/bin/bash
#SBATCH --job-name=NVD1A1
#SBATCH --output=job.out
#SBATCH --error=job.err
#SBATCH --time=8:30:00
#SBATCH --partition=gagalli-csl2
#SBATCH --account=pi-gagalli
#SBATCH --qos=gagalli-csl2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48

module load intel/19.1.1
module load intelmpi/2019.up7+intel-19.1.1
module load mkl/2020.up1
module load python/anaconda-2020.11

export I_MPI_PMI_LIBRARY=/software/slurm-current-$DISTARCH/lib/libpmi.so
export LD_LIBRARY_PATH=/software/python-anaconda-2020.11-el8-x86_64/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1

BINDIR=/project/gagalli/svillani/WEST-devel-origin/QEdir/bin

# mpirun -n 48 ${BINDIR}/pw.x -nb 4 < pw.in > pw.out
# mpirun -n 48 ${BINDIR}/wbse.x -nb 4 -i wbse.in > wbse.out
mpirun -n 48 ${BINDIR}/wbse.x -nb 4 -i wbse_nac42_force2.in > wbse_nac42_force2.out
mpirun -n 48 ${BINDIR}/wbse.x -nb 4 -i wbse_nac43_force3.in > wbse_nac43_force3.out
