#!/bin/bash
#SBATCH --job-name=nlp_casus
#SBATCH --output=logs/nlp_%j.out
#SBATCH --error=logs/nlp_%j.err
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -u
cd "$SLURM_SUBMIT_DIR"

source ~/venvs/nlp/bin/activate

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

mkdir -p uitgevoerd

# !!! Volgorde is belangrijk !!!
# Les 4 gebruikt data uit les 1 t/m 3.
for les in les1 les2 les3 les4; do
    echo "=== $les gestart: $(date)"
    jupyter nbconvert --to notebook --execute "$les.ipynb" \
        --output-dir uitgevoerd \
        --allow-errors \
        --ExecutePreprocessor.timeout=-1 \
        --ExecutePreprocessor.kernel_name=python3
    jupyter nbconvert --to html "uitgevoerd/$les.ipynb"
    echo "=== $les klaar: $(date)"
done

echo "=== cellen met een fout:"
grep -l '"output_type": "error"' uitgevoerd/*.ipynb || echo "geen"