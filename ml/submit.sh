#!/usr/bin/env bash
# Submit from the private project root: sbatch ml/submit.sh CONFIG RUN_DIRECTORY
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:35:00
#SBATCH --signal=TERM@120
#SBATCH --nice=100
set -euo pipefail
config=$1
run=$2
shift 2
mkdir -p "$run"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export SPOTIFIXER_COMMIT="${SPOTIFIXER_COMMIT:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}"
python=.venv/bin/python
$python -c 'import shutil; from pathlib import Path; root=Path.cwd(); size=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()); assert size < 60*1024**3, "Project over 60 GiB"; assert shutil.disk_usage(root).free > 100*1024**3, "Scratch free below 100 GiB"'
nvidia-smi --id="${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 1 > "$run/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
srun --unbuffered "$python" -m ml.train --config "$config" --run-dir "$run" "$@"
