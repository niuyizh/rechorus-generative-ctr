#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU CTR reproduction script for SFG in ReChorus.
# Usage:
#   bash scripts/run_sfg_ctr_rechorus.sh
# Optional:
#   GPUS=1,2,3,4 DATASETS="ML_1MCTR MINDCTR" SEEDS="0 1 2" bash scripts/run_sfg_ctr_rechorus.sh
#   GPUS=1,2,3,4,5,6 SEEDS="0 1 2" bash scripts/run_sfg_ctr_rechorus.sh
#   GPUS=2,4,5,6 SEEDS="1 2" SAVE_FINAL_RESULTS=0 EXTRA_ARGS="--num_workers 0" bash scripts/run_sfg_ctr_rechorus.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${ROOT_DIR}/src"
DATA_DIR="${ROOT_DIR}/data"
GPUS="${GPUS:-${GPU_LIST:-1,2,3,4}}"
DATASETS="${DATASETS:-ML_1MCTR MINDCTR}"
SEEDS="${SEEDS:-0}"
MODELS="${MODELS:-FM DeepFM DCNv2 SFGFM SFGDeepFM SFGDCNv2 SFGPaperFM}"
SAVE_FINAL_RESULTS="${SAVE_FINAL_RESULTS:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"

set -f

IFS=',' read -r -a GPU_IDS <<< "${GPUS}"
MAX_JOBS="${MAX_JOBS:-${#GPU_IDS[@]}}"
if [[ ! "${MAX_JOBS}" =~ ^[1-9][0-9]*$ ]] || (( MAX_JOBS > ${#GPU_IDS[@]} )); then
	echo 'MAX_JOBS must be between 1 and the number of GPU IDs.' >&2
	exit 2
fi

check_dataset() {
	local dataset="$1"
	for split in train dev test; do
		if [[ ! -f "${DATA_DIR}/${dataset}/${split}.csv" ]]; then
			echo "Missing ${DATA_DIR}/${dataset}/${split}.csv"
			echo "Build it first with the notebook under data/MovieLens_1M or data/MIND_Large."
			exit 1
		fi
	done
}

run_job() {
	local gpu="$1"
	local dataset="$2"
	local seed="$3"
	local model="$4"
	shift 4

	cd "${SRC_DIR}"
	echo "[GPU ${gpu}] dataset=${dataset} seed=${seed} model=${model}"
	"${PYTHON_BIN}" main.py \
		--gpu "${gpu}" \
		--model_name "${model}" \
		--model_mode CTR \
		--dataset "${dataset}" \
		--path ../data/ \
		--num_neg 0 \
		--batch_size 1024 \
		--eval_batch_size 1024 \
		--metric AUC,Log_loss \
		--include_item_features 1 \
		--include_situation_features 1 \
		--loss_n BCE \
		--random_seed "${seed}" \
		--save_final_results "${SAVE_FINAL_RESULTS}" \
		${EXTRA_ARGS} \
		"$@"
}

for dataset in ${DATASETS}; do
	check_dataset "${dataset}"
done

jobs_to_run=()
for dataset in ${DATASETS}; do
	for seed in ${SEEDS}; do
		if [[ "${dataset}" == "ML_1MCTR" ]]; then
			declare -a commands=(
				"FM --lr 1e-3 --l2 1e-4 --emb_size 64"
				"DeepFM --lr 1e-3 --l2 1e-4 --dropout 0.2 --layers [512,128] --emb_size 64"
				"DCNv2 --lr 1e-3 --l2 1e-4 --layers [256,256,256] --cross_layer_num 3 --mixed 0 --structure parallel --low_rank 64 --expert_num 1 --reg_weight 2.0 --emb_size 64"
				"SFGFM --lr 1e-3 --l2 1e-4 --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
				"SFGPaperFM --lr 1e-3 --l2 1e-4 --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
				"SFGDeepFM --lr 1e-3 --l2 1e-4 --dropout 0.2 --layers [512,128] --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
				"SFGDCNv2 --lr 1e-3 --l2 1e-4 --layers [256,256,256] --cross_layer_num 3 --mixed 0 --structure parallel --low_rank 64 --expert_num 1 --reg_weight 2.0 --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
			)
		else
			declare -a commands=(
				"FM --lr 5e-4 --l2 0 --emb_size 64"
				"DeepFM --lr 5e-4 --l2 0 --dropout 0.2 --layers [512,64] --emb_size 64"
				"DCNv2 --lr 2e-3 --l2 0 --layers [256,256,256] --cross_layer_num 3 --mixed 1 --structure stacked --low_rank 64 --expert_num 2 --reg_weight 2.0 --emb_size 64"
				"SFGFM --lr 5e-4 --l2 0 --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
				"SFGPaperFM --lr 5e-4 --l2 0 --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
				"SFGDeepFM --lr 5e-4 --l2 0 --dropout 0.2 --layers [512,64] --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
				"SFGDCNv2 --lr 2e-3 --l2 0 --layers [256,256,256] --cross_layer_num 3 --mixed 1 --structure stacked --low_rank 64 --expert_num 2 --reg_weight 2.0 --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
			)
		fi

		for command in "${commands[@]}"; do
			read -r model rest <<< "${command}"
			if [[ " ${MODELS} " == *" ${model} "* ]]; then
				jobs_to_run+=("${dataset} ${seed} ${model} ${rest}")
			fi
		done
	done
done

if (( ${#jobs_to_run[@]} == 0 )); then
	echo 'No jobs match MODELS.' >&2
	exit 2
fi

if (( MAX_JOBS == 1 )); then
	for job in "${jobs_to_run[@]}"; do
		( run_job "${GPU_IDS[0]}" ${job} )
	done
else
	pids=()
	for (( slot = 0; slot < MAX_JOBS; slot++ )); do
		(
			for (( idx = slot; idx < ${#jobs_to_run[@]}; idx += MAX_JOBS )); do
				( run_job "${GPU_IDS[slot]}" ${jobs_to_run[idx]} )
			done
		) &
		pids+=("$!")
	done
	status=0
	for pid in "${pids[@]}"; do
		wait "${pid}" || status=1
	done
	(( status == 0 )) || exit "${status}"
fi
set +f
echo "All SFG CTR jobs finished. Logs are under ${ROOT_DIR}/log/."
