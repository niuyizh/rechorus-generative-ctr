#!/usr/bin/env bash
set -euo pipefail

# Utility-aware SFG CTR runner.
# Example:
#   GPUS=7 MAX_JOBS=1 DATASETS="ML_1MCTR MINDCTR" SEEDS="0 1 2" \
#     SAVE_FINAL_RESULTS=0 EXTRA_ARGS="--num_workers 0" \
#     bash scripts/run_utility_sfg_ctr_rechorus.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${ROOT_DIR}/src"
DATA_DIR="${ROOT_DIR}/data"
GPUS="${GPUS:-${GPU_LIST:-7}}"
DATASETS="${DATASETS:-ML_1MCTR MINDCTR}"
SEEDS="${SEEDS:-0 1 2}"
MODELS="${MODELS:-UtilitySFGFM UtilitySFGDeepFM UtilitySFGDCNv2}"
SAVE_FINAL_RESULTS="${SAVE_FINAL_RESULTS:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
UTILITY_GATE_HIDDEN="${UTILITY_GATE_HIDDEN:-32}"
WAIT_FOR_IDLE="${WAIT_FOR_IDLE:-0}"
UPDATE_CSV="${UPDATE_CSV:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

set -f
IFS=',' read -r -a GPU_IDS <<< "${GPUS}"
MAX_JOBS="${MAX_JOBS:-${#GPU_IDS[@]}}"
if [[ ! "${MAX_JOBS}" =~ ^[1-9][0-9]*$ ]] || (( MAX_JOBS > ${#GPU_IDS[@]} )); then
	echo 'MAX_JOBS must be between 1 and the number of GPU IDs.' >&2
	exit 2
fi
if [[ "${WAIT_FOR_IDLE}" == 1 && "${MAX_JOBS}" != 1 ]]; then
	echo 'WAIT_FOR_IDLE=1 requires MAX_JOBS=1.' >&2
	exit 2
fi

check_dataset() {
	local dataset="$1"
	for split in train dev test; do
		if [[ ! -f "${DATA_DIR}/${dataset}/${split}.csv" ]]; then
			echo "Missing ${DATA_DIR}/${dataset}/${split}.csv"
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
		--utility_gate_hidden "${UTILITY_GATE_HIDDEN}" \
		${EXTRA_ARGS} \
		"$@"
}

wait_for_idle_gpu() {
	local gpu="$1" active
	while :; do
		active="$(nvidia-smi --id="${gpu}" --query-compute-apps=pid --format=csv,noheader,nounits)" || return 1
		if [[ -z "${active}" ]]; then
			return 0
		fi
		printf '[%s] GPU %s busy; waiting %s seconds.\n' "$(date '+%F %T %z')" "${gpu}" "${IDLE_POLL_SECONDS:-60}"
		sleep "${IDLE_POLL_SECONDS:-60}"
	done
}

run_and_collect() {
	local status=0
	if [[ "${WAIT_FOR_IDLE}" == 1 ]]; then
		wait_for_idle_gpu "$1" || return 1
	fi
	( run_job "$@" ) || status=$?
	if [[ "${UPDATE_CSV}" == 1 ]]; then
		( cd "${ROOT_DIR}" && flock log/.utility_sfg_summary.lock "${PYTHON_BIN}" scripts/summarize_utility_sfg_results.py ) || return 1
	fi
	if (( status != 0 )); then
		printf '[GPU %s] dataset=%s seed=%s model=%s failed (exit %s).\n' "$1" "$2" "$3" "$4" "${status}" >&2
	fi
	return "${status}"
}

for dataset in ${DATASETS}; do
	check_dataset "${dataset}"
done

jobs_to_run=()
for dataset in ${DATASETS}; do
	for seed in ${SEEDS}; do
		if [[ "${dataset}" == "ML_1MCTR" ]]; then
			declare -a commands=(
				"UtilitySFGFM --lr 1e-3 --l2 1e-4 --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
				"UtilitySFGDeepFM --lr 1e-3 --l2 1e-4 --dropout 0.2 --layers [512,128] --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
				"UtilitySFGDCNv2 --lr 1e-3 --l2 1e-4 --layers [256,256,256] --cross_layer_num 3 --mixed 0 --structure parallel --low_rank 64 --expert_num 1 --reg_weight 2.0 --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
			)
		else
			declare -a commands=(
				"UtilitySFGFM --lr 5e-4 --l2 0 --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
				"UtilitySFGDeepFM --lr 5e-4 --l2 0 --dropout 0.2 --layers [512,64] --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
				"UtilitySFGDCNv2 --lr 2e-3 --l2 0 --layers [256,256,256] --cross_layer_num 3 --mixed 1 --structure stacked --low_rank 64 --expert_num 2 --reg_weight 2.0 --emb_size 64 --sfg_activation relu --sfg_gamma 1.0 --sfg_concat 1"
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
		run_and_collect "${GPU_IDS[0]}" ${job}
	done
else
	pids=()
	for (( slot = 0; slot < MAX_JOBS; slot++ )); do
		(
			for (( idx = slot; idx < ${#jobs_to_run[@]}; idx += MAX_JOBS )); do
				run_and_collect "${GPU_IDS[slot]}" ${jobs_to_run[idx]}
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
echo "All Utility SFG CTR jobs finished. Logs are under ${ROOT_DIR}/log/."
