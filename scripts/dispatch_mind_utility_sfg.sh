#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Keep room for the in-memory corpus and validation/test buffers per process.
read -ra candidates <<< "${GPU_ORDER:-2 4 3 0 5 6 1}"
ram_per_job_kib=$(( ${RAM_PER_JOB_GIB:-55} * 1024 * 1024 ))
ram_reserve_kib=$(( ${RAM_RESERVE_GIB:-47} * 1024 * 1024 ))
max_parallel="${MAX_PARALLEL:-4}"
min_gpu_mib="${MIN_GPU_MIB:-8192}"
poll="${DISPATCH_POLL_SECONDS:-60}"

jobs=(UtilitySFGDCNv2:1 UtilitySFGDCNv2:2 UtilitySFGDeepFM:1 UtilitySFGDeepFM:2 UtilitySFGFM:1 UtilitySFGFM:2)
declare -A pids=() states=() labels=()
next=0
status=0

log() { printf '[%s] %s\n' "$(date '+%F %T %z')" "$*"; }

job_rss_kib() {
	ps -e -o pid=,ppid=,rss=,comm= | awk -v root="$1" '
		{ parent[$1]=$2; rss[$1]=$3; cmd[$1]=$4 }
		END {
			for (pid in parent) {
				if (cmd[pid] !~ /^python/) continue
				for (p=pid; p in parent && p>1; p=parent[p]) {
					if (p==root) { total+=rss[pid]; break }
				}
			}
			printf "%.0f\n", total
		}'
}

while (( next < ${#jobs[@]} || ${#pids[@]} > 0 )); do
	reserved=0
	for gpu in "${!pids[@]}"; do
		pid="${pids[$gpu]}"
		if ! kill -0 "${pid}" 2>/dev/null; then
			if wait "${pid}"; then
				log "Finished ${labels[$gpu]} on GPU ${gpu}."
			else
				log "Failed ${labels[$gpu]} on GPU ${gpu}; check its log."
				status=1
			fi
			unset 'pids[$gpu]' 'states[$gpu]' 'labels[$gpu]'
		elif [[ "${states[$gpu]}" == loading ]]; then
			rss="$(job_rss_kib "${pid}")"
			if (( rss >= 40 * 1024 * 1024 )); then
				states[$gpu]=running
			else
				reserved=$(( reserved + ram_per_job_kib - rss ))
			fi
		fi
	done

	available="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
	while (( next < ${#jobs[@]} && ${#pids[@]} < max_parallel && available - reserved >= ram_per_job_kib + ram_reserve_kib )); do
		selected=''
		for gpu in "${candidates[@]}"; do
			[[ ! -v 'pids[$gpu]' ]] || continue
			free="$(nvidia-smi -i "${gpu}" --query-gpu=memory.free --format=csv,noheader,nounits)" || continue
			if [[ "${free}" =~ ^[0-9]+$ ]] && (( free >= min_gpu_mib )); then
				selected="${gpu}"
				break
			fi
		done
		[[ -n "${selected}" ]] || break
		IFS=: read -r model seed <<< "${jobs[next]}"
		log "Starting ${model} seed ${seed} on GPU ${selected} (${free} MiB free)."
		GPUS="${selected}" MAX_JOBS=1 DATASETS=MINDCTR SEEDS="${seed}" MODELS="${model}" \
			WAIT_FOR_IDLE=0 UPDATE_CSV=1 SAVE_FINAL_RESULTS=0 EXTRA_ARGS='--num_workers 0' \
			bash scripts/run_utility_sfg_ctr_rechorus.sh >> "log/mind_parallel_${model}_seed${seed}.log" 2>&1 &
		pids[$selected]=$!
		states[$selected]=loading
		labels[$selected]="${model}:seed${seed}"
		next=$(( next + 1 ))
		reserved=$(( reserved + ram_per_job_kib ))
	done
	if (( next < ${#jobs[@]} || ${#pids[@]} > 0 )); then
		sleep "${poll}"
	fi
done
exit "${status}"
