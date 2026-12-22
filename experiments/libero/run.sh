#!/usr/bin/env bash
# Run from a local checkout, with Docker Desktop or Docker Engine available.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
input_mount=()
if [[ "${1:-}" == --verify-inputs ]]; then
    # Only a local camera-pair capture contains the two RGB decision tables.
    if [[ $# -ne 2 || ! -d "${2:-}" ]]; then
        echo 'Usage: bash experiments/libero/run.sh --verify-inputs <directory from --camera-pair>' >&2
        exit 2
    fi
    inputs=$(cd -P -- "$2" && pwd -P)
    if [[ "$inputs" == *,* || ! -f "$inputs/camera-pair.json" ]]; then
        echo 'Expected a local camera-pair directory with no comma in its path.' >&2
        exit 2
    fi
    for condition in canonical extra_180; do
        if [[ ! -s "$inputs/$condition/reset-00/decisions.parquet" ]]; then
            echo "Missing $condition decision inputs. Generate a fresh pair with --camera-pair." >&2
            exit 2
        fi
    done
    input_mount=(--mount "type=bind,src=$inputs,dst=/recorded,readonly")
fi
mkdir -p runs/libero/cache
output=$(mktemp -d "$root/runs/libero/run-XXXXXXXX")
echo "Logs and results are in $output"

run_libero_container() {
    image=faultline-libero:cpu-0.7.1
    docker version --format 'Docker server {{.Server.Os}}/{{.Server.Arch}}' || return 1
    docker build --progress=plain --tag "$image" - < experiments/libero/Dockerfile || return 1

    # Docker Desktop passes through a numeric UID with no matching passwd entry.
    # Keep the host file owner and give Python and Torch a usable cache identity.
    common=(--rm --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges
            -e USER=faultline -e LOGNAME=faultline -e TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor
            --mount "type=bind,src=$root/experiments/libero,dst=/experiment,readonly"
            --mount "type=bind,src=$root/runs/libero/cache,dst=/cache")

    # Give the downloader access to the public snapshots only. ACT uses local checkpoints.
    offline=("${common[@]}" --network none --shm-size 1g
             -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/src
             --mount "type=bind,src=$root/src,dst=/src,readonly"
             --mount "type=bind,src=$root/examples/libero,dst=/examples,readonly"
             --mount "type=bind,src=$output,dst=/output")
    if [[ "${1:-}" == --verify-inputs ]]; then
        offline+=("${input_mount[@]}")
    fi
    offline+=("$image" python)

    if [[ "${1:-}" == --act ]]; then
        shift
        docker run "${common[@]}" "$image" python /experiment/artifacts.py --assets-only || return 1
        docker run "${offline[@]}" /experiment/pair.py /output "$@"
    elif [[ "${1:-}" == --diagnose ]]; then
        docker run "${common[@]}" "$image" python /experiment/artifacts.py --assets-only || return 1
        docker run "${offline[@]}" /experiment/diagnose.py /examples /output/diagnostics.json
    elif [[ "${1:-}" == --verify-inputs ]]; then
        docker run "${common[@]}" "$image" python /experiment/artifacts.py || return 1
        docker run "${offline[@]}" /experiment/verify_inputs.py /recorded \
            --output /output/predictions.json
    else
        docker run "${common[@]}" "$image" python /experiment/artifacts.py || return 1
        docker run "${offline[@]}" /experiment/run.py "$@"
    fi
}

run_libero_container "$@" 2>&1 | tee "$output/run.log"
