#!/usr/bin/env bash
# Build the serving image from image/Dockerfile on every node: the vLLM v0.35.0 release image, the vLLM build that
# Mistral's fork is based on, the fork (Mistral5-NemoChonk-Preview @16916ca) on top, and a small patch that routes GB10
# (SM121) to the fork's Hopper/Triton kernels. No CUDA compiling. About 28 GB per node; the release image is downloaded
# once per node.
source "$(dirname "$0")/common.sh"
fail=0; pids=()
for n in "${NODES[@]}"; do
  { on "$n" "mkdir -p ~/$REMOTE_DIR/image" && rsync -a --delete -e "ssh ${SSH_OPTS[*]}" "$ROOT/image/" "$n:$REMOTE_DIR/image/" \
    && on "$n" "docker build -q -t $IMAGE ~/$REMOTE_DIR/image && docker image inspect $IMAGE --format '{{.Id}}' >/dev/null && echo built"; } > >(sed "s/^/[$n] /") 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ $fail = 0 ] || { echo "the image build failed on at least one node" >&2; exit 1; }
