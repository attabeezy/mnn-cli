#!/usr/bin/env bash
# Regenerate vendor/mnn from an upstream MNN git checkout: copy only the paths a
# CPU LLM build needs, then apply vendor/patches/*.patch in order.
#
#   scripts/sync-mnn.sh <path-to-MNN-git-checkout> [<commit>]   (commit defaults to HEAD)
set -euo pipefail

# Compute backends kept from source/backend/. The MVP builds only cpu + arm82; the rest are vendored so they
# are ready to switch on, but stay OFF in mnn-cli's build flags. cuda is left out: 74 MB, and its build
# downloads 3rd_party/cutlass, so it can't build from the vendored copy anyway.
BACKENDS=(
    cpu arm82                                   # MVP
    metal coreml                                # Apple GPU / Neural Engine
    opencl vulkan opengl                        # GPU on Android / Linux
    nnapi qnn hexagon hiai neuropilot rknn      # NPU / DSP (most need the vendor's SDK at build time)
    tensorrt musa                               # NVIDIA TensorRT, Moore Threads MUSA
)

# Paths copied from upstream. Everything else (apps, docs, demos, pymnn, ...) is left out.
ESSENTIAL=(
    CMakeLists.txt
    LICENSE.txt
    cmake
    include
    express
    schema/current
    schema/default
    source
    tools/cpp
    tools/audio
    tools/converter          # MNNConvert: `mnn convert` must use one built from this same source, since
                             # llmexport.py from master breaks with the older converter in the MNN pip wheel
    3rd_party/protobuf       # MNNConvert's ONNX parser
    3rd_party/flatbuffers
    3rd_party/half
    3rd_party/imageHelper
    3rd_party/rapidjson
    3rd_party/OpenCLHeaders  # opencl backend
    3rd_party/musa_compat    # musa backend
    transformers/llm/engine
    transformers/llm/export
)

# Removed again after copying, inside the paths above.
PRUNE=(
    source/jni
    source/internal
    transformers/llm/engine/ios
)

UPSTREAM=${1:?usage: $0 <path-to-MNN-git-checkout> [<commit>]}
REV=${2:-HEAD}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEST=$ROOT/vendor/mnn
PATCHES=$ROOT/vendor/patches

COMMIT=$(git -C "$UPSTREAM" rev-parse --verify "$REV^{commit}")
SUBJECT=$(git -C "$UPSTREAM" log -1 --format='%s' "$COMMIT")
DATE=$(git -C "$UPSTREAM" log -1 --format='%cs' "$COMMIT")

STAGE=$(mktemp -d "$ROOT/vendor/.sync.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT

echo "Exporting $COMMIT ($DATE) from $UPSTREAM"
git -C "$UPSTREAM" archive --format=tar "$COMMIT" -- "${ESSENTIAL[@]}" | tar -x -C "$STAGE"

for p in "${PRUNE[@]}"; do
    rm -rf "${STAGE:?}/$p"
done
for d in "$STAGE"/source/backend/*/; do
    name=$(basename "$d")
    keep=false
    for b in "${BACKENDS[@]}"; do [[ $name == "$b" ]] && keep=true; done
    $keep || rm -rf "$d"
done

for p in "$PATCHES"/*.patch; do
    echo "Applying $(basename "$p")"
    # The ceiling stops git from finding an enclosing repo, so `apply` patches the staged files directly.
    GIT_CEILING_DIRECTORIES=$(dirname "$STAGE") git -C "$STAGE" apply "$p"
done

cat > "$STAGE/UPSTREAM" <<EOF
repository: https://github.com/alibaba/MNN
commit: $COMMIT
date: $DATE
subject: $SUBJECT
backends: ${BACKENDS[*]}
patches: $(cd "$PATCHES" && ls -1 *.patch | tr '\n' ' ')
EOF

rm -rf "$DEST"
mv "$STAGE" "$DEST"
trap - EXIT
echo "vendor/mnn updated: $(du -sh "$DEST" | cut -f1)"
