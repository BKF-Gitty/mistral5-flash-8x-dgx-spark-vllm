# syntax=docker/dockerfile:1.7
# Mistral 5 Flash on GB10 (SM121, aarch64) with Mistral's vLLM fork.
# After benjaminpetit/nemochonk-gb10 @ead53fb (Apache-2.0), with one change: that file starts from a vLLM *nightly*
# image, and vLLM deletes nightly images after about two weeks. This one starts from the v0.35.0 release image and
# installs the same nightly build as a package, which vLLM keeps.
FROM vllm/vllm-openai:v0.35.0-aarch64

# The vLLM build the fork is based on.
ARG VLLM_BASE_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
RUN pip install --no-cache-dir --no-deps \
  "https://wheels.vllm.ai/${VLLM_BASE_COMMIT}/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl"

# Mistral's fork, pinned.
ARG FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ADD https://github.com/mistral/Mistral5-NemoChonk-Preview.git#${FORK_COMMIT} /tmp/fork

# The fork's requirements, then the exact versions this recipe was measured with.
RUN pip install --no-cache-dir -r /tmp/fork/requirements/common.txt -r /tmp/fork/requirements/cuda.txt \
 && pip install --no-cache-dir --no-deps transformers==5.27.1 mistral_common==2.0.0rc1 nvidia-nccl-cu13==2.30.7 \
 && python3 -c "import torch; assert torch.__version__.startswith('2.14.0'), torch.__version__"

# The fork's Python code over the package; the compiled files stay.
RUN VLLM_DIR=$(python3 -c "import vllm,os;print(os.path.dirname(vllm.__file__))") \
 && cp -a /tmp/fork/vllm/. "$VLLM_DIR"/ && rm -rf /tmp/fork

# Route GB10 to the fork's Hopper/Triton kernels.
COPY patch_gb10.py /tmp/patch_gb10.py
RUN python3 /tmp/patch_gb10.py && rm /tmp/patch_gb10.py \
 && python3 -c "import vllm.models.mistral.mistral_large5.nvidia.model"
