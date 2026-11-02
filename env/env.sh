# Source this in every shell / sbatch script:  source /w/20262/mnonna/env.sh [ml]
export W=/w/20262/mnonna
ENV_NAME=${1:-ml}
# Activate first: re-activating a venv resets PATH, so tool paths go after.
[ -f $W/env/$ENV_NAME/bin/activate ] && source $W/env/$ENV_NAME/bin/activate
export PATH=$W/tools/bin:$W/tools/google-cloud-sdk/bin:$PATH
export UV_CACHE_DIR=$W/cache/uv PIP_CACHE_DIR=$W/cache/pip XDG_CACHE_HOME=$W/cache
export UV_PYTHON_INSTALL_DIR=$W/tools/python
export CLOUDSDK_CONFIG=$W/tools/gcloud-config
export CLOUDSDK_PYTHON=/usr/bin/python3
export WOMD_DIR=$W/data/womd
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # let JAX and PyTorch share the GPU
export TF_CPP_MIN_LOG_LEVEL=2
export WOMD_RAW=$W/data/womd/v1_1_0
