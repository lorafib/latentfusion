# Installing Fus3D on a Slurm cluster

For simplicity [README.md](README.md) assumes one machine with GPU(s), network access, and a
CUDA toolkit. This is the extended setup if you share (some of) our restrictions:

1. Our compute nodes cannot reach GitHub, PyPI, or Hugging Face.
2. Our login nodes don't have a GPU. Native extensions
   are built for the architecture of the allocated card, and offscreen
   rendering needs a real GPU.

Set these once per shell; the rest of the document uses them:


## 1. Environment and sources (login node)

```bash
export FUS3D_ROOT=/path/to/fus3d              # this checkout
export CONDA_ENV=/path/to/conda_envs/fus3d    # environment prefix
export FUS3D_CACHE=/path/to/checkpoints       # where hf and torch_hub cache live (only need if changed from default)

cd "${FUS3D_ROOT}"
git submodule update --init --recursive

source ~/miniconda3/etc/profile.d/conda.sh   # if conda is not already on PATH
conda create -p "${CONDA_ENV}" python=3.10 -y
conda activate "${CONDA_ENV}"
pip install --upgrade pip
pip install -r requirements.txt
```

### Compilers in the environment

The cluster toolchain might mismatch than what CUDA 12.8 and the native
extensions want, so install the compilers into the environment rather than
relying on the system ones:

```bash
conda install -y -c conda-forge gcc_linux-64=14.3.0 gxx_linux-64=14.3.0 cmake ninja
```

This gives `${CONDA_ENV}/bin/x86_64-conda-linux-gnu-{gcc,g++}`, which every
build step below is pointed at explicitly.

CUDA 12.8 can be installed into the conda environment (see README.md) or directly loaded:
```bash
module load cuda/12.8.1
```

<!-- ### Offscreen rendering

If the environment ends up with the conda `libglvnd` and `libopengl` packages
(the CUDA metapackage pulls them in), remove them. The system `libEGL` and
conda's `libGLdispatch` are then two separate dispatch tables, and pyrender
builds a context that renders nothing:

```bash
conda remove --force-remove -y -p "${CONDA_ENV}" libglvnd libopengl
``` -->

## 2. nvblox (optional): configure on a login node, build on a GPU node

Skip this whole section unless you need TSDF fusion — see the nvblox note in
[README.md](README.md) for what depends on it.

nvblox downloads gflags, glog, gtest, benchmark, sqlite3, and stdgpu with CMake
`FetchContent` **at configure time** while the nvblox itself needs a GPU OR at least needs to know the GPU architecture a priori.

### Configure (login node, needs network)

```bash
cd "${FUS3D_ROOT}"
module load cuda/12.8.1
conda activate "${CONDA_ENV}"

export NVBLOX_DIR="${FUS3D_ROOT}/dep/nvblox"
export CUDACXX="$(command -v nvcc)"   # from the cuda module; the env has no nvcc
export CUDAHOSTCXX="${CONDA_ENV}/bin/x86_64-conda-linux-gnu-g++"
export CC="${CONDA_ENV}/bin/x86_64-conda-linux-gnu-gcc"
export CXX="${CUDAHOSTCXX}"

cmake --fresh -S "${NVBLOX_DIR}" -B "${NVBLOX_DIR}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DBUILD_PYTORCH_WRAPPER=ON \
  -DBUILD_RENDERER=OFF \
  -DBUILD_TESTING=OFF \
  -DBUILD_BENCHMARKS=OFF \
  -DCMAKE_CUDA_COMPILER="${CUDACXX}" \
  -DCMAKE_CXX_COMPILER="${CXX}" \
  -DCMAKE_PREFIX_PATH="${CONDA_ENV}/lib/python3.10/site-packages/torch/;${CONDA_ENV};${CONDA_ENV}/lib"
```

Note:
- `CMAKE_CUDA_ARCHITECTURES=80` targets A100. Use the value matching your card.
- `nvcc` and the host compiler come from the environment while the CUDA
  libraries come from the module. Mixing them the other way round failed in our case.


### Build (GPU node WITH CUDA available)

```bash
salloc --gres=gpu:a100:1 --time=01:59:00

export FUS3D_ROOT=/path/to/fus3d              # this checkout
export CONDA_ENV=/path/to/conda_envs/fus3d    # environment prefix
export FUS3D_CACHE=/path/to/checkpoints       # hf and torch_hub cache path, if not default path in use

module load cuda/12.8.1
conda activate "${CONDA_ENV}"
cd "${FUS3D_ROOT}"

export NVBLOX_DIR="${FUS3D_ROOT}/dep/nvblox"
export TORCH_CUDA_ARCH_LIST="8.0"
cmake --build "${FUS3D_ROOT}/dep/nvblox/build" --target py_nvblox -j "${SLURM_CPUS_PER_TASK:-8}"


pip install -e "${NVBLOX_DIR}/nvblox_torch"
```

## 3. Remaining extensions (GPU node)

Inside the same allocation:

```bash
export PYTHONPATH="${FUS3D_ROOT}:${PYTHONPATH}"
export TORCH_CUDA_ARCH_LIST="8.0"

pip install --no-build-isolation -e src/loss/earth_mover_dist
(cd src/loss/chamfer/chamfer3D && python setup.py install)
```

Match `TORCH_CUDA_ARCH_LIST` to the allocated card — `8.0` for A100, and a
different value for anything else.

## 4. Pretrained weights on an offline cluster

Fus3D loads third-party weights from Hugging Face by repo id, each pinned to a
revision so an upstream re-upload cannot silently change the weights underneath
a run. On a machine with network access nothing needs doing; the files download
on first use.

| repo id | revision | file(s) | used by |
| --- | --- | --- | --- |
| `facebook/VGGT-1B` | `860abec7` | `config.json`, `model.safetensors` | VGGT backbone |
| `microsoft/TRELLIS-image-large` | `25e0d31f` | `ckpts/ss_dec_conv3d_16l8_fp16.*` | voxel upsampler |


Do not rewrite these repo ids into local paths. Populate a shared cache once
from a node with network access:

```bash
export HF_HOME="${FUS3D_CACHE}/huggingface_cache"

hf download facebook/VGGT-1B \
  --revision 860abec7937da0a4c03c41d3c269c366e82abdf9 \
  config.json model.safetensors
hf download microsoft/TRELLIS-image-large \
  --revision 25e0d31ffbebe4b5a97464dd851910efc3002d96 \
  ckpts/ss_dec_conv3d_16l8_fp16.json ckpts/ss_dec_conv3d_16l8_fp16.safetensors 

# Not needed, but deprecated parts of the code would aslo download these
hf download microsoft/TRELLIS-image-large \
  ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.json \
  ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors
hf download JianyuanWang/skyseg \
  --revision 3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f skyseg.onnx
```

In slurm jobs export:

```bash
export HF_HOME="${FUS3D_CACHE}/huggingface_cache" # alternativley you can change the default hugging face path
export HF_HUB_OFFLINE=1 # missing checkpoint in the cache will immediatlely crash
export TORCH_HOME="${FUS3D_CACHE}/torch_hub" # alternativley you can change the default torch_hub path
```

## 5. Test Run (on Multi-GPU nodes)

```bash
salloc --gres=gpu:a100:4 --time=01:59:00      # alloc 4 GPUs

export FUS3D_ROOT=/path/to/fus3d              # this checkout
export CONDA_ENV=/path/to/conda_envs/fus3d    # environment prefix
export FUS3D_CACHE=/path/to/checkpoints       # shared weight cache

module load cuda/12.8.1
conda activate "${CONDA_ENV}"
cd "${FUS3D_ROOT}"
export PYTHONPATH="${FUS3D_ROOT}:${PYTHONPATH}"
export HF_HOME="${FUS3D_CACHE}/huggingface_cache"
export HF_HUB_OFFLINE=1

# set trainer.num_nodes needs to match number of available GPUs
python src/main.py trainer.num_nodes=4 +experiment=test_config_sdf_only_final_objaverse
```
