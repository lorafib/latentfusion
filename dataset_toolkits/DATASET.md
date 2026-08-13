# Dataset Preparation

Our dataset preparation is based on the [TRELLIS Objaverse dataset](https://github.com/microsoft/TRELLIS/blob/main/DATASET.md)
This document describes how to build the Objaverse dataset used to produce the results of Fus3D.


Our objaverse dataset uses a deterministic fixed camera setup (each scene has the same camera poses).
For more details, see the the Appendix of our paper.
(We also added a variable-camera variant
(`render_varcam.py` --> `DatasetObjaverseVarCam`) is a different dataset with a different
`transforms.json` schema; it is *not* covered here.)

An example set can be downloaded from [here](https://faubox.rrze.uni-erlangen.de/getlink/fiRZVx9e64EbJquhaetuRg/).

---

## 1. Overview

| | |
|---|---|
| Source | ObjaverseXL, `sketchfab` subset of [TRELLIS-500K](https://huggingface.co/datasets/JeffreyXiang/TRELLIS-500K) |
| Assets total available | 168,307 (upstream, pre-filtered at aesthetic score ≥ 5.5) |
| Assets actually rendered | **17,150** |
| Views per scene | **24** |
| Resolution | 512 × 512 |
| Camera | fixed: radius 2, fov 40° (`0.6981` rad), Hammersley-distributed yaw/pitch, offset `(0.5, 0.5)` |
| Renderer | Blender 3.0.1, CYCLES |
| Scene normalization | by default, asset fit into the axis-aligned box `[-0.5, 0.5]³` |

Scene directories are named by their sha256 hash code.

### Per-scene directory (52 files)

```
<sha256>/
  000.png … 023.png              # RGBA, 512×512
  000_depth.png … 023_depth.png  # 16-bit grayscale, see below
  mesh.ply                       # raw Blender mesh export
  mesh_only_visible.ply          # carved to camera-visible triangles  <- loader needs this
  mesh_only_visible.json         # carving log
  transforms.json                # camera poses + metadata
```

`mesh.ply` is **not** read by either dataloader; only `mesh_only_visible.ply` is
(`trimesh.load(...)` in `getitem`). Keep `mesh.ply` only if you intend to re-run the
visibility carving.

### Depth encoding

Depth is a 16-bit PNG linearly mapped over the camera-space bounds of the normalized
bounding box. Because the radius is fixed at 2 and the box half-diagonal is `√3/2`,
those bounds are **constant across every frame and every scene**:

```
min = 2 - √3/2 = 1.1339745962155614
max = 2 + √3/2 = 2.8660254037844384
depth_metric = (png / 65535) * (max - min) + min
```

Constants are hardcoded in `DatasetObjaverse.load_depth`
(`render_varcam.py` would write per-frame bounds instead, and `DatasetObjaverseVarCam` reads them from `transforms.json`.)

### `transforms.json` schema

```jsonc
{
  "aabb":   [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
  "scale":  <float>,             // applied to normalize the asset
  "offset": [<x>, <y>, <z>],
  "frames": [
    {
      "file_path":        "000.png",
      "camera_angle_x":   0.6981317007977318,   // identical in all 24 frames
      "transform_matrix": [[...4×4 blender c2w...]],
      "depth": { "min": 1.1339745962155614, "max": 2.8660254037844384 }
    }
    // … 24 total
  ]
}
```

Note that the dataloader only reads `frames[0]['camera_angle_x']` and applies it to all views. (See `DatasetObjaverse.convert_intrinsics`)

---

## 2. The train/test split

The split covers exactly the 17,150 rendered scenes with, test split was a deterministic 1-in-100 selection:

| Split | Scenes | Rule |
|---|---|---|
| test | **171** | `sorted(all_scene_ids)[99::100]` |
| train | **16,979** | everything else |

Our split files can be downloaded [here](https://faubox.rrze.uni-erlangen.de/getlink/fiRZVx9e64EbJquhaetuRg/).

Which should eventually live in:
```
<DATA>/renders/splits/train_index.json   # ["000045aa…", …]  16979 entries
<DATA>/renders/splits/test_index.json    # ["0022ac9d…", …]    171 entries
```

<!-- Alternatively, regenerate by:

```bash
python - <<'EOF'
import json, os
root = "<DATA>/renders"
# The transforms.json test is what keeps the splits/ directory itself out of the
# listing -- it lives inside renders, since that is the dataset root.
ids = sorted(d for d in os.listdir(root)
             if os.path.isfile(os.path.join(root, d, "transforms.json")))
test = ids[99::100]
train = [i for i in ids if i not in set(test)]
os.makedirs(f"{root}/splits", exist_ok=True)
for name, chunk in (("train", train), ("test", test)):
    json.dump(chunk, open(f"{root}/splits/{name}_index.json", "w"), indent=2)
    print(name, len(chunk))
EOF
``` 

This reproduces the original 16,979 / 171 split bit-for-bit **provided the rendered set
is the same 17,150 scenes**: the rule depends on the sorted membership of the whole
set, so a different subset yields a different split.
-->

---

## 3. Setup (reproducing our subset) 

### Step 0: dependencies

```bash
. ./dataset_toolkits/setup.sh
```

`easydict` and `objaverse` are also listed in the repository `requirements.txt`. Blender
itself is downloaded automatically in step 3.

### Step 1: metadata

```bash
python dataset_toolkits/build_metadata.py ObjaverseXL --source sketchfab --output_dir $DATA
```

Pulls `ObjaverseXL_sketchfab.csv` from Hugging Face and writes `$DATA/metadata.csv`
(168,307 rows). Needs network access, so run it on a login node.

### Step 2: download


Either download the first 17,150-scenes by:


or convert the `*_split.json` files to a `split.csv` and run 

```bash
python dataset_toolkits/download.py ObjaverseXL --source sketchfab \
    --output_dir $DATA --instances $DATA/split.csv
```

`split.csv` (header + 17,150 ids) is just a newline-separated sha256-scene list.

Then merge the per-rank records into the metadata:

```bash
python dataset_toolkits/build_metadata.py ObjaverseXL --output_dir $DATA
```


### Step 3: render views

```bash
python dataset_toolkits/render.py ObjaverseXL \
    --output_dir $DATA \
    --num_views 24 \
    --blender_tmp_dir $TMPDIR \
    --world_size <N> --rank <M>
```

`--num_views 24` is what makes this actualy different from the original dataset, where the default is 150. Output lands in **`$DATA/renders/`**.
(`render.py` skips any scene that already has a `transforms.json`, so interrupted runs
resume cleanly.)

Then merge again:

```bash
python dataset_toolkits/build_metadata.py ObjaverseXL --output_dir $DATA
```

### Step 4: carve meshes to the visible set

`mesh.ply` contains geometry no camera ever sees. The loader needs the carved
`mesh_only_visible.ply`:

```bash
python dataset_toolkits/objaverse_visibility_filtering.py all $DATA/renders
```

`all <dir>` walks the directory for `mesh.ply`, writes `mesh_only_visible.ply` and a
`mesh_only_visible.json` log beside each one, and skips scenes where `mesh_only_visible.ply`  already
exists 

Test for a single scene:

```bash
python dataset_toolkits/objaverse_visibility_filtering.py <in.ply> <out.ply> <log.json>
```

A log records the carving outcome, e.g.:

```json
{ "input_mesh_watertight": false, "output_mesh_watertight": false,
  "input_mesh_num_tris": 2858, "subdivided_mesh_num_tris": 9980,
  "output_mesh_num_tris": 9922, "visibility_ratio": 0.994188376753507 }
```


### Step 5: move the split files

```
<DATA>/renders/splits/train_index.json   # ["000045aa…", …]  16979 entries
<DATA>/renders/splits/test_index.json    # ["0022ac9d…", …]    171 entries
```

### Step 6: point the config at it

```yaml
# config/dataset/objaverse.yaml
roots: [<DATA>/renders/]
```

Run a a train/ test script. 

A healthy run prints `Objaverse: test: loaded <N> scenes` / `Broken scenes: 0`.

---

## 5. How the original run was parallelized

For reference, the 17,150 scenes were rendered as a SLURM array over
`--world_size 1400`, one rank per array task:

```bash
python dataset_toolkits/render.py ObjaverseXL --output_dir ./trellis_objaverse \
    --num_views 24 --world_size 1400 --rank ${SLURM_ARRAY_TASK_ID}
```

---

## 6. Differences from the upstream TRELLIS toolkit

`dataset_toolkits/` is adapted from
[TRELLIS](https://github.com/microsoft/TRELLIS). Relative to upstream:

- **Dropped stages.** `voxelize.py`, `extract_feature.py`, `encode_ss_latent.py`,
  `encode_latent.py`, `stat_latent.py` and `render_cond.py` are removed: they serve
  TRELLIS' SLat generator, not Fus3D. Only metadata → download → render remains, plus
  the additions below. This also removes the dependency on the `trellis` package and on
  `torch` for dataset preparation.
- **`build_metadata.py` uses `open3d`** instead of `utils3d` to read voxel plys.
  Its `voxelized` / `feature_*` / `latent_*` columns are vestigial now that the encoding
  stages are gone.
- **`--blender_tmp_dir`** replaces the import-time `os.environ['TMPDIR']` read in the
  render variants, and is validated at startup (created if absent, checked for
  writability) instead of raising a `KeyError` on import.
- **Two render variants.** `render.py` is the original fixed-camera renderer that produced
  `renders_24`; `render_varcam.py` adds variable radius / fov / pitch and the
  `uniform`, `unordered`, `sequential` trajectory families. Each dispatches to its own
  Blender script (`blender_script/render.py` and `blender_script/render_varcam.py`) —
  the pairing matters, since the varcam Blender script requires a `trajectory_type`
  field the fixed-camera driver does not emit.
- **Depth and mesh export.** Rendering runs with `--save_depth --save_mesh`, which
  upstream does not do by default.
- **`objaverse_visibility_filtering.py`** (step 4) is new.

---
