#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/render_sdf_anim.py"

OUTPUT_DIR="/path/to/output/save_fus3d/00__sdf_eval_saves/full_pred_sdf"
SDF_ROOT="/path/to/test_feats3d"

scene_names=(
    "Objaverse_0b5c5f4ea0723832820226d4e0c2be1bb88f597f11b13508cce124e45bc1bbe1"
    "Objaverse_09c0a8378a2d37b17abdd385d1aeb870776ca808f41698507acf71524266e568"
    "Objaverse_0fd6c6a91934182c43256e56ff6f4d2fefac2b238bac15b72c0b35941a04f413"
    "Objaverse_193e54f0a6ff0cd54ee7bb1d3acefdd4f48fb20adbd30654bfd690eed053211c"
    "Objaverse_0b89f17b5ef9fef01e4f2bb17c2ccb1235aca531da986cf32c1e08db28efb944"
    "Objaverse_0c4f0ca2aed3e8f6aeded5781604094468038b5496b7a6a956c3bd0992073699"
    "Objaverse_03a6da73c1c64e3e4f13faaffa5fe0a5890ee7b3364658c9c2895726e6904804"
    "Objaverse_069afc69c2b3e0faccb8ef9c9879b0b8484cf460d5c3a64cc55c9ce08140b2b7"
    "Objaverse_094d44a09dcc209fe5d9c16cd8f5e792b2c402657cbcbdc6d0d5e6156e580838"
    "Objaverse_17b518983cb5cdaa180ae8fc85d999320beb127097cd489470b7d8bd8401f717"
    "Objaverse_15b777ebf653d9f0ea7a69345fa99a0f7e4cead7a7a2e72dc89a2a78c1fd49e4"
    "Objaverse_151ec56e8805b1e272a8105939298f63f08586f5b129168de2bfc1e2d64ffef2"
    "Objaverse_061d41c67c907928bd538e1769f165f4d8c9c49f64de1b4e78ae4eb97001cff4"
)

radii=(-1.0 1.0 0)
iso_amplitudes=("default" "0.3" "0.05")
orbit_heights=(1.0 0.0 -1.0)

for radius_x in "${radii[@]}"; do
for radius_y in "${radii[@]}"; do
  for iso_amplitude in "${iso_amplitudes[@]}"; do
    for orbit_height in "${orbit_heights[@]}"; do
      for scene_name in "${scene_names[@]}"; do
        output_file="${OUTPUT_DIR}/${scene_name}_radius_${radius_x}${radius_y}_iso_${iso_amplitude}_orbit_${orbit_height}.mp4"

        if [[ -f "${output_file}" ]]; then
            continue
        fi

        sdf_file="${SDF_ROOT}/${scene_name}/pred_sdf.pth"

        cmd=(
          python "${PYTHON_SCRIPT}"
          --output_file "${output_file}"
          --sdf-file "${sdf_file}"
          --radius_x "${radius_x}"
          --radius_y "${radius_y}"
          --orbit-height "${orbit_height}"
        )

        if [[ "${iso_amplitude}" != "default" ]]; then
          cmd+=(--iso-amplitude "${iso_amplitude}")
        fi

        "${cmd[@]}"
      done
    done
  done
done
done
