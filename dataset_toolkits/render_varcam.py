import os
import json
import copy
import sys
import importlib
import argparse
import pandas as pd
from easydict import EasyDict as edict
from functools import partial
from subprocess import DEVNULL, call
from utils import sample_trajectory_views


BLENDER_LINK = 'https://download.blender.org/release/Blender3.0/blender-3.0.1-linux-x64.tar.xz'
BLENDER_DIRNAME = 'blender-3.0.1-linux-x64'


def _blender_path(blender_tmp_dir):
    return os.path.join(blender_tmp_dir, BLENDER_DIRNAME, 'blender')


def _resolve_blender_tmp_dir(blender_tmp_dir):
    """Validate the Blender installation directory, creating it if needed."""
    if blender_tmp_dir is None or not blender_tmp_dir.strip():
        raise ValueError(
            'No Blender installation directory: --blender_tmp_dir was not given and the '
            'TMPDIR environment variable is unset or empty.'
        )
    blender_tmp_dir = os.path.abspath(os.path.expanduser(blender_tmp_dir.strip()))
    if os.path.exists(blender_tmp_dir) and not os.path.isdir(blender_tmp_dir):
        raise NotADirectoryError(f'--blender_tmp_dir exists but is not a directory: {blender_tmp_dir}')
    os.makedirs(blender_tmp_dir, exist_ok=True)
    # wget/tar run through os.system below, so their failures are silent; check now.
    if not os.access(blender_tmp_dir, os.W_OK):
        raise PermissionError(f'--blender_tmp_dir is not writable: {blender_tmp_dir}')
    return blender_tmp_dir


def _install_blender(blender_tmp_dir):
    if not os.path.exists(_blender_path(blender_tmp_dir)):
        # os.system('sudo apt-get update')
        # os.system('sudo apt-get install -y libxrender1 libxi6 libxkbcommon-x11-0 libsm6')
        os.system(f'wget {BLENDER_LINK} -P {blender_tmp_dir}')
        os.system(f'tar -xvf {os.path.join(blender_tmp_dir, BLENDER_DIRNAME)}.tar.xz -C {blender_tmp_dir}')


def _render(file_path, sha256, output_dir, num_views, opt):
    output_folder = os.path.join(output_dir, 'renders', sha256)

    # Sample the full trajectory up front so Blender receives explicit poses.
    views = sample_trajectory_views(
        scene_name=sha256,
        num_views=num_views,
        trajectory_type=opt.trajectory_type,
        radius_min=opt.radius_min,
        radius_max=opt.radius_max,
        radius_step_std=opt.radius_step_std,
        fov_min_deg=opt.fov_min_deg,
        fov_max_deg=opt.fov_max_deg,
        pitch_min_deg=opt.pitch_min_deg,
        pitch_max_deg=opt.pitch_max_deg,
        look_at_jitter_std=opt.look_at_jitter_std,
        uniform_offset=(opt.uniform_offset_u, opt.uniform_offset_v),
        sequential_yaw_step_deg=opt.sequential_yaw_step_deg,
        sequential_pitch_step_deg=opt.sequential_pitch_step_deg,
    )

    args = [
        opt.blender_path, '-b', '-P', os.path.join(os.path.dirname(__file__), 'blender_script', 'render_varcam.py'),
        '--',
        '--views', json.dumps(views),
        '--object', os.path.expanduser(file_path),
        '--resolution', '512',
        '--output_folder', output_folder,
        '--engine', 'CYCLES',
        '--save_mesh',
        '--save_depth',
    ]
    if file_path.endswith('.blend'):
        args.insert(1, file_path)

    call(args, stdout=DEVNULL, stderr=DEVNULL)

    if os.path.exists(os.path.join(output_folder, 'transforms.json')):
        return {'sha256': sha256, 'rendered': True}


if __name__ == '__main__':
    dataset_utils = importlib.import_module(f'datasets.{sys.argv[1]}')

    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save the metadata')
    parser.add_argument('--filter_low_aesthetic_score', type=float, default=None,
                        help='Filter objects with aesthetic score lower than this value')
    parser.add_argument('--instances', type=str, default=None,
                        help='Instances to process')
    parser.add_argument('--num_views', type=int, default=150,
                        help='Number of views to render')
    parser.add_argument('--blender_tmp_dir', type=str, default=os.environ.get('TMPDIR'),
                        help='Directory Blender is installed into. Defaults to the TMPDIR environment variable.')
    parser.add_argument('--trajectory_type', type=str, default=None,
                        choices=['uniform', 'unordered', 'sequential'],
                        help='Camera trajectory family to sample for each scene.')
    parser.add_argument('--radius_min', type=float, default=0.8, # mxa dist for bb in [-0.5,0.5] 
                        help='Minimum camera radius. Uniform and sequential sample one radius per trajectory, unordered samples one per view.')
    parser.add_argument('--radius_max', type=float, default=2.8,
                        help='Maximum camera radius. Set equal to radius_min to keep the radius fixed.')
    parser.add_argument('--radius_step_std', type=float, default=0.025,
                        help='Random step size std for radius.')
    parser.add_argument('--pitch_min_deg', type=float, default=-80.0,
                        help='Minimum camera pitch in degrees.')
    parser.add_argument('--pitch_max_deg', type=float, default=80.0,
                        help='Maximum camera pitch in degrees.')
    parser.add_argument('--fov_min_deg', type=float, default=10.0,
                        help='Minimum horizontal FOV in degrees for the per-scene camera.')
    parser.add_argument('--fov_max_deg', type=float, default=100.0,
                        help='Maximum horizontal FOV in degrees for the per-scene camera.')
    parser.add_argument('--look_at_jitter_std', type=float, default=0.1,
                        help='Standard deviation of the per-view look-at jitter in normalized scene coordinates.')
    parser.add_argument('--uniform_offset_u', type=float, default=0.5,
                        help='Low-discrepancy offset applied to the uniform trajectory sampler along its first dimension.')
    parser.add_argument('--uniform_offset_v', type=float, default=0.5,
                        help='Low-discrepancy offset applied to the uniform trajectory sampler along its second dimension.')
    parser.add_argument('--sequential_yaw_step_deg', type=float, default=10.0,
                        help='Yaw random-walk step standard deviation in degrees for sequential trajectories.')
    parser.add_argument('--sequential_pitch_step_deg', type=float, default=5.0,
                        help='Pitch random-walk step standard deviation in degrees for sequential trajectories.')
    dataset_utils.add_args(parser)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--max_workers', type=int, default=16)
    opt = parser.parse_args(sys.argv[2:])
    opt = edict(vars(opt))

    opt.blender_tmp_dir = _resolve_blender_tmp_dir(opt.blender_tmp_dir)
    opt.blender_path = _blender_path(opt.blender_tmp_dir)

    os.makedirs(os.path.join(opt.output_dir, 'renders'), exist_ok=True)

    # install blender
    print(f'Checking blender in {opt.blender_tmp_dir}...', flush=True)
    _install_blender(opt.blender_tmp_dir)

    # get file list
    if not os.path.exists(os.path.join(opt.output_dir, 'metadata.csv')):
        raise ValueError('metadata.csv not found')
    metadata = pd.read_csv(os.path.join(opt.output_dir, 'metadata.csv'))
    if opt.instances is None:
        metadata = metadata[metadata['local_path'].notna()]
        if opt.filter_low_aesthetic_score is not None:
            metadata = metadata[metadata['aesthetic_score'] >= opt.filter_low_aesthetic_score]
        if 'rendered' in metadata.columns:
            metadata = metadata[metadata['rendered'] == False]
    else:
        if os.path.exists(opt.instances):
            with open(opt.instances, 'r') as f:
                instances = f.read().splitlines()
        else:
            instances = opt.instances.split(',')
        metadata = metadata[metadata['sha256'].isin(instances)]

    start = len(metadata) * opt.rank // opt.world_size
    end = len(metadata) * (opt.rank + 1) // opt.world_size
    metadata = metadata[start:end]
    records = []

    # filter out objects that are already processed
    for sha256 in copy.copy(metadata['sha256'].values):
        if os.path.exists(os.path.join(opt.output_dir, 'renders', sha256, 'transforms.json')):
            records.append({'sha256': sha256, 'rendered': True})
            metadata = metadata[metadata['sha256'] != sha256]

    print(f'Processing {len(metadata)} objects...')

    # process objects
    func = partial(_render, output_dir=opt.output_dir, num_views=opt.num_views, opt=opt)
    rendered = dataset_utils.foreach_instance(metadata, opt.output_dir, func, max_workers=opt.max_workers, desc='Rendering objects')
    rendered = pd.concat([rendered, pd.DataFrame.from_records(records)])
    rendered.to_csv(os.path.join(opt.output_dir, f'rendered_{opt.rank}.csv'), index=False)
