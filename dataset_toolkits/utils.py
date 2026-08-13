from typing import *
import hashlib
import numpy as np


def get_file_hash(file: str) -> str:
    sha256 = hashlib.sha256()
    # Read the file from the path
    with open(file, "rb") as f:
        # Update the hash with the file content
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256.update(byte_block)
    return sha256.hexdigest()

# ===============LOW DISCREPANCY SEQUENCES================

PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]


def radical_inverse(base, n):
    val = 0
    inv_base = 1.0 / base
    inv_base_n = inv_base
    while n > 0:
        digit = n % base
        val += digit * inv_base_n
        n //= base
        inv_base_n *= inv_base
    return val


def halton_sequence(dim, n):
    return [radical_inverse(PRIMES[dim], n) for dim in range(dim)]


def hammersley_sequence(dim, n, num_samples):
    return [n / num_samples] + halton_sequence(dim - 1, n)


def sphere_hammersley_sequence(n, num_samples, offset=(0, 0)):
    return sphere_hammersley_sequence_in_band(
        n,
        num_samples,
        pitch_min=-np.pi / 2,
        pitch_max=np.pi / 2,
        offset=offset,
    )


def sphere_hammersley_sequence_in_band(n, num_samples, pitch_min, pitch_max, offset=(0, 0)):
    """Sample a quasi-uniform direction on a sphere band.

    The sampling is uniform in the spherical surface measure by drawing the
    vertical component uniformly between ``sin(pitch_min)`` and
    ``sin(pitch_max)``. This keeps the current "uniform on a sphere" behavior
    while letting callers restrict the elevation range.
    """
    u, v = hammersley_sequence(2, n, num_samples)
    u = (u + offset[0] / max(num_samples, 1)) % 1.0
    v = (v + offset[1]) % 1.0
    sin_pitch_min = np.sin(pitch_min)
    sin_pitch_max = np.sin(pitch_max)
    sin_pitch = sin_pitch_min + (sin_pitch_max - sin_pitch_min) * u
    theta = np.arcsin(np.clip(sin_pitch, -1.0, 1.0))
    phi = v * 2 * np.pi
    return [phi, theta]


def spherical_to_cartesian(yaw, pitch, radius):
    cos_pitch = np.cos(pitch)
    return np.array(
        [
            radius * np.cos(yaw) * cos_pitch,
            radius * np.sin(yaw) * cos_pitch,
            radius * np.sin(pitch),
        ],
        dtype=np.float64,
    )


def sample_look_at(rng, look_at_jitter_std):
    """Sample a small per-view look-at offset around the object center."""
    return rng.normal(loc=0.0, scale=look_at_jitter_std, size=3).astype(np.float64)


def build_view(position, look_at, fov, yaw, pitch, radius, trajectory_type):
    """Store both explicit camera pose data and the legacy spherical fields."""
    return {
        "position": position.tolist(),
        "look_at": look_at.tolist(),
        "fov": float(fov),
        "yaw": float(yaw),
        "pitch": float(pitch),
        "radius": float(radius),
        "trajectory_type": trajectory_type,
    }


def sample_trajectory_views(
    scene_name,
    num_views,
    trajectory_type,
    radius_min,
    radius_max,
    radius_step_std,
    fov_min_deg,
    fov_max_deg,
    pitch_min_deg=-80.0,
    pitch_max_deg=80.0,
    look_at_jitter_std=0.1,
    uniform_offset=(0.5, 0.5),
    sequential_yaw_step_deg=10.0,
    sequential_pitch_step_deg=5.0,
    seed=None,
):
    """Generate a camera trajectory for a single scene.

    A single FOV is sampled for the whole trajectory to mimic one camera
    capturing the scene, while the view positions follow the requested motion
    pattern.
    """
    if num_views <= 0:
        return []

    rng = np.random.default_rng(seed)
    radius_min = float(radius_min)
    radius_max = float(radius_max)
    if radius_min <= 0 or radius_max <= 0:
        raise ValueError("Camera radii must be positive.")
    if radius_min > radius_max:
        raise ValueError("radius_min must be <= radius_max.")

    pitch_min = np.deg2rad(pitch_min_deg)
    pitch_max = np.deg2rad(pitch_max_deg)
    if pitch_min > pitch_max:
        raise ValueError("pitch_min_deg must be <= pitch_max_deg.")

    fov_min = np.deg2rad(fov_min_deg)
    fov_max = np.deg2rad(fov_max_deg)
    if fov_min <= 0 or fov_max >= np.pi:
        raise ValueError("FOV must stay within (0, 180) degrees.")
    if fov_min > fov_max:
        raise ValueError("fov_min_deg must be <= fov_max_deg.")

    # One camera captures the whole scene, so keep the FOV fixed per trajectory.
    trajectory_fov = float(rng.uniform(fov_min, fov_max))
    views = []
    
    if trajectory_type is None:
        t = rng.uniform(0.0, 1.0)
        if t < 0.25:
            trajectory_type = "uniform"
        elif t < 0.5:
            trajectory_type = "unordered"
        else:
            trajectory_type = "sequential"
            
    print("traj type", scene_name, trajectory_type)
    if trajectory_type == "uniform":
        radius = float(rng.uniform(radius_min, radius_max))
        for i in range(num_views):
            yaw, pitch = sphere_hammersley_sequence_in_band(
                i,
                num_views,
                pitch_min=pitch_min,
                pitch_max=pitch_max,
                offset=uniform_offset,
            )
            look_at = sample_look_at(rng, look_at_jitter_std)
            radius = float(np.clip(radius + rng.normal(0.0, radius_step_std), radius_min, radius_max))
            position = spherical_to_cartesian(yaw, pitch, radius)
            views.append(build_view(position, look_at, trajectory_fov, yaw, pitch, radius, trajectory_type))
        return views

    if trajectory_type == "unordered":
        for _ in range(num_views):
            yaw = float(rng.uniform(0.0, 2.0 * np.pi))
            sin_pitch = rng.uniform(np.sin(pitch_min), np.sin(pitch_max))
            pitch = float(np.arcsin(np.clip(sin_pitch, -1.0, 1.0)))
            radius = float(rng.uniform(radius_min, radius_max)) # completely random radius
            look_at = sample_look_at(rng, look_at_jitter_std)
            position = spherical_to_cartesian(yaw, pitch, radius)
            views.append(build_view(position, look_at, trajectory_fov, yaw, pitch, radius, trajectory_type))
        return views

    if trajectory_type == "sequential":
        yaw = float(rng.uniform(0.0, 2.0 * np.pi))
        sin_pitch = rng.uniform(np.sin(pitch_min), np.sin(pitch_max))
        pitch = float(np.arcsin(np.clip(sin_pitch, -1.0, 1.0)))
        radius = float(rng.uniform(radius_min, radius_max))
        yaw_step_std = np.deg2rad(sequential_yaw_step_deg)
        pitch_step_std = np.deg2rad(sequential_pitch_step_deg)
        
        base_yaw = float((rng.normal(0.0, yaw_step_std)) % (2.0 * np.pi))
        base_pitch = float(np.clip(rng.normal(0.0, pitch_step_std), pitch_min, pitch_max))

        for view_idx in range(num_views):
            look_at = sample_look_at(rng, look_at_jitter_std)
            radius = float(np.clip(radius + rng.normal(0.0, radius_step_std), radius_min, radius_max))
            position = spherical_to_cartesian(yaw, pitch, radius)
            views.append(build_view(position, look_at, trajectory_fov, yaw, pitch, radius, trajectory_type))
            if view_idx == num_views - 1:
                break

            
            # Base direction with small random deviation for somewhat directed trajectory
            yaw = float((yaw + base_yaw + rng.normal(0.0, yaw_step_std*0.01)) % (2.0 * np.pi))
            pitch = pitch + base_pitch + rng.normal(0.0, pitch_step_std*0.01)
            # if we hit the boundary, we invert the direction
            if pitch < pitch_min or pitch > pitch_max:
                base_pitch = -1.* base_pitch
            pitch = float(np.clip(pitch + base_pitch + rng.normal(0.0, pitch_step_std*0.01), pitch_min, pitch_max))
        return views

    raise ValueError(f"Unsupported trajectory_type: {trajectory_type}")
