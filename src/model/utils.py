from dataclasses import dataclass
from collections import OrderedDict
from typing import NamedTuple, Optional
import warnings

from jaxtyping import Float
import torch

# Single definition of the voxel-sampling helpers; the renderer owns them.
from src.utils.sdf_grid import world_to_grid_coords, grid_sample_5d

def fuzzy_load_state_dict(model, state_dict, strip_prefix=None):
    try:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
    
    except:
        new_state_dict = {}
        for key_old in state_dict:
            key = key_old
            if not strip_prefix is None:
                key = key_old.replace(strip_prefix, "") 
            if key in model.state_dict():
                if state_dict[key_old].size() == model.state_dict()[key].size():
                    new_state_dict[key] = state_dict[key_old]
                    # print(f"{key} found.")
                else:
                    print(
                        f"Skipping '{key}': size mismatch (ckpt: {state_dict[key_old].size()}, model: {model.state_dict()[key].size()})"
                    )
            else:
                print(f"Skipping '{key}': not found in model")
        missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    
    model.loaded_chkpt = True
    print("Missing:", missing, "Unexpected:", unexpected) #, file=open("missing_unexpected.txt", "w"))
    

def print_shape(var, var_name: str = None):
    """
    Prints the name and shape of a torch.Tensor variable.

    Args:
        var (torch.Tensor): The tensor whose shape to print.
        var_name (str, optional): The name of the variable. If not provided, uses 'var'.
    """
    
    if isinstance(var, list) or isinstance(var, tuple):
        print(f"{var_name or 'var'} len: {len(var)}, type {type(var)}")
        return
    

    if isinstance(var, torch.Tensor):
        print(f"{var_name or 'var'} shape: {tuple(var.shape)}, type {type(var)}")
        return

    print(f"{var_name or 'var'} is of type {type(var)}.")
    return


def get_ray_map(
    extrinsics: Float[torch.Tensor, "batch views 4 4"],
    intrinsics: Float[torch.Tensor, "batch views 3 3"],
    image_shapes,
    as_pluecker: bool = True,
):
    print_shape(extrinsics, "extrinsics")
    print_shape(intrinsics, "intrinsics")
    print_shape(image_shapes, "image_shapes")
    h, w = image_shapes
    b, v, _, _ = extrinsics.shape
    # Assume c2w1 is identity, so c2w = c2w2
    c2w = extrinsics  # shape: (batch, views, 4, 4)
    K = intrinsics    # shape: (batch, views, 3, 3)

    # Create meshgrid
    i, j = torch.meshgrid(torch.arange(w, device=extrinsics.device), torch.arange(h, device=extrinsics.device), indexing="xy")
    grid = torch.stack([i, j, torch.ones_like(i)], dim=-1).float()  # (w, h, 3)

    # Reshape grid for broadcasting
    grid = grid.reshape(-1, 3).T  # (3, w*h)

    # Inverse intrinsics
    K_inv = torch.inverse(K)  # (batch, views, 3, 3)

    # Compute ray directions in camera space
    rd = torch.matmul(K_inv, grid)  # (batch, views, 3, w*h)

    # Homogeneous coordinates for transformation
    zeros = torch.zeros((rd.shape[0], rd.shape[1], 1, rd.shape[-1]), device=extrinsics.device)
    rd_h = torch.cat([rd, zeros], dim=2)  # (batch, views, 4, w*h)

    # Transform rays to world space
    rd_world = torch.matmul(c2w, rd_h)  # (batch, views, 4, w*h)
    rd_world = rd_world[:, :, :3, :]    # (batch, views, 3, w*h)

    # Normalize directions
    rd_world = torch.nn.functional.normalize(rd_world, dim=2, eps=1-8)

    # Ray origins (camera centers)
    ro = c2w[:, :, :3, 3]  # (batch, views, 3)
    ro = ro.unsqueeze(-1).expand_as(rd_world)  # (batch, views, 3, w*h)

    # Concatenate origins and directions
    ray_map = torch.cat([ro, rd_world], dim=2)  # (batch, views, 6, w*h)
    ray_map = ray_map.reshape(b, v, 6, h, w)  # (batch, views, 6, h, w)
    
    if v >=2:
        print(extrinsics[0,1])
        print("view dir", extrinsics[0,1,:3,2]) # view direction
        print(ray_map[0,1,3:,h//2, w//2])

    if as_pluecker:
        # Convert to Pluecker coordinates: (d, m) where m = o x d
        o = ray_map[:, :, 0:3, :, :]  # (batch, views, 3, h, w)
        d = ray_map[:, :, 3:6, :, :]  # (batch, views, 3, h, w)
        m = torch.cross(o, d, dim=2)  # (batch, views, 3, h, w)
        ray_map = torch.cat([d, m], dim=2)  # (batch, views, 6, h, w)

    print_shape(ray_map, "ray_map")
    assert not torch.any(torch.isnan(ray_map)) and not torch.any(torch.isinf(ray_map)), f"extrinsics/intrincsics causing nans: {extrinsics}, {intrinsics}"

    return ray_map



# as described by Pi3 and Moge
@torch.no_grad()
def roe_scale_only( P: torch.Tensor,
                    G: torch.Tensor,
                    tau: float = 0.5,
                    mask: torch.Tensor = None,
                    eps: float = 1e-8):
    """
    Robust-Optimal-Efficient (ROE) scale-only solver (batched).

    Args:
        P: Tensor [B, N, 3] — predicted (pre-scale) 3D points.
        G: Tensor [B, N, 3] — ground-truth 3D points.
        tau: float or None — clipping threshold for robust L1 (default 0.5).
             If None, uses plain L1 (no clipping).
        mask: optional bool Tensor [B, N]; True keeps a point, False drops it.
        eps: small float to guard against zero slopes.

    Returns:
        s: Tensor [B] — optimal scale per batch element.

    Notes:
        - Candidates are zero-residual breakpoints s = -B/A where A != 0.
        - We evaluate the (robust) objective at all unique candidates and pick the argmin.
        - Uses a simple loop over batch (fast in practice; each inner step is vectorized).
    """
    assert P.ndim == 3 and G.ndim == 3 and P.shape == G.shape and P.shape[-1] == 3, \
        "P and G must be [B, N, 3]"
    B, N, _ = P.shape
    dev = P.device
    dtype = P.dtype

    if mask is None:
        mask = torch.ones((B, N), dtype=torch.bool, device=dev)
    else:
        assert mask.shape == (B, N) and mask.dtype == torch.bool, "mask must be [B, N] bool"
        mask = mask.to(dev)


    s_out = torch.empty(B, device=dev, dtype=dtype)
    minval = torch.empty(B, device=dev, dtype=dtype)

    for b in range(B):
        valid = mask[b]
        if not torch.any(valid):
            raise ValueError(f"Batch item {b}: mask selects no points.")

        # Flatten x,y,z together --> linear model a*s + b for all coords
        A = P[b, valid, :].reshape(-1)            # [M*3]
        Bv = (-G[b, valid, :]).reshape(-1)        # [M*3]

        nz = A.abs() > eps
        if not torch.any(nz):
            print("WARNING:", f"Batch item {b}: all slopes are ~0.")
            s_out[b] = 1.0
            continue
            
        # Candidate set (rounded to stabilize duplicates)
        S = (-Bv[nz] / A[nz])
        # round before unique to avoid numerical near-duplicates
        S = torch.round(S, decimals=12)
        S = torch.unique(S)                       # [K]

        # Evaluate robust objective at all candidates
        # r: [K, M*3]
        r = A.unsqueeze(0) * S.unsqueeze(1) + Bv.unsqueeze(0)
        if tau is None:
            vals = r.abs().sum(dim=1)
        else:
            vals = torch.minimum(r.abs(), torch.tensor(tau, dtype=dtype, device=dev)).sum(dim=1)

        if vals.numel() == 0: 
            s_out[b] = 1.0
            continue
        
        j = torch.argmin(vals)
        minval[b] = vals[j]
        s_hat = S[j]

        s_out[b] = torch.nan_to_num(s_hat, nan=1.0, posinf=1.0, neginf=1.0) # for safety

    return s_out, minval

# camera alignment
# 
# Modified from PyTorch3D, https://github.com/facebookresearch/pytorch3d/pytorch3d/ops/points_alignment.py
def align_camera_extrinsics(
    cam_src: Float[torch.Tensor, "batch views 4 4"],
    cam_tgt: Float[torch.Tensor, "batch views 4 4"],
    estimate_scale: bool = True,
    invert = False,
    eps: float = 1e-9,
):  # pragma: no cover
    
    """_summary_
    inputs:
        cam_src: Float[torch.Tensor, "batch views 4 4"]: is assumed to be the camera pose in world space aka cam2world
        cam_tgt: Float[torch.Tensor, "batch views 4 4"]: is assumed to be the camera pose in world space aka cam2world
    

    Returns:
        _type_: _description_
    """    
    
    """
    Get the global rotation R_A with svd of cov(RR^T):
        ```
        R_A R_i = R_i' for all i
        R_A [R_1 R_2 ... R_N] = [R_1' R_2' ... R_N']
        U, _, V = svd([R_1 R_2 ... R_N]^T [R_1' R_2' ... R_N'])
        R_A = (U V^T)^T
        ```
    """
    if invert:
        ext_cam_src = cam_src.inverse()
        ext_cam_tgt = cam_tgt.inverse()
    else:
        ext_cam_src = cam_src
        ext_cam_tgt = cam_tgt
    
    align_t_R_list, align_t_T_list, align_t_s_list = [], [], []
    
    for b in range(cam_src.shape[0]):
        
        cam_src_R = ext_cam_src[b, :, :3, :3]
        cam_src_T = ext_cam_src[b, :, :3, 3]
        cam_tgt_R = ext_cam_tgt[b, :, :3, :3]
        cam_tgt_T = ext_cam_tgt[b, :, :3, 3]
        # pyre-fixme[6]: For 1st argument expected `Tensor` but got `Union[Tensor, Module]`.
        RRcov = torch.bmm(cam_src_R, cam_tgt_R.transpose(2, 1)).mean(0)
        U, _, V = torch.svd(RRcov)
        align_t_R = V @ U.t()

        """
        The translation + scale `T_A` and `s_A` is computed by finding
        a translation and scaling that aligns two tensors `A, B`
        defined as follows:
            ```
            T_A R_i + s_A T_i   = T_i'        ;  for all i    // · R_i^T
            s_A T_i R_i^T + T_A = T_i' R_i^T  ;  for all i
                ^^^^^^^^^         ^^^^^^^^^^
                    A_i                B_i

            A_i := T_i R_i^T
            A = [A_1 A_2 ... A_N]
            B_i := T_i' R_i^T
            B = [B_1 B_2 ... B_N]
            ```
        The scale s_A can be retrieved by matching the correlations of
        the points sets A and B:
            ```
            s_A = (A-mean(A))*(B-mean(B)).sum() / ((A-mean(A))**2).sum()
            ```
        The translation `T_A` is then defined as:
            ```
            T_A = mean(B) - mean(A) * s_A
            ```
        """
        # pyre-fixme[6]: For 1st argument expected `Tensor` but got `Union[Tensor, Module]`.
        # pyre-fixme[29]: `Union[(self: TensorBase, indices: Union[None, slice[Any, Any, ...
        A = torch.bmm(cam_src_R, cam_src_T[:, :, None])[:, :, 0]
        # pyre-fixme[6]: For 1st argument expected `Tensor` but got `Union[Tensor, Module]`.
        # pyre-fixme[29]: `Union[(self: TensorBase, indices: Union[None, slice[Any, Any, ...
        B = torch.bmm(cam_src_R, cam_tgt_T[:, :, None])[:, :, 0]
        Amu = A.mean(0, keepdim=True)
        Bmu = B.mean(0, keepdim=True)
        if estimate_scale and A.shape[0] > 1:
            # get the scaling component by matching covariances
            # of centered A and centered B
            Ac = A - Amu
            Bc = B - Bmu
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and `int`.
            align_t_s = (Ac * Bc).mean() / (Ac**2).mean().clamp(eps)
        else:
            # set the scale to identity
            align_t_s = 1.0
        # get the translation as the difference between the means of A and B
        align_t_T = Bmu - align_t_s * Amu
        
        align_t_R_list += [align_t_R]
        align_t_T_list += [align_t_T] 
        align_t_s_list += [align_t_s]

    align_t_R = torch.stack(align_t_R_list, dim=0)
    align_t_T = torch.stack(align_t_T_list, dim=0)
    align_t_s = torch.stack(align_t_s_list, dim=0)


    return align_t_R, align_t_T, align_t_s 



# 
# Modified from PyTorch3D, https://github.com/facebookresearch/pytorch3d/pytorch3d/ops/points_alignment.py
class SimilarityTransform(NamedTuple):
    R: torch.Tensor
    T: torch.Tensor
    s: torch.Tensor


# 
# Modified from PyTorch3D, https://github.com/facebookresearch/pytorch3d/pytorch3d/ops/points_alignment.py
class ICPSolution(NamedTuple):
    converged: bool
    rmse: Optional[torch.Tensor]
    Xt: torch.Tensor
    RTs: SimilarityTransform
    t_history: list[SimilarityTransform]


# 
# Modified from PyTorch3D, https://github.com/facebookresearch/pytorch3d/pytorch3d/ops/points_alignment.py
AMBIGUOUS_ROT_SINGULAR_THR = 1e-15


def _wmean(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-9,
) -> torch.Tensor:
    if weight is None:
        return x.mean(dim=1, keepdim=True)
    return (x * weight[:, :, None]).sum(dim=1, keepdim=True) / weight.sum(
        dim=1, keepdim=True
    ).clamp(eps)[:, :, None]


def _validate_points_tensor(name: str, points: torch.Tensor) -> None:
    if not isinstance(points, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor of shape (B, N, D).")
    if points.ndim != 3:
        raise ValueError(f"{name} must have shape (B, N, D).")
    if points.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one point.")


# 
# Modified from PyTorch3D, https://github.com/facebookresearch/pytorch3d/pytorch3d/ops/points_alignment.py
def corresponding_points_alignment(
    X: torch.Tensor,
    Y: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    estimate_scale: bool = False,
    allow_reflection: bool = False,
    eps: float = 1e-9,
) -> SimilarityTransform:
    """
    Tensor-only Umeyama alignment.

    Finds R, T, s such that s * X @ R + T best matches Y in the least-squares
    sense. Inputs must be dense tensors; padded point conversion is not
    supported here.
    """
    _validate_points_tensor("X", X)
    _validate_points_tensor("Y", Y)
    if X.shape != Y.shape:
        raise ValueError("Point sets X and Y must have the same shape.")
    if weights is not None:
        if not isinstance(weights, torch.Tensor):
            raise TypeError("weights must be a torch.Tensor with shape (B, N).")
        if X.shape[:2] != weights.shape:
            raise ValueError("weights must have the same first two dimensions as X.")
        weights = weights.to(device=X.device, dtype=X.dtype)

    b, n, dim = X.shape

    Xmu = _wmean(X, weight=weights, eps=eps)
    Ymu = _wmean(Y, weight=weights, eps=eps)

    Xc = X - Xmu
    Yc = Y - Ymu

    total_weight = X.new_full((b,), float(n))
    if weights is not None:
        Xc = Xc * weights[:, :, None]
        Yc = Yc * weights[:, :, None]
        total_weight = weights.sum(dim=1).clamp(eps)

    if n < dim + 1:
        warnings.warn(
            "The size of one of the point clouds is <= dim+1. "
            "corresponding_points_alignment cannot return a unique rotation.",
            stacklevel=2,
        )

    XYcov = torch.bmm(Xc.transpose(2, 1), Yc) / total_weight[:, None, None]
    U, S, V = torch.svd(XYcov)

    if (S.abs() <= AMBIGUOUS_ROT_SINGULAR_THR).any() and n >= dim + 1:
        warnings.warn(
            "Excessively low rank of cross-correlation between aligned point "
            "clouds. corresponding_points_alignment cannot return a unique "
            "rotation.",
            stacklevel=2,
        )

    E = torch.eye(dim, dtype=XYcov.dtype, device=XYcov.device)[None].repeat(b, 1, 1)
    if not allow_reflection:
        R_test = torch.bmm(U, V.transpose(2, 1))
        E[:, -1, -1] = torch.det(R_test)

    R = torch.bmm(torch.bmm(U, E), V.transpose(2, 1))

    if estimate_scale:
        trace_ES = (torch.diagonal(E, dim1=1, dim2=2) * S).sum(dim=1)
        Xcov = (Xc * Xc).sum(dim=(1, 2)) / total_weight
        s = trace_ES / Xcov.clamp(eps)
        T = Ymu[:, 0, :] - s[:, None] * torch.bmm(Xmu, R)[:, 0, :]
    else:
        s = X.new_ones(b)
        T = Ymu[:, 0, :] - torch.bmm(Xmu, R)[:, 0, :]

    return SimilarityTransform(R, T, s)


# 
# Modified from PyTorch3D, https://github.com/facebookresearch/pytorch3d/pytorch3d/ops/points_alignment.py
def _apply_similarity_transform(
    X: torch.Tensor, R: torch.Tensor, T: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    """Applies s * X @ R + T to a batched point tensor of shape (B, N, D)."""
    return s[:, None, None] * torch.bmm(X, R) + T[:, None, :]


# 
# Modified from PyTorch3D, https://github.com/facebookresearch/pytorch3d/pytorch3d/ops/points_alignment.py
def iterative_closest_point(
    X: torch.Tensor,
    Y: torch.Tensor,
    init_transform: Optional[SimilarityTransform] = None,
    max_iterations: int = 100,
    relative_rmse_thr: float = 1e-6,
    estimate_scale: bool = False,
    allow_reflection: bool = False,
    verbose: bool = False,
) -> ICPSolution:
    """
    Tensor-only ICP. Nearest neighbors are computed with torch.cdist.
    """
    _validate_points_tensor("X", X)
    _validate_points_tensor("Y", Y)
    if X.shape[0] != Y.shape[0] or X.shape[2] != Y.shape[2]:
        raise ValueError("Point sets X and Y must have matching B and D dimensions.")

    b, _, dim = X.shape
    Xt_init = X.clone()

    if init_transform is not None:
        try:
            R, T, s = init_transform
            assert R.shape == torch.Size((b, dim, dim))
            assert T.shape == torch.Size((b, dim))
            assert s.shape == torch.Size((b,))
        except Exception:
            raise ValueError(
                "init_transform must be SimilarityTransform(R, T, s) with "
                "shapes (B, D, D), (B, D), and (B,)."
            ) from None
        Xt = _apply_similarity_transform(Xt_init, R, T, s)
    else:
        R = torch.eye(dim, device=X.device, dtype=X.dtype)[None].repeat(b, 1, 1)
        T = X.new_zeros((b, dim))
        s = X.new_ones(b)
        Xt = Xt_init.clone()

    prev_rmse = None
    rmse = None
    converged = False
    t_history = []

    for iteration in range(max_iterations):
        nn_idx = torch.cdist(Xt, Y).argmin(dim=2)
        Xt_nn_points = torch.gather(
            Y, 1, nn_idx[:, :, None].expand(-1, -1, dim)
        )

        R, T, s = corresponding_points_alignment(
            Xt_init,
            Xt_nn_points,
            estimate_scale=estimate_scale,
            allow_reflection=allow_reflection,
        )
        Xt = _apply_similarity_transform(Xt_init, R, T, s)
        t_history.append(SimilarityTransform(R, T, s))

        rmse = ((Xt - Xt_nn_points) ** 2).sum(dim=2).mean(dim=1).sqrt()
        relative_rmse = (
            X.new_ones(b)
            if prev_rmse is None
            else (prev_rmse - rmse) / prev_rmse.clamp(1e-12)
        )

        if verbose:
            print(
                f"ICP iteration {iteration}: mean/max rmse = "
                f"{rmse.mean():1.2e}/{rmse.max():1.2e} "
                f"; mean relative rmse = {relative_rmse.mean():1.2e}"
            )

        if (relative_rmse <= relative_rmse_thr).all():
            converged = True
            break

        prev_rmse = rmse

    if verbose:
        status = "has converged" if converged else "has not converged"
        print(f"ICP {status} in {iteration + 1} iterations.")

    return ICPSolution(converged, rmse, Xt, SimilarityTransform(R, T, s), t_history)


icp = iterative_closest_point


def ransac_style_pcd_alignment(pred_pos, synth_gt_pos, num_iterterations=30, subset_size=None, estimate_scale=True):
    # Sample multiple random subsets, run alignment for each and keep the transform with smallest error per batch
    num_points = pred_pos.shape[1] if pred_pos.dim() == 3 else pred_pos.shape[0]
    # number of subset samples and subset size
    NUM_SUBSETS = num_iterterations
    K = subset_size
    if K is None:
        K = min(max(3, num_points // 2), num_points)

    # Ensure batch dimension
    squeeze_batch = False
    if pred_pos.dim() == 2:
        pred_pos = pred_pos.unsqueeze(0)
        synth_gt_pos = synth_gt_pos.unsqueeze(0)
        squeeze_batch = True

    b = pred_pos.shape[0]
    device = pred_pos.device

    best_mse = torch.full((b,), float("inf"), device=device)
    best_R = torch.zeros((b, 3, 3), device=device, dtype=pred_pos.dtype)
    best_T = torch.zeros((b, 3), device=device, dtype=pred_pos.dtype)
    best_s = torch.ones((b,), device=device, dtype=pred_pos.dtype)

    for _ in range(NUM_SUBSETS):
        if num_points == K:
            idxs = torch.arange(num_points, device=device)
        else:
            idxs = torch.randperm(num_points, device=device)[:K]

        pred_sub = pred_pos[:, idxs, :]  # (b, K, 3)
        synth_sub = synth_gt_pos[:, idxs, :]  # (b, K, 3)

        # Run alignment (handles batched input)
        R_cur, T_cur, s_cur = corresponding_points_alignment(pred_sub, synth_sub, estimate_scale=estimate_scale)

        # Normalize shapes to (b, ...)
        if R_cur.dim() == 2:
            R_cur = R_cur.unsqueeze(0).expand(b, -1, -1)
        if T_cur.dim() == 1:
            T_cur = T_cur.unsqueeze(0).expand(b, -1)
        if s_cur.dim() == 0:
            s_cur = s_cur.unsqueeze(0).expand(b)
        elif s_cur.dim() == 1 and s_cur.shape[0] == 1 and b > 1:
            s_cur = s_cur.expand(b)

        # Apply transform to full set and compute MSE per batch
        pred_transformed = _apply_similarity_transform(pred_pos, R_cur, T_cur, s_cur)
        mse = ((pred_transformed - synth_gt_pos) ** 2)
        # mse = mse.mean(dim=(1, 2))  # (b,)
        mse = torch.flatten(mse, 1, 2)  # Flatten the tensor
        if mse.dim() > 1:
            mse = torch.median(mse, dim=-1).values  # (b,)
        else:
            mse = torch.median(mse)  # Handle 1-dimensional case
        print_shape(mse,"mse")

        # Update best transforms where improved
        improved = mse < best_mse
        if improved.any():
            best_mse[improved] = mse[improved]
            best_R[improved] = R_cur[improved]
            best_T[improved] = T_cur[improved]
            best_s[improved] = s_cur[improved]

    # Use best found transforms
    R, T, s = best_R, best_T, best_s
    return R, T, s


def strip_prefix(state_dict, prefix):
    """
    Removes the 'module.' prefix from the keys of a state_dict.
    Args:
        state_dict (dict): The original state_dict with possible 'module.' prefixes.
    Returns:
        OrderedDict: A new state_dict with 'module.' prefixes removed.
    """
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace(prefix, "") if k.startswith(prefix) else k
        new_state_dict[name] = v
    return new_state_dict

# https://eli.thegreenplace.net/2015/redirecting-all-kinds-of-stdout-in-python/
from contextlib import contextmanager
import ctypes
import io
import os, sys
import tempfile

libc = ctypes.CDLL(None)
c_stdout = ctypes.c_void_p.in_dll(libc, 'stdout')

@contextmanager
def stdout_redirector(stream):
    # The original fd stdout points to. Usually 1 on POSIX systems.
    original_stdout_fd = sys.stdout.fileno()

    def _redirect_stdout(to_fd):
        """Redirect stdout to the given file descriptor."""
        # Flush the C-level buffer stdout
        libc.fflush(c_stdout)
        # Flush and close sys.stdout - also closes the file descriptor (fd)
        sys.stdout.close()
        # Make original_stdout_fd point to the same file as to_fd
        os.dup2(to_fd, original_stdout_fd)
        # Create a new sys.stdout that points to the redirected fd
        sys.stdout = io.TextIOWrapper(os.fdopen(original_stdout_fd, 'wb'))

    # Save a copy of the original stdout fd in saved_stdout_fd
    saved_stdout_fd = os.dup(original_stdout_fd)
    try:
        # Create a temporary file and redirect stdout to it
        tfile = tempfile.TemporaryFile(mode='w+b')
        _redirect_stdout(tfile.fileno())
        # Yield to caller, then redirect stdout back to the saved fd
        yield
        _redirect_stdout(saved_stdout_fd)
        # Copy contents of temporary file to the given stream
        tfile.flush()
        tfile.seek(0, io.SEEK_SET)
        stream.write(tfile.read())
    finally:
        tfile.close()
        os.close(saved_stdout_fd)
        
c_stderr = ctypes.c_void_p.in_dll(libc, 'stderr')

@contextmanager
def stderr_redirector(stream):
    # The original fd stderr points to. Usually 1 on POSIX systems.
    original_stderr_fd = sys.stderr.fileno()

    def _redirect_stderr(to_fd):
        """Redirect stderr to the given file descriptor."""
        # Flush the C-level buffer stderr
        libc.fflush(c_stderr)
        # Flush and close sys.stderr - also closes the file descriptor (fd)
        sys.stderr.close()
        # Make original_stderr_fd point to the same file as to_fd
        os.dup2(to_fd, original_stderr_fd)
        # Create a new sys.stderr that points to the redirected fd
        sys.stderr = io.TextIOWrapper(os.fdopen(original_stderr_fd, 'wb'))

    # Save a copy of the original stderr fd in saved_stderr_fd
    saved_stderr_fd = os.dup(original_stderr_fd)
    try:
        # Create a temporary file and redirect stderr to it
        tfile = tempfile.TemporaryFile(mode='w+b')
        _redirect_stderr(tfile.fileno())
        # Yield to caller, then redirect stderr back to the saved fd
        yield
        _redirect_stderr(saved_stderr_fd)
        # Copy contents of temporary file to the given stream
        tfile.flush()
        tfile.seek(0, io.SEEK_SET)
        stream.write(tfile.read())
    finally:
        tfile.close()
        os.close(saved_stderr_fd)
        
        

def create_sobel_kernel(size, axis, normalize=True):
    # check if size is odd
    if size % 2 == 0:
        raise ValueError("Size must be odd")

    # create a range tensor from -(size//2) to (size//2)
    range_tensor = torch.arange(-(size // 2), size // 2 + 1, dtype=torch.float32)

    # create a grid for both dimensions
    if axis == 'x':
        kernel = torch.ger(torch.ones(size), range_tensor)
    elif axis == 'y':
        kernel = torch.ger(range_tensor, torch.ones(size))
        
    # Normalize to have zero sum to maintain brightness
    if normalize:
        sum_kernel = torch.sum(kernel)
        if sum_kernel != 0:
            # subtract mean
            kernel -= sum_kernel / kernel.numel()
    return kernel

class Sobel:
    def __init__(self, window_size=3) -> None:
        self.window_size = window_size
        # Create kernels for x and y directions
        self.kernel_x = create_sobel_kernel(size=window_size, axis='x')
        self.kernel_y = create_sobel_kernel(size=window_size, axis='y')
        self.window = torch.stack([self.kernel_x, self.kernel_y]).unsqueeze(1).cuda()
        print("sobel window", self.window.shape)
    def sobel(self, img):
        if img.is_cuda:
            self.window = self.window.cuda(img.get_device())
        self.window = self.window.type_as(img)
        
        img = torch.nn.functional.conv2d(img, self.window, padding=self.window_size//2)
        return img

class NormalUsingSobel:
    def __init__(self, window_size=3) -> None:
        self.window_size = window_size
        # create kernels for x and y directions
        self.kernel_x = create_sobel_kernel(size=window_size, axis='x').unsqueeze(0).unsqueeze(0).repeat(3,1,1,1)
        self.kernel_y = create_sobel_kernel(size=window_size, axis='y').unsqueeze(0).unsqueeze(0).repeat(3,1,1,1)

    def calc_normals(self, img, fall_back = [0.0, -1.0, -1.0]):
        img = img[:,:3]
        if img.is_cuda:
            self.kernel_x = self.kernel_x.cuda(img.get_device())
            self.kernel_y = self.kernel_y.cuda(img.get_device())
        self.kernel_x = self.kernel_x.type_as(img)
        self.kernel_y = self.kernel_y.type_as(img)
        
        dz_dx = torch.nn.functional.conv2d(img, self.kernel_x, padding=self.window_size//2, groups=img.shape[1])
        dz_dy = torch.nn.functional.conv2d(img, self.kernel_y, padding=self.window_size//2, groups=img.shape[1])
        
        
        normal = torch.cross(dz_dx, dz_dy, dim=1)
        # compute the magnitude of normals
        norm_magnitude = torch.norm(normal, dim=1, keepdim=True)

        # Handle degenerate cases: if magnitude is near zero, use fallback normal
        eps=1e-5
        if not fall_back is None:
            fallback_normal = torch.tensor(fall_back, device="cuda").view(1, 3, 1, 1)
            normal = torch.where(norm_magnitude > eps, normal / (norm_magnitude + eps), fallback_normal)
        else:
            normal = torch.nn.functional.normalize(normal, dim=-1, eps=eps)
        normal[:,2] = -normal[:,2]
        normal[:,1] = -normal[:,1]
        normal[:,0] = -normal[:,0]
        
        # exit(0)
        # normal = torch.stack((-dz_dx, -dz_dy, torch.ones_like(dz_dx)), dim=2)
        # normal = safe_normalize(normal)
        # print(normal.shape)
        # print(normal[5,5])
        return normal

    
calc_normals = NormalUsingSobel(window_size=9).calc_normals


from torch.autograd import Variable
import math
def gaussian(window_size, sigma):
    gauss = torch.Tensor([math.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

class GaussBlur:
    def __init__(self, num_channels, window_size=11) -> None:
        self.window_size = window_size
        self.channel = num_channels
        self.window = create_window(window_size, self.channel)

    def blur(self, img):
        if img.is_cuda:
            self.window = self.window.cuda(img.get_device())
        self.window = self.window.type_as(img)

        img = torch.nn.functional.conv2d(img, self.window, padding=self.window_size // 2, groups=self.channel)
        return img
    
# calc edge map stuff
blur = None 
sobel = None
def calc_edge_map(t, weight_scale=5):
    # Weights need to be [out_channels, in_channels, height, width]
    global blur, sobel
    
    if blur is None or sobel is None:
        blur = GaussBlur(1,5)
        sobel = Sobel(window_size=3).sobel
    
    # Convolution
    t = torch.clamp_min(t,0.01)
    filtered = sobel(t)
    
    # see loss.py
    filtered = (weight_scale*torch.abs(filtered/(t)))    
    
    # Calculate the magnitude of gradients
    gradient_magnitude = 1-torch.sqrt(torch.sum(filtered**2, dim=1, keepdim=True)+1e-6)
    gradient_magnitude = blur.blur(gradient_magnitude)

    return gradient_magnitude



def kl_loss(mu, logvar, active_thresh=0.2):
    """
    KL(q||p) for q(z|x)=N(mu, diag(sigma^2)), p(z)=N(0, I)
    Shapes:
      mu, logvar: (B, N, C)
    Returns:
      kl_per_nc:        (N, C)  avg over batch
      kl_per_c:         (C,)    avg over batch and N  (channel-wise nats/dim)
      kl_per_n:         (N,)    avg over batch and C  (spatial-wise nats/dim)
      kl_total_per_x:   ()      avg over batch of sum over N,C (nats per sample)
      avg_nats_per_dim: ()      avg over batch,N,C (nats/dim)
      active_nc_mask:   (N, C)  True if kl_per_nc >= active_thresh
      mean_active_nc:    int     count of active (n, c) units
      mean_active_c:     int     count of channels with kl_per_c >= active_thresh
      mean_active_n:     int     count of positions with kl_per_n >= active_thresh
    """
    # KL per-sample per-(n,c)
    kl_bnc = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())  # (B, N, C)

    # Average over batch
    kl_per_nc = kl_bnc.mean(dim=0)                            # (N, C)

    # Aggregations
    kl_per_c = kl_per_nc.mean(dim=0)                          # (C,)
    kl_per_n = kl_per_nc.mean(dim=1)                          # (N,)

    # Total KL per sample (sum over N,C), averaged over batch
    kl_total_per_x = kl_per_nc.sum()                          # scalar

    # Average nats per dim (avg over N,C)
    kl_loss = kl_per_nc.mean()                       # scalar

    # Activity
    active_nc_mask = kl_per_nc >= active_thresh               # (N, C)
    mean_active_nc = active_nc_mask.float().mean().item()
    mean_active_c  = (kl_per_c >= active_thresh).float().mean().item()
    mean_active_n  = (kl_per_n >= active_thresh).float().mean().item()

    return {
        "kl_per_nc": kl_per_nc,
        "kl_per_c": kl_per_c,
        "kl_per_n": kl_per_n,
        "kl_total_per_x": kl_total_per_x,
        "kl_loss": kl_loss,
        "active_nc_mask": active_nc_mask,
        "mean_active_nc": mean_active_nc,
        "mean_active_c": mean_active_c,
        "mean_active_n": mean_active_n,
    }


class PositionalEmbedder(torch.nn.Module):
    def __init__(
        self,
        L : int,
        include_input : bool=True,
        out_channels: int | None = None,
    ):
        super().__init__()
        freqs = 2**torch.linspace(0, L - 1, steps=L)  # [L]
        self.register_buffer("freqs", freqs)
        self.include_input = include_input
        self.embed_dim = 2 * L + 1 if include_input else 2 * L
        self.lin_proj = None
        
    def forward(self, x:torch.Tensor):
        x_shape = x.shape
        x = x.flatten()# [B, H, W, dim_pts] -> [BxHxW, dim_pts]
        
        y = 2*torch.pi * x.unsqueeze(dim=-1) * self.freqs  # [B, H, W, dim_pts, 1] * [L] -> [B, H, W, dim_pts, 1]
        y = torch.cat([torch.sin(y), torch.cos(y)], dim=-1) 
        if self.include_input:
            y = torch.cat([y, x.unsqueeze(dim=-1)], dim=-1) 
            
        y = y.view(*x_shape[:-1], -1)
        
        return y  # [B, H, W, dim_pts*(2L+1)]


def catch_invalids_and_set_to_eye(extr):
    if torch.any(extr.isnan()) or torch.any(extr.isinf()):
        extr = torch.eye(4, device=extr.device, dtype=extr.dtype).unsqueeze(0).unsqueeze(0).repeat(extr.shape[0], extr.shape[1], 1, 1)
    return extr


def sample_dense_volume(
    bbox_mins, bbox_maxs,
    volume,                   # [B,C,D,H,W]
    pts_world: torch.Tensor,  # [B,N,3]
) -> torch.Tensor:
    """Trilinearly sample an arbitrary dense feature volume at world points.

    Named for what it does: this is not the SDF+RGB sampler of the renderer, which
    lives in `src.utils.sdf_grid.VoxelGrid.sample`.

    returns: [B,N,C]
    """
    coords = world_to_grid_coords(pts_world, bbox_mins, bbox_maxs).float()
    return grid_sample_5d(volume.float(), coords).permute(0, 2, 1)

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib import colormaps as cm
from matplotlib.colors import to_hex
CMU_FONT_FALLBACK = Path("./cmunrm.ttf")
def _configure_cmu_font() -> None:
    plt.rcParams["font.size"] = 12
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["xtick.labelsize"] = 12
    plt.rcParams["ytick.labelsize"] = 12
    plt.rcParams["legend.fontsize"] = 12

    cmu_names = {
        "CMU Serif",
        "CMU Roman",
        "CMU Sans Serif",
        "Computer Modern Unicode",
    }
    for entry in fm.fontManager.ttflist:
        if entry.name in cmu_names:
            plt.rcParams["font.family"] = entry.name
            return

    if CMU_FONT_FALLBACK.exists():
        fm.fontManager.addfont(str(CMU_FONT_FALLBACK))
        plt.rcParams["font.family"] = fm.FontProperties(fname=str(CMU_FONT_FALLBACK)).get_name()

