import random
import numpy as np
import torch
from einops import rearrange
from jaxtyping import Float
from PIL import Image
from torch import Tensor
import torchvision.transforms.functional as F
import cv2

from ..types import AnyExample, AnyViews


def rescale(
    image: Float[Tensor, "3 h_in w_in"],
    shape: tuple[int, int],
) -> Float[Tensor, "3 h_out w_out"]:
    h, w = shape
    image_new = (image * 255).clip(min=0, max=255).type(torch.uint8)
    image_new = rearrange(image_new, "c h w -> h w c").detach().cpu().numpy()
    image_new = Image.fromarray(image_new)
    image_new = image_new.resize((w, h), Image.LANCZOS)
    image_new = np.array(image_new) / 255
    image_new = torch.tensor(image_new, dtype=image.dtype, device=image.device)
    return rearrange(image_new, "h w c -> c h w")

def rescale_valid_mask(
    valid_mask: Float[Tensor, "1 h w"],
    shape: tuple[int, int],
) -> Float[Tensor, "1 h_out w_out"]:
    h, w = shape
    valid_mask_new = valid_mask.detach().cpu().numpy()
    valid_mask_new = cv2.resize(valid_mask_new, (w,h), interpolation=cv2.INTER_NEAREST)
    valid_mask_new = torch.from_numpy(valid_mask_new).to(valid_mask.device)
    return valid_mask_new
    
def center_crop(
    images: Float[Tensor, "*#batch c h w"],
    intrinsics: Float[Tensor, "*#batch 3 3"],
    shape: tuple[int, int],
) -> tuple[
    Float[Tensor, "*#batch c h_out w_out"],  # updated images
    Float[Tensor, "*#batch 3 3"],  # updated intrinsics
]:
    *_, h_in, w_in = images.shape
    h_out, w_out = shape

    # Note that odd input dimensions induce half-pixel misalignments.
    row = (h_in - h_out) // 2
    col = (w_in - w_out) // 2

    # Center-crop the image.
    images = images[..., :, row : row + h_out, col : col + w_out]

    # Adjust the intrinsics to account for the cropping.
    intrinsics = intrinsics.clone()
    intrinsics[..., 0, 0] *= w_in / w_out  # fx
    intrinsics[..., 1, 1] *= h_in / h_out  # fy


    return images, intrinsics


def rescale_and_crop(
    images: Float[Tensor, "*#batch c h w"],
    intrinsics: Float[Tensor, "*#batch 3 3"],
    shape: tuple[int, int],
    intr_aug: bool = False,
    scale_range: tuple[float, float] = (0.77, 1.0),
    # valid_masks: Float[Tensor, "*#batch 1 h w"] | None = None,
    valid_masks: Float[Tensor, "*#batch 1 h w"] | None = None,
    depth: Float[Tensor, "*#batch 1 h w"] | None = None,
) -> tuple[
    Float[Tensor, "*#batch c h_out w_out"],  # updated images
    Float[Tensor, "*#batch 3 3"],  # updated intrinsics
    Float[Tensor, "*#batch 1 h_out w_out"] | None,  # updated valid_masks
    Float[Tensor, "*#batch 1 h_out w_out"] | None,  # updated valid_masks
]:
    # if type(images) == list:
    #     images_new = []
    #     intrinsics_new = []
    #     for i in range(len(images)):
    #         image = images[i]
    #         intrinsic = intrinsics[i]
            
    #         *_, h_in, w_in = image.shape
    #         h_out, w_out = shape

    #         scale_factor = max(h_out / h_in, w_out / w_in)
    #         h_scaled = round(h_in * scale_factor)
    #         w_scaled = round(w_in * scale_factor)
    #         image = F.resize(image, (h_scaled, w_scaled))
    #         image = F.center_crop(image, (h_out, w_out))
    #         images_new.append(image)
            
    #         intrinsic_new = intrinsic.clone()
    #         intrinsic_new[..., 0, 0] *= w_scaled / w_in  # fx
    #         intrinsic_new[..., 1, 1] *= h_scaled / h_in  # fy
    #         intrinsics_new.append(intrinsic_new)
        
    #     if valid_masks is not None:
    #         valid_masks_new = []
    #         for i in range(len(valid_masks)):
    #             valid_mask = valid_masks[i]
    #             valid_mask = rescale_valid_mask(valid_mask, (h_out, w_out))
    #             valid_mask = F.center_crop(valid_mask, (h_out, w_out))
    #             valid_masks_new.append(valid_mask)
    #         return torch.stack(images_new), torch.stack(intrinsics_new), torch.stack(valid_masks_new)
    #     else:
    #         return torch.stack(images_new), torch.stack(intrinsics_new)
    
    # else:
    if True:
        # we only support intr_aug for clean datasets
        *_, h_in, w_in = images.shape
        h_out, w_out = shape
        # assert h_out <= h_in and w_out <= w_in # to avoid the case that the image is too small, like co3d
        
        if intr_aug:
            scale = random.uniform(*scale_range)
            h_scale = round(h_out * scale)
            w_scale = round(w_out * scale)
        else:
            h_scale = h_out
            w_scale = w_out

        scale_factor = max(h_scale / h_in, w_scale / w_in)
        h_scaled = round(h_in * scale_factor)
        w_scaled = round(w_in * scale_factor)
        assert h_scaled == h_scale or w_scaled == w_scale

        # Reshape the images to the correct size. Assume we don't have to worry about
        # changing the intrinsics based on how the images are rounded.
        *batch, c, h, w = images.shape
        images = images.reshape(-1, c, h, w)
        images = torch.stack([rescale(image, (h_scaled, w_scaled)) for image in images])
        images = images.reshape(*batch, c, h_scaled, w_scaled)
        images, new_intrinsics = center_crop(images, intrinsics, (h_scale, w_scale))
        
        if intr_aug:
            images = F.resize(images, size=(h_out, w_out), interpolation=F.InterpolationMode.BILINEAR)
        
        

        if valid_masks is not None:
           
            valid_masks = valid_masks.reshape(-1, h, w)
            valid_masks = torch.stack([rescale_valid_mask(valid_mask, (h_scaled, w_scaled)) for valid_mask in valid_masks])
            valid_masks = valid_masks.reshape(*batch, h_scaled, w_scaled)
            
            valid_masks, _ = center_crop(valid_masks, intrinsics, (h_scale, w_scale))

            if intr_aug:
                valid_masks = F.resize(valid_masks, size=(h_out, w_out), interpolation=F.InterpolationMode.NEAREST)
                
            
        if depth is not None:
           
            depth = depth.reshape(-1, h, w)
            depth = torch.stack([rescale_valid_mask(valid_mask, (h_scaled, w_scaled)) for valid_mask in depth])
            depth = depth.reshape(*batch, h_scaled, w_scaled)
            
            depth, _ = center_crop(depth, intrinsics, (h_scale, w_scale))

            if intr_aug:
                depth = F.resize(depth, size=(h_out, w_out), interpolation=F.InterpolationMode.NEAREST)
             
        

        return images, new_intrinsics, valid_masks, depth


def apply_crop_shim_to_views(views: AnyViews, shape: tuple[int, int], intr_aug: bool = False) -> AnyViews:
    valid_mask = views.get("valid_mask", None)
    depth = views.get("depth", None)
    images, intrinsics, valid_mask, depth = rescale_and_crop(views["image"], views["intrinsics"], shape, valid_masks=valid_mask, depth=depth, intr_aug=intr_aug)
    
    out = {
        **views,
        "image": images,
        "intrinsics": intrinsics,
        "valid_mask": valid_mask,
        "depth": depth,    
    }

    return out

        

def apply_crop_shim(example: AnyExample, shape: tuple[int, int], intr_aug: bool = False) -> AnyExample:
    """Crop images in the example."""
    return {
        **example,
        "context": apply_crop_shim_to_views(example["context"], shape, intr_aug),
        "target": apply_crop_shim_to_views(example["target"], shape, intr_aug),
    }
