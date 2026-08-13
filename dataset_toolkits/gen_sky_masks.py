
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
import torch
import numpy as np
import torchvision.transforms as tf

gpus=4
to_tensor = tf.ToTensor()
def load_frames(frames):
    with ThreadPoolExecutor(max_workers=gpus*16) as executor:
        # Create a list to store futures with their original indices
        futures_with_idx = []
        for idx, file_path in enumerate(frames):
            file_path = file_path["file_path"]# .replace("images", "images_4")
            futures_with_idx.append(
                (
                    idx,
                    executor.submit(
                        lambda p: to_tensor(Image.open(p).convert("RGB")),
                        file_path,
                    ),
                )
            )
        
        # Pre-allocate list with correct size to maintain order
        torch_images = [None] * len(frames)
        for idx, future in futures_with_idx:
            torch_images[idx] = future.result()
        # Check if all images have the same size
        sizes = set(img.shape for img in torch_images)
        if len(sizes) == 1:
            torch_images = torch.stack(torch_images)
    # Return as list if images have different sizes
    return torch_images


import timeit
import os
from pathlib import Path
def segment_sky(onnx_session, images):
    """
    Runs sky segmentation inference using ONNX model.

    Args:
        onnx_session: ONNX runtime session
        input_size: Target size for model input (width, height)
        image: Input image in BGR format

    Returns:
        np.ndarray: Segmentation mask
    """
    start = timeit.default_timer()
    
    # for idx, path in paths:
    #     file_path = file_path["file_path"].replace("images", "sky_mask")
    #     os.makedirs(Path(file_path).parent, exist_ok=True)
    #     if Path(file_path).exists():
    #         self.to_tensor(Image.open(p).convert("RGB"))
        
    
    # # Pre process:Resize, BGR->RGB, Transpose, PyTorch standardization, float32 cast
    tmp = images.clone()
    
    mean    = torch.tensor([[[[0.485]], [[0.456]], [[0.406]]]])
    std     = torch.tensor([[[[0.229]], [[0.224]], [[0.225]]]])
    tmp = (tmp - mean) / std
    tmp = torch.nn.functional.interpolate(tmp, (320,320))
    x = tmp.numpy()

    print(images.shape, "images", images.min(), images.max())
    with ThreadPoolExecutor(max_workers=gpus*16) as executor:
        # Create a list to store futures with their original indices
        onnx_result = []
        for idx in range(x.shape[0]):
            # Inference
            input_name = onnx_session.get_inputs()[0].name
            output_name = onnx_session.get_outputs()[0].name
            onnx_result += []
            onnx_result.append(
                (
                    idx,
                    executor.submit(
                        lambda x: onnx_session.run([output_name], {input_name: x}),
                        x[idx,None],
                    ),
                )
            )
        
        # Pre-allocate list with correct size to maintain order
        masks = [None] * x.shape[0]
        for idx, future in onnx_result:
            masks[idx] = future.result()
        # Check if all images have the same size
         # Post process
        masks = np.array(masks).squeeze()
        min_value = np.min(masks)
        max_value = np.max(masks)
        masks = 1. - (masks - min_value) / (max_value - min_value)
        masks = torch.nn.functional.interpolate(torch.tensor(masks).unsqueeze(1), images.shape[2:])
        # print("sky maks mean", masks.mean())
        # Return as list if images have different sizes
        print("sky segmentation took", timeit.default_timer() - start, "for imgs", x.shape[0])
        return masks
    
    
    # onnx_result = []
    # for i in range(x.shape[0]):

    # # Post process
    # onnx_result = np.array(onnx_result).squeeze()
    # min_value = np.min(onnx_result)
    # max_value = np.max(onnx_result)
    # onnx_result = (onnx_result - min_value) / (max_value - min_value)
    # onnx_result = torch.nn.functional.interpolate(torch.tensor(onnx_result).unsqueeze(1), images.shape[2:])

    # return onnx_result


if "__main__" == __name__:
    
    import onnxruntime
    from huggingface_hub import hf_hub_download
    root = "/path/to/datasets/DL3DV/DL3DV-10K"
    subdirs = ["1K", "3K", "4K", "5K", "6K", "7K", "8K", "9K", "2K", "10K", "11K"]
    # Load ONNX model. Same weight VGGT's demo uses; resolved through the
    # Hugging Face cache so an offline cluster only needs HF_HOME set.
    skyseg_path = hf_hub_download(
        "JianyuanWang/skyseg", "skyseg.onnx",
        revision="3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f",
    )
    sess_opts = onnxruntime.SessionOptions()
    sess_opts.inter_op_num_threads = gpus*16
    sess_opts.intra_op_num_threads = gpus*16
    onnx_session = onnxruntime.InferenceSession(skyseg_path, sess_opts)

    # Helper to save mask
    def save_mask(mask_tensor, save_path):
        mask_np = mask_tensor.squeeze().cpu().numpy()
        mask_img = Image.fromarray((mask_np * 255).astype(np.uint8))
        mask_img.save(save_path)

    for subdir in subdirs:
        subdir_path = Path(root) / subdir
        if not subdir_path.exists():
            continue
        # shuffle list
        scene_list = os.listdir(subdir_path)
        # idx = np.arange(len(scene_list))
        np.random.shuffle(scene_list)
        # scene_list = [scene_list[i] for i in idx]
        for scene in scene_list:            
            if "." in scene: continue
            if subdir == "DL3DV-10K-Benchmark":
                scene = scene+"/nerfstudio"
            scene_path = subdir_path / scene
            images_dir = scene_path / "images_4"
            
            print(scene_path)
            
            sky_mask_dir = scene_path / "sky-mask"
            os.makedirs(sky_mask_dir, exist_ok=True)
            if not images_dir.exists():
                continue
            if Path(sky_mask_dir/"done").exists():
                print(sky_mask_dir/"done", "exists")
                continue
            # Gather image file paths
            image_files = sorted([f for f in images_dir.glob("*") if f.suffix.lower() in [".jpg", ".png"]])
            frames = [{"file_path": str(f)} for f in image_files]
            if not frames:
                continue
            print("#frames", len(frames))
            # Load images
            try:
                images = load_frames(frames)  # Assuming load_frames is not a method, pass None for self
            except:
                continue
            # Segment sky
            masks = segment_sky(onnx_session, images)
            # Save masks
            for i, frame in enumerate(frames):
                mask_path = sky_mask_dir / Path(frame["file_path"]).name
                print("save", mask_path)
                save_mask(masks[i], mask_path)
    
            os.system(f"touch {sky_mask_dir}/done")