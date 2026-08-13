# import types
import torch

import matplotlib as plt
import numpy as np

from tdf import plot_udf_slice

if __name__ == "__main__":
    
    
    # dfl = torch.load("grid_normal.pht")
    
    # eikonal = torch.zeros_like(dfl[0])
    # for n in dfl:
    #     eikonal = eikonal + (n**2)
    # eikonal = torch.sqrt(eikonal)
    # eikonal = ((eikonal - 1)**2)
    
    
    eikonal, normal, pred_df, eik_gt, pseudo_gt_normal = torch.load("eikonal_normal.pth")

    print(eikonal.min(), eikonal.max(), eikonal.mean())

    b, d, h, w,  = eikonal.shape
    print("shape", eikonal.shape)
    z_slice = eikonal[0, d//2, :, :]
    plot_udf_slice(z_slice.detach().squeeze(), extent=[-1,1,-1,1], out_path="grid_normal_zsclice.png", title="debug eikonal")
    z_slice = pred_df[0, d//2, :, :]
    plot_udf_slice(z_slice.detach().squeeze(), extent=[-1,1,-1,1], out_path="grid_zsclice.png", title="debug dt df")
    z_slice = eik_gt[0, d//2, :, :]
    plot_udf_slice(z_slice.detach().squeeze(), extent=[-1,1,-1,1], out_path="grid_normal_gt_zsclice.png", title="debug eikonal")
    # z_slice = pred_df[0, d//2, :, :]
    # plot_udf_slice(z_slice.detach().squeeze(), extent=[-1,1,-1,1], out_path="grid_zsclice.png", title="debug dt df")

    # df = torch.load("dt_df_vals.pht")
    # b, d, h, w, c, = df.shape
    
    # z_slice = df[0, d//2, :, :]

    # grad_uv_x = torch.diff(z_slice, dim=1, append=z_slice[:, -1, None])
    # grad_uv_y = torch.diff(z_slice, dim=0, append=z_slice[-1,None, :])
    
    # norms = torch.cat([grad_uv_x, grad_uv_y, torch.zeros_like(grad_uv_x)], dim=-1) / z_slice
    # # norms = 0.05*torch.clamp(norms, min=-10, max=10)+0.5
    # # plot_udf_slice(grad_uv_x, extent=[-1,1,-1,1], out_path="debug_dt_df_gradx.png", title="debug dt df")
    # # plot_udf_slice(grad_uv_y, extent=[-1,1,-1,1], out_path="debug_dt_df_grady.png", title="debug dt df")
    # # plot_udf_slice(z_slice.squeeze(), extent=[-1,1,-1,1], out_path="debug_dt_df_zslice.png", title="debug dt df")
    
    # plot_udf_slice(norms, extent=[-1,1,-1,1], out_path="debug_dt_df_norm.png", title="debug dt df")