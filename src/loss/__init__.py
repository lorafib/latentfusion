from .loss import Loss
from .loss_depth import LossDepth, LossDepthCfgWrapper
from .loss_lpips import LossLpips, LossLpipsCfgWrapper
from .loss_mse import LossMse, LossMseCfgWrapper
from .loss_depth_gt import LossDepthGT, LossDepthGTCfgWrapper
from .loss_pose_gt import LossPoseGT, LossPoseGTCfgWrapper
from .loss_depth_consis import LossDepthConsis, LossDepthConsisCfgWrapper
LOSSES = {
    LossDepthCfgWrapper: LossDepth,
    LossLpipsCfgWrapper: LossLpips,
    LossMseCfgWrapper: LossMse,
    LossDepthGTCfgWrapper: LossDepthGT,
    LossPoseGTCfgWrapper: LossPoseGT,
    LossDepthConsisCfgWrapper: LossDepthConsis,
}

LossCfgWrapper = LossDepthCfgWrapper | LossLpipsCfgWrapper | LossMseCfgWrapper | LossDepthGTCfgWrapper | LossPoseGTCfgWrapper | LossDepthConsisCfgWrapper

def get_losses(cfgs: list[LossCfgWrapper]) -> list[Loss]:
    return [LOSSES[type(cfg)](cfg) for cfg in cfgs]
