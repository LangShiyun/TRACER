"""SAM-based Fine-Grained Evidence Stream (paper Section 3.2)."""
import torch.nn as nn
from .Fine_Grained_Expert_encoder import FineGrainedEncoder
from .Fine_Grained_Expert_decoder import FineGrainedDecoder


class FineGrainedExpert(nn.Module):
    def __init__(self, backbone_cfg, head_cfg):
        super().__init__()
        self.backbone = FineGrainedEncoder(**backbone_cfg)
        self.decode_head = FineGrainedDecoder(**head_cfg)

    def forward(self, x):
        x = self.backbone(x)
        sam_encoder_feature = x[-1]
        sam_decoder_feature, mask_token, seg_logits = self.decode_head(x)
        return (sam_encoder_feature, sam_decoder_feature, mask_token, seg_logits)


backbone_cfg = dict(
    arch="huge",
    img_size=1024,
    window_size=14,
    frozen_stages=32,
    use_lora=True,
    r=64,
    gradient_checkpointing=False,
)
head_cfg = dict(
    in_channels=[256],
    in_index=[0],
    channels=256 // 8,
    dropout_ratio=0.1,
    num_classes=2,
    align_corners=False,
)
