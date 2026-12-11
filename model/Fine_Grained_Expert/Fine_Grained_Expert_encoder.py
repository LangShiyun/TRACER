"""SAM-based Fine-Grained Evidence Stream (paper Section 3.2)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Sequence, Tuple, List
from .utils_sam import LayerNorm2d, resize_pos_embed, to_2tuple
from .utils_sam import FFN, PatchEmbed


def window_partition(
    x: torch.Tensor, window_size: int
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = (H + pad_h, W + pad_w)
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = (
        x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    )
    return (windows, (Hp, Wp))


def window_unpartition(
    windows: torch.Tensor,
    window_size: int,
    pad_hw: Tuple[int, int],
    hw: Tuple[int, int],
) -> torch.Tensor:
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(
        B, Hp // window_size, Wp // window_size, window_size, window_size, -1
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        rel_pos_resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        )
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos
    q_coords = torch.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = q_coords - k_coords + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[relative_coords.long()]


def add_decomposed_rel_pos(
    attn: torch.Tensor,
    q: torch.Tensor,
    rel_pos_h: torch.Tensor,
    rel_pos_w: torch.Tensor,
    q_size: Tuple[int, int],
    k_size: Tuple[int, int],
) -> torch.Tensor:
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)
    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)
    attn = (
        attn.view(B, q_h, q_w, k_h, k_w)
        + rel_h[:, :, :, :, None]
        + rel_w[:, :, :, None, :]
    ).view(B, q_h * q_w, k_h * k_w)
    return attn


class LoRALayer:
    def __init__(
        self, r: int, lora_alpha: int, lora_dropout: float, merge_weights: bool
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        self.merged = False
        self.merge_weights = merge_weights


class LoraLinear(nn.Linear, LoRALayer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(
            self,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            merge_weights=merge_weights,
        )
        self.fan_in_fan_out = fan_in_fan_out
        if r > 0:
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
            self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
            self.scaling = self.lora_alpha / self.r
            self.weight.requires_grad = False
        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, "lora_A"):
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def train(self, mode: bool = True):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w

        nn.Linear.train(self, mode)

    def forward(self, x: torch.Tensor):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w

        if self.r > 0 and (not self.merged):
            result = F.linear(x, T(self.weight), bias=self.bias)
            result += (
                self.lora_dropout(x)
                @ self.lora_A.transpose(0, 1)
                @ self.lora_B.transpose(0, 1)
                * self.scaling
            )
            return result
        else:
            return F.linear(x, T(self.weight), bias=self.bias)


class Attention(nn.Module):
    def __init__(
        self,
        embed_dims: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        use_rel_pos: bool = False,
        use_lora: bool = False,
        r=32,
        input_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_embed_dims = embed_dims // num_heads
        self.scale = head_embed_dims ** (-0.5)
        self.use_lora = use_lora
        self.qkv = nn.Linear(embed_dims, embed_dims * 3, bias=qkv_bias)
        if self.use_lora:
            self.qkv = LoraLinear(embed_dims, embed_dims * 3, r, bias=qkv_bias)
        self.proj = nn.Linear(embed_dims, embed_dims)
        if self.use_lora:
            self.proj = LoraLinear(embed_dims, embed_dims, r)
        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            assert (
                input_size is not None
            ), "Input size must be provided if using relative position embed."
            self.rel_pos_h = nn.Parameter(
                torch.zeros(2 * input_size[0] - 1, head_embed_dims)
            )
            self.rel_pos_w = nn.Parameter(
                torch.zeros(2 * input_size[1] - 1, head_embed_dims)
            )

    def forward(
        self,
        x: torch.Tensor,
        route_weight_attn=None,
        route_weight_proj=None,
        cross_hidden_states: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, H, W, _ = x.shape
        qkv = (
            self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
        if cross_hidden_states is not None:
            cross_tokens = cross_hidden_states.to(dtype=x.dtype)
            cross_qkv = (
                self.qkv(cross_tokens)
                .reshape(B, cross_tokens.shape[1], 3, self.num_heads, -1)
                .permute(2, 0, 3, 1, 4)
            )
            _, k_cross, v_cross = cross_qkv.reshape(
                3, B * self.num_heads, cross_tokens.shape[1], -1
            ).unbind(0)
            attn_self = q * self.scale @ k.transpose(-2, -1)
            if self.use_rel_pos:
                attn_self = add_decomposed_rel_pos(
                    attn_self, q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W)
                )
            attn_cross = q * self.scale @ k_cross.transpose(-2, -1)
            attn = torch.cat([attn_self, attn_cross], dim=-1)
            v = torch.cat([v, v_cross], dim=-2)
        else:
            attn = q * self.scale @ k.transpose(-2, -1)
            if self.use_rel_pos:
                attn = add_decomposed_rel_pos(
                    attn, q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W)
                )
        attn = attn.softmax(dim=-1)
        x = (
            (attn @ v)
            .view(B, self.num_heads, H, W, -1)
            .permute(0, 2, 3, 1, 4)
            .reshape(B, H, W, -1)
        )
        x = self.proj(x)
        return x


class FineGrainedExpertLayer(nn.Module):
    def __init__(
        self,
        embed_dims: int,
        num_heads: int,
        feedforward_channels: int,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        num_fcs: int = 2,
        qkv_bias: bool = True,
        act_cfg: dict = dict(type="GELU"),
        norm_cfg: dict = dict(type="LN"),
        use_rel_pos: bool = False,
        window_size: int = 0,
        input_size: Optional[Tuple[int, int]] = None,
        use_lora: bool = False,
        r: int = 32,
        gradient_checkpointing: bool = False,
        enable_cross_attention: bool = False,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.window_size = window_size
        self.gradient_checkpointing = gradient_checkpointing
        self.enable_cross_attention = enable_cross_attention
        self.ln1 = nn.LayerNorm(embed_dims, eps=1e-06)
        self.attn = Attention(
            embed_dims=embed_dims,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            input_size=input_size if window_size == 0 else (window_size, window_size),
            use_lora=use_lora,
            r=r,
        )
        self.ln2 = nn.LayerNorm(embed_dims, eps=1e-06)
        self.ffn = FFN(
            embed_dims=embed_dims,
            feedforward_channels=feedforward_channels,
            num_fcs=num_fcs,
            ffn_drop=drop_rate,
            dropout_layer=dict(type="DropPath", drop_prob=drop_path_rate),
            act_cfg=act_cfg,
        )

    @property
    def norm1(self):
        return self.ln1

    @property
    def norm2(self):
        return self.ln2

    def _forward_impl(self, x, cross_hidden_states=None):
        shortcut = x
        x = self.ln1(x)
        route_weight_attn = None
        route_weight_proj = None
        if self.window_size > 0:
            H, W = (x.shape[1], x.shape[2])
            x, pad_hw = window_partition(x, self.window_size)
            if self.enable_cross_attention and cross_hidden_states is not None:
                windows_per_image = (
                    pad_hw[0] // self.window_size * (pad_hw[1] // self.window_size)
                )
                B, N, C = cross_hidden_states.shape
                cross_hidden_states = (
                    cross_hidden_states.unsqueeze(1)
                    .expand(B, windows_per_image, N, C)
                    .reshape(B * windows_per_image, N, C)
                )
        attn_cross = cross_hidden_states if self.enable_cross_attention else None
        x = self.attn(
            x, route_weight_attn, route_weight_proj, cross_hidden_states=attn_cross
        )
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = shortcut + x
        x = self.ffn(self.ln2(x), identity=x)
        return x

    def forward(self, x, cross_hidden_states: Optional[torch.Tensor] = None):
        return self._forward_impl(x, cross_hidden_states)


class FineGrainedEncoder(nn.Module):
    arch_zoo = {
        **dict.fromkeys(
            ["b", "base"],
            {
                "embed_dims": 768,
                "num_layers": 12,
                "num_heads": 12,
                "feedforward_channels": 3072,
                "global_attn_indexes": [2, 5, 8, 11],
            },
        ),
        **dict.fromkeys(
            ["l", "large"],
            {
                "embed_dims": 1024,
                "num_layers": 24,
                "num_heads": 16,
                "feedforward_channels": 4096,
                "global_attn_indexes": [5, 11, 17, 23],
            },
        ),
        **dict.fromkeys(
            ["h", "huge"],
            {
                "embed_dims": 1280,
                "num_layers": 32,
                "num_heads": 16,
                "feedforward_channels": 5120,
                "global_attn_indexes": [7, 15, 23, 31],
            },
        ),
    }
    OUT_TYPES = {"raw", "featmap", "avg_featmap"}

    def __init__(
        self,
        arch: str = "base",
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        out_channels: int = 256,
        out_indices: int = -1,
        out_type: str = "raw",
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        qkv_bias: bool = True,
        use_abs_pos: bool = True,
        use_rel_pos: bool = True,
        window_size: int = 14,
        norm_cfg: dict = dict(type="LN", eps=1e-06),
        frozen_stages: int = -1,
        interpolate_mode: str = "bicubic",
        patch_cfg: dict = dict(),
        layer_cfgs: dict = dict(),
        use_lora: bool = False,
        r=32,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        if isinstance(arch, str):
            arch = arch.lower()
            assert arch in set(
                self.arch_zoo
            ), f"Arch {arch} is not in default archs {set(self.arch_zoo)}"
            self.arch_settings = self.arch_zoo[arch]
        else:
            essential_keys = {
                "embed_dims",
                "num_layers",
                "num_heads",
                "feedforward_channels",
            }
            assert isinstance(arch, dict) and essential_keys <= set(
                arch
            ), f"Custom arch needs a dict with keys {essential_keys}"
            self.arch_settings = arch
        self.embed_dims = self.arch_settings["embed_dims"]
        self.num_layers = self.arch_settings["num_layers"]
        self.global_attn_indexes = self.arch_settings["global_attn_indexes"]
        self.img_size = to_2tuple(img_size)
        self.use_lora = use_lora
        self.r = r
        _patch_cfg = dict(
            in_channels=in_channels,
            input_size=img_size,
            embed_dims=self.embed_dims,
            conv_type="Conv2d",
            kernel_size=patch_size,
            stride=patch_size,
        )
        _patch_cfg.update(patch_cfg)
        self.patch_embed = PatchEmbed(**_patch_cfg)
        self.patch_resolution = self.patch_embed.init_out_size
        if out_type not in self.OUT_TYPES:
            raise ValueError(
                f"Unsupported `out_type` {out_type}, please choose from {self.OUT_TYPES}"
            )
        self.out_type = out_type
        self.use_abs_pos = use_abs_pos
        self.interpolate_mode = interpolate_mode
        if use_abs_pos:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, *self.patch_resolution, self.embed_dims)
            )
            self.drop_after_pos = nn.Dropout(p=drop_rate)
            self._register_load_state_dict_pre_hook(self._prepare_pos_embed)
        if isinstance(out_indices, int):
            out_indices = [out_indices]
        assert isinstance(
            out_indices, Sequence
        ), f'"out_indices" must by a sequence or int, get {type(out_indices)} instead.'
        for i, index in enumerate(out_indices):
            if index < 0:
                out_indices[i] = self.num_layers + index
            assert (
                0 <= out_indices[i] <= self.num_layers
            ), f"Invalid out_indices {index}"
        self.out_indices = out_indices
        dpr = np.linspace(0, drop_path_rate, self.num_layers)
        self.layers = nn.ModuleList()
        if isinstance(layer_cfgs, dict):
            layer_cfgs = [layer_cfgs] * self.num_layers
        for i in range(self.num_layers):
            _layer_cfg = dict(
                embed_dims=self.embed_dims,
                num_heads=self.arch_settings["num_heads"],
                feedforward_channels=self.arch_settings["feedforward_channels"],
                drop_rate=drop_rate,
                drop_path_rate=dpr[i],
                qkv_bias=qkv_bias,
                window_size=window_size if i not in self.global_attn_indexes else 0,
                input_size=self.patch_resolution,
                use_rel_pos=use_rel_pos,
                use_lora=self.use_lora,
                r=self.r,
                gradient_checkpointing=gradient_checkpointing,
                enable_cross_attention=i % 8 != 0,
                norm_cfg=norm_cfg,
            )
            _layer_cfg.update(layer_cfgs[i])
            self.layers.append(FineGrainedExpertLayer(**_layer_cfg))
        self.out_channels = out_channels
        if self.out_channels > 0:
            self.channel_reduction = nn.Sequential(
                nn.Conv2d(self.embed_dims, out_channels, kernel_size=1, bias=False),
                LayerNorm2d(out_channels, eps=1e-06),
                nn.Conv2d(
                    out_channels, out_channels, kernel_size=3, padding=1, bias=False
                ),
                LayerNorm2d(out_channels, eps=1e-06),
            )
        self.mean = ([123.675, 116.28, 103.53],)
        self.std = [58.395, 57.12, 57.375]
        self.frozen_stages = frozen_stages
        self.gradient_checkpointing = gradient_checkpointing

    def forward(
        self,
        x: torch.Tensor,
        cross_hidden_states: Optional[List[torch.Tensor]] = None,
        return_hidden_states: bool = False,
    ) -> List[torch.Tensor]:
        B, C, H, W = x.size()
        if x.dtype != self.pos_embed.dtype:
            x = x.to(self.pos_embed.dtype)
        x, patch_resolution = self.patch_embed(x)
        x = x.view(B, patch_resolution[0], patch_resolution[1], self.embed_dims)
        if self.use_abs_pos:
            resized_pos_embed = resize_pos_embed(
                self.pos_embed.flatten(1, 2),
                self.patch_resolution,
                patch_resolution,
                mode=self.interpolate_mode,
                num_extra_tokens=0,
            )
            x = x + resized_pos_embed.view(1, *patch_resolution, self.embed_dims)
            x = self.drop_after_pos(x)
        outs = []
        all_hidden_states = [] if return_hidden_states else None
        for i, layer in enumerate(self.layers):
            layer_cross = None
            if cross_hidden_states is not None:
                if isinstance(cross_hidden_states, (list, tuple)):
                    if i < len(cross_hidden_states):
                        layer_cross = cross_hidden_states[i]
                else:
                    layer_cross = cross_hidden_states
            x = layer(x, cross_hidden_states=layer_cross)
            if return_hidden_states:
                all_hidden_states.append(x)
            if i in self.out_indices:
                x_reshape = x.permute(0, 3, 1, 2).contiguous()
                if self.out_channels > 0:
                    x_reshape = self.channel_reduction(x_reshape)
                outs.append(self._format_output(x_reshape))
        if return_hidden_states:
            return (outs, all_hidden_states)
        return outs

    def _format_output(self, x) -> torch.Tensor:
        if self.out_type == "raw" or self.out_type == "featmap":
            return x
        elif self.out_type == "avg_featmap":
            x = x.flatten(2).permute(0, 2, 1)
            return x.mean(dim=1)

    def _prepare_pos_embed(self, state_dict, prefix, *args, **kwargs):
        name = prefix + "pos_embed"
        if name not in state_dict.keys():
            return
        ckpt_pos_embed_shape = state_dict[name].shape
        if self.pos_embed.shape != ckpt_pos_embed_shape:
            ckpt_pos_embed_shape = ckpt_pos_embed_shape[1:3]
            pos_embed_shape = self.patch_embed.init_out_size
            flattened_pos_embed = state_dict[name].flatten(1, 2)
            resized_pos_embed = resize_pos_embed(
                flattened_pos_embed,
                ckpt_pos_embed_shape,
                pos_embed_shape,
                self.interpolate_mode,
                0,
            )
            state_dict[name] = resized_pos_embed.view(
                1, *pos_embed_shape, self.embed_dims
            )

    def _prepare_relative_position(self, state_dict, prefix, *args, **kwargs):
        state_dict_model = self.state_dict()
        all_keys = list(state_dict_model.keys())
        for key in all_keys:
            if "rel_pos_" in key:
                ckpt_key = prefix + key
                if ckpt_key not in state_dict:
                    continue
                relative_position_pretrained = state_dict[ckpt_key]
                relative_position_current = state_dict_model[key]
                L1, _ = relative_position_pretrained.size()
                L2, _ = relative_position_current.size()
                if L1 != L2:
                    new_rel_pos = F.interpolate(
                        relative_position_pretrained.reshape(1, L1, -1).permute(
                            0, 2, 1
                        ),
                        size=L2,
                        mode="linear",
                    )
                    new_rel_pos = new_rel_pos.reshape(-1, L2).permute(1, 0)
                    state_dict[ckpt_key] = new_rel_pos
