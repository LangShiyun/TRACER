# coding=utf-8
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TRACER: Dual Evidence Modeling for Generalizable Image Forgery Detection.

The top-level architecture assembles the Logical Expert, Fine-Grained Expert,
and BES projectors. Hybrid Layer Interaction selects their exchange depths.
"""
from typing import Any, Optional
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers.generation import GenerationMixin
from .Logical_Expert.configuration_qwen3_vl import LogicalExpertConfig
from .Logical_Expert.Logical_Expert import LogicalExpertPreTrainedModel, LogicalExpert
from .Fine_Grained_Expert.Fine_Grained_Expert import (
    FineGrainedExpert,
    backbone_cfg,
    head_cfg,
)

from dataclasses import dataclass
from transformers.cache_utils import Cache
from transformers.utils import ModelOutput
from .Fine_Grained_Expert.utils_sam import resize_pos_embed

# Evidence-mask and language outputs.

@dataclass
class TRACEROutput(ModelOutput):
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[tuple[torch.FloatTensor]] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None
    sam_decoder_feature: Optional[torch.FloatTensor] = None
    mask_token: Optional[torch.FloatTensor] = None
    seg_logits: Optional[torch.FloatTensor] = None

# Hybrid Layer Interaction: paper Section 3.4 and Table 9.

def align_fine_grained_layers(
    num_fine_grained_layers: int, num_logical_layers: int
) -> list[int]:
    """Map every logical layer to the corresponding fine-grained depth."""
    if num_fine_grained_layers <= 0 or num_logical_layers <= 0:
        raise ValueError("Both evidence streams must contain at least one layer")
    return [
        i * num_fine_grained_layers // num_logical_layers
        for i in range(num_logical_layers)
    ]


def is_interaction_layer(logical_layer_index: int) -> bool:
    """BES is applied at every third logical layer, starting at index 2."""
    return (logical_layer_index + 1) % 3 == 0


def get_interaction_pairs(
    num_fine_grained_layers: int = 32, num_logical_layers: int = 36
) -> list[tuple[int, int]]:
    """Return (fine_grained_index, logical_index), as ordered in Table 9."""
    aligned = align_fine_grained_layers(num_fine_grained_layers, num_logical_layers)
    return [
        (aligned[i], i) for i in range(num_logical_layers) if is_interaction_layer(i)
    ]

# Bidirectional Evidence Sharing (BES) and the two Bridging Projectors.

class BridgingProjector(nn.Module):
    def __init__(self, input_dim, output_dim, expansion_ratio=2, dropout=0.0):
        super().__init__()
        hidden_dim = int(max(input_dim, output_dim) * expansion_ratio)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim, bias=True),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x):
        return self.norm(self.net(x))


def build_bidirectional_evidence_sharing(tracer, original_images):
    sam_batch, valid_mask = tracer._prepare_fine_grained_batch(original_images)
    if sam_batch is None:
        return (None, None)
    backbone = tracer.fine_grained_expert.backbone
    B = sam_batch.shape[0]
    sam_state, patch_resolution = backbone.patch_embed(sam_batch)
    sam_state = sam_state.view(
        B, patch_resolution[0], patch_resolution[1], backbone.embed_dims
    )
    if backbone.use_abs_pos:
        resized_pos_embed = resize_pos_embed(
            backbone.pos_embed.flatten(1, 2),
            backbone.patch_resolution,
            patch_resolution,
            mode=backbone.interpolate_mode,
            num_extra_tokens=0,
        )
        sam_state = sam_state + resized_pos_embed.view(
            1, *patch_resolution, backbone.embed_dims
        )
        sam_state = backbone.drop_after_pos(sam_state)
    sam_layers = backbone.layers
    sam_outs = []
    sam_layer_idx = 0
    out_indices = set(backbone.out_indices)
    interactive_layers = align_fine_grained_layers(
        backbone.num_layers,
        tracer.logical_expert.language_model.config.num_hidden_layers,
    )
    if (
        len(interactive_layers)
        < tracer.logical_expert.language_model.config.num_hidden_layers
    ):
        return (None, None)
    num_llm_layers = tracer.logical_expert.language_model.config.num_hidden_layers
    layerwise_tokens_to_llm = [None] * num_llm_layers

    def collect_output(layer_idx: int):
        if layer_idx not in out_indices:
            return
        x_reshape = sam_state.permute(0, 3, 1, 2).contiguous()
        if backbone.out_channels > 0:
            x_reshape = backbone.channel_reduction(x_reshape)
        sam_outs.append(backbone._format_output(x_reshape))

    def run_sam_to_layer(target_idx: int):
        nonlocal sam_state, sam_layer_idx
        while sam_layer_idx < target_idx:
            sam_state = sam_layers[sam_layer_idx](sam_state, cross_hidden_states=None)
            collect_output(sam_layer_idx)
            sam_layer_idx += 1

    def cross_fn(layer_idx: int, llm_hidden_states: torch.Tensor):
        nonlocal sam_state, sam_layer_idx
        target_idx = interactive_layers[layer_idx]
        run_sam_to_layer(target_idx)
        do_interaction = is_interaction_layer(layer_idx)
        if not do_interaction:
            return None
        if sam_layer_idx >= len(sam_layers):
            return None
        current_sam_input = sam_state
        B_sam, H_sam, W_sam, C_sam = current_sam_input.shape
        sam_tokens_flat = current_sam_input.reshape(B_sam, -1, C_sam)
        tokens_to_llm = tracer.fine_to_logical_projector(sam_tokens_flat)
        if valid_mask is not None:
            tokens_to_llm = tokens_to_llm * valid_mask.view(B_sam, 1, 1)
        tokens_to_llm = tokens_to_llm.to(dtype=llm_hidden_states.dtype)
        layerwise_tokens_to_llm[layer_idx] = tokens_to_llm
        tokens_to_sam = tracer.logical_to_fine_projector(llm_hidden_states)
        if valid_mask is not None:
            tokens_to_sam = tokens_to_sam * valid_mask.view(B_sam, 1, 1)
        tokens_to_sam = tokens_to_sam.to(dtype=sam_state.dtype)
        sam_state = sam_layers[sam_layer_idx](
            sam_state, cross_hidden_states=tokens_to_sam
        )
        collect_output(sam_layer_idx)
        sam_layer_idx += 1
        return tokens_to_llm

    def finalize(llm_hidden_states: torch.Tensor):
        if sam_layer_idx < len(sam_layers):
            run_sam_to_layer(len(sam_layers))
        return (sam_outs, valid_mask, layerwise_tokens_to_llm)

    return (cross_fn, finalize)

# Overall TRACER architecture.

class TRACER(LogicalExpertPreTrainedModel, GenerationMixin):
    _checkpoint_conversion_mapping = {}
    _tied_weights_keys = ["lm_head.weight"]
    accepts_loss_kwargs = False
    config: LogicalExpertConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = LogicalExpert(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size, config.text_config.vocab_size, bias=False
        )
        self.sam = FineGrainedExpert(backbone_cfg, head_cfg)
        self.sam_embed_dim = self.sam.backbone.embed_dims
        self.sam_to_llm_proj = BridgingProjector(
            input_dim=self.sam_embed_dim,
            output_dim=config.text_config.hidden_size,
            expansion_ratio=2,
        )
        self.llm_to_sam_proj = BridgingProjector(
            input_dim=config.text_config.hidden_size,
            output_dim=self.sam_embed_dim,
            expansion_ratio=1,
            dropout=0.1,
        )
        self._cached_sam_cross_hidden_states = None
        self.post_init()

    # Properties expose paper terminology without registering duplicate modules.
    # Keep model.*, sam.*, sam_to_llm_proj.*, and llm_to_sam_proj.* in the checkpoint.
    @property
    def logical_expert(self):
        return self.model

    @property
    def fine_grained_expert(self):
        return self.sam

    @property
    def fine_to_logical_projector(self):
        return self.sam_to_llm_proj

    @property
    def logical_to_fine_projector(self):
        return self.llm_to_sam_proj

    def _prepare_fine_grained_batch(self, original_images):
        if (
            original_images is None
            or not isinstance(original_images, list)
            or len(original_images) == 0
        ):
            return (None, None)
        device = self.lm_head.weight.device
        sam_dtype = self.sam.backbone.pos_embed.dtype
        batch_images = []
        valid_mask = []
        for sample_images in original_images:
            img = None
            if isinstance(sample_images, Image.Image):
                img = sample_images
            elif (
                isinstance(sample_images, list)
                and len(sample_images) > 0
                and isinstance(sample_images[0], Image.Image)
            ):
                img = sample_images[0]
            if img is not None:
                img = img.resize((1024, 1024), Image.BILINEAR)
                img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float()
                batch_images.append(img_tensor)
                valid_mask.append(True)
            else:
                batch_images.append(torch.zeros(3, 1024, 1024, dtype=torch.float32))
                valid_mask.append(False)
        if not batch_images:
            return (None, None)
        sam_batch = torch.stack(batch_images, dim=0).to(device=device, dtype=sam_dtype)
        mean = torch.tensor(
            [123.675, 116.28, 103.53], device=device, dtype=sam_dtype
        ).view(1, 3, 1, 1)
        std = torch.tensor(
            [58.395, 57.12, 57.375], device=device, dtype=sam_dtype
        ).view(1, 3, 1, 1)
        sam_batch = (sam_batch - mean) / std
        valid_mask = torch.tensor(valid_mask, device=device, dtype=sam_dtype)
        return (sam_batch, valid_mask)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def set_decoder(self, decoder):
        self.model.set_decoder(decoder)

    def get_decoder(self):
        return self.model.get_decoder()

    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: Optional[torch.LongTensor] = None,
    ):
        return self.model.get_video_features(pixel_values_videos, video_grid_thw)

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: Optional[torch.LongTensor] = None,
    ):
        return self.model.get_image_features(pixel_values, image_grid_thw)

    @property
    def language_model(self):
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        cache_position=None,
        logits_to_keep=0,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cross_hidden_states=None,
        original_images=None,
        **kwargs
    ):
        """Run joint image/text prefill or one cached decoding step.

        Training labels and loss computation are not part of this release.
        The public pipeline processes one image per request.
        """
        if (
            kwargs.pop("labels", None) is not None
            or kwargs.pop("segmentation_masks", None) is not None
        ):
            raise ValueError(
                "This release supports inference only; training targets are not accepted."
            )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )
        finalize_sam = None
        sam_decoder_feature = mask_token = seg_logits = None
        is_prefill = True
        if cache_position is not None:
            is_prefill = int(cache_position[0]) == 0
        elif past_key_values is not None:
            is_prefill = past_key_values.get_seq_length() == 0
        if is_prefill:
            self._cached_sam_cross_hidden_states = None
        model_cross_hidden_states = cross_hidden_states
        if model_cross_hidden_states is None:
            if original_images is not None and is_prefill:
                model_cross_hidden_states, finalize_sam = build_bidirectional_evidence_sharing(
                    self, original_images
                )
            elif not is_prefill and self._cached_sam_cross_hidden_states is not None:
                model_cross_hidden_states = self._cached_sam_cross_hidden_states
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            output_attentions=output_attentions,
            output_hidden_states=False,
            return_dict=True,
            cross_hidden_states=model_cross_hidden_states,
            **kwargs
        )
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(outputs.last_hidden_state[:, slice_indices, :])
        if finalize_sam is not None:
            sam_outs, valid_mask, tokens_to_llm = finalize_sam(None)
            self._cached_sam_cross_hidden_states = tokens_to_llm
            if sam_outs:
                sam_decoder_feature, mask_token, seg_logits = self.sam.decode_head(
                    sam_outs
                )
                if valid_mask is not None:
                    mask_4d = valid_mask.view(-1, 1, 1, 1)
                    sam_decoder_feature = sam_decoder_feature * mask_4d
                    mask_token = mask_token * valid_mask.view(-1, 1, 1)
                    seg_logits = seg_logits * mask_4d
        result = TRACEROutput(
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
            sam_decoder_feature=sam_decoder_feature,
            mask_token=mask_token,
            seg_logits=seg_logits,
        )
        return result if return_dict else result.to_tuple()

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        original_images=None,
        **kwargs
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            use_cache=use_cache,
            **kwargs
        )
        model_inputs["position_ids"] = None
        current_cache_pos = int(cache_position[0]) if cache_position is not None else 0
        if current_cache_pos != 0:
            model_inputs["pixel_values"] = None
            model_inputs["pixel_values_videos"] = None
            model_inputs["original_images"] = None
            if self._cached_sam_cross_hidden_states is not None:
                model_inputs[
                    "cross_hidden_states"
                ] = self._cached_sam_cross_hidden_states
        else:
            self._cached_sam_cross_hidden_states = None
            if original_images is not None:
                model_inputs["original_images"] = original_images
        return model_inputs

    def _get_image_nums_and_video_nums(
        self,
        input_ids: Optional[torch.LongTensor],
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get the number of images and videos for each sample to calculate the separation length of the sample tensor.
        These parameters are not passed through the processor to avoid unpredictable impacts from interface modifications.

        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary.

        Returns:
            image_nums (`torch.LongTensor` of shape `(batch_size, num_images_sample)`)
            video_nums (`torch.LongTensor` of shape `(batch_size, num_videos_sample)`)
        """
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id
        if inputs_embeds is not None:
            vision_start_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.tensor(
                        vision_start_token_id,
                        dtype=torch.long,
                        device=inputs_embeds.device,
                    )
                )
            )[..., 0]
            image_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.tensor(
                        image_token_id, dtype=torch.long, device=inputs_embeds.device
                    )
                )
            )[..., 0]
            video_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.tensor(
                        video_token_id, dtype=torch.long, device=inputs_embeds.device
                    )
                )
            )[..., 0]
        else:
            vision_start_mask = input_ids == vision_start_token_id
            image_mask = input_ids == image_token_id
            video_mask = input_ids == video_token_id
        vision_first_mask = torch.roll(vision_start_mask, shifts=1, dims=1)
        image_nums = torch.sum(vision_first_mask & image_mask, dim=1)
        video_nums = torch.sum(vision_first_mask & video_mask, dim=1)
        return (image_nums, video_nums)

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: Optional[torch.LongTensor] = None,
        **model_kwargs
    ) -> tuple[torch.LongTensor, dict[str, Any]]:
        if expand_size == 1:
            return (input_ids, model_kwargs)
        visual_keys = [
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "second_per_grid_ts",
        ]

        def _expand_dict_for_generation_visual(dict_to_expand):
            image_grid_thw = model_kwargs.get("image_grid_thw", None)
            video_grid_thw = model_kwargs.get("video_grid_thw", None)
            image_nums, video_nums = self._get_image_nums_and_video_nums(
                input_ids, inputs_embeds=model_kwargs.get("inputs_embeds", None)
            )

            def _repeat_interleave_samples(x, lengths, repeat_times):
                samples = torch.split(x, lengths)
                repeat_args = [repeat_times] + [1] * (x.dim() - 1)
                result = torch.cat(
                    [sample.repeat(*repeat_args) for sample in samples], dim=0
                )
                return result

            for key in dict_to_expand:
                if key == "pixel_values":
                    samples = torch.split(image_grid_thw, list(image_nums))
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "image_grid_thw":
                    lengths = list(image_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "pixel_values_videos":
                    samples = torch.split(video_grid_thw, list(video_nums))
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "video_grid_thw":
                    lengths = list(video_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "second_per_grid_ts":
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key],
                        lengths=list(video_nums),
                        repeat_times=expand_size,
                    )
            return dict_to_expand

        def _expand_dict_for_generation(dict_to_expand):
            for key in dict_to_expand:
                value = dict_to_expand[key]
                if key == "cache_position" or value is None:
                    continue
                if key == "cross_hidden_states" and isinstance(value, (list, tuple)):
                    expanded = []
                    for item in value:
                        if item is None:
                            expanded.append(None)
                        else:
                            expanded.append(item.repeat_interleave(expand_size, dim=0))
                    dict_to_expand[key] = expanded
                    continue
                if isinstance(value, torch.Tensor) and key not in visual_keys:
                    dict_to_expand[key] = value.repeat_interleave(expand_size, dim=0)
            return dict_to_expand

        model_kwargs = _expand_dict_for_generation_visual(model_kwargs)
        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)
        model_kwargs = _expand_dict_for_generation(model_kwargs)
        if is_encoder_decoder:
            if model_kwargs.get("encoder_outputs") is None:
                raise ValueError(
                    "If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined."
                )
            model_kwargs["encoder_outputs"] = _expand_dict_for_generation(
                model_kwargs["encoder_outputs"]
            )
        return (input_ids, model_kwargs)
