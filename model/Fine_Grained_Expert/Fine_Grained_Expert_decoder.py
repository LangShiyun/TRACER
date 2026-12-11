"""SAM-based Fine-Grained Evidence Stream (paper Section 3.2)."""
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from typing import List
from .twowayTransformer import TwoWayTransformer
from .utils_sam import resize


class FineGrainedDecoder(nn.Module):
    def __init__(
        self, in_channels, in_index, channels, dropout_ratio, num_classes, align_corners
    ):
        super().__init__()
        self.in_channels = in_channels
        self.in_index = in_index
        self.channels = channels
        self.dropout_ratio = dropout_ratio
        self.num_classes = num_classes
        self.align_corners = align_corners
        activation = nn.GELU
        num_inputs = len(self.in_channels)
        assert num_inputs == len(self.in_index)
        transformer_dim = self.in_channels[-1]
        self.transformer_dim = transformer_dim
        self.num_mask_tokens = self.num_classes
        self.input_transform = "multiple_select"
        self.transformer = TwoWayTransformer(
            depth=2, embedding_dim=transformer_dim, mlp_dim=2048, num_heads=8
        )
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(
                transformer_dim, transformer_dim // 4, kernel_size=2, stride=2
            ),
            LayerNorm2d(transformer_dim // 4),
            activation(),
            nn.ConvTranspose2d(
                transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2
            ),
            activation(),
        )
        self.output_hypernetworks_mlps = nn.ModuleList(
            [
                MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
                for _ in range(self.num_mask_tokens)
            ]
        )

    def forward(self, inputs: List[Tensor]) -> torch.Tensor:
        """
        Returns:
          torch.Tensor: batched predicted masks
        """
        inputs = self._transform_inputs(inputs)
        image_embeddings = inputs[-1]
        output_tokens = self.mask_tokens.weight
        tokens = output_tokens.unsqueeze(0).repeat_interleave(
            image_embeddings.size(0), dim=0
        )
        src = image_embeddings
        hs = self.transformer(src, tokens)
        mask_tokens_out = hs[:, 0 : self.num_mask_tokens, :]
        upscaled_embedding = self.output_upscaling(src)
        hyper_in_list: List[torch.Tensor] = []
        for i in range(self.num_mask_tokens):
            hyper_in_list.append(
                self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
            )
        hyper_in = torch.stack(hyper_in_list, dim=1)
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)
        return (upscaled_embedding, hyper_in, masks)

    def _transform_inputs(self, inputs):
        """Transform inputs for decoder.

        Args:
            inputs (list[Tensor]): List of multi-level img features.

        Returns:
            Tensor: The transformed inputs
        """
        if self.input_transform == "resize_concat":
            inputs = [inputs[i] for i in self.in_index]
            upsampled_inputs = [
                resize(
                    input=x,
                    size=inputs[0].shape[2:],
                    mode="bilinear",
                    align_corners=self.align_corners,
                )
                for x in inputs
            ]
            inputs = torch.cat(upsampled_inputs, dim=1)
        elif self.input_transform == "multiple_select":
            inputs = [inputs[i] for i in self.in_index]
        else:
            inputs = inputs[self.in_index]
        return inputs


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        sigmoid_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            (nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-06) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x
