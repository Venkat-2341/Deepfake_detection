"""Model 6, part 1: CLIP's vision transformer, frozen.

It cuts the image into 14x14 patches and lets every patch look at every other one
(attention). CLIP learned to match images with their captions; we never update it.
"""
import open_clip
import torch
from torch import nn


class ClipEncoder(nn.Module):
    """uint8 images -> one 768-number description per image, scaled to length 1."""

    def __init__(self, name, weights):
        super().__init__()
        self.clip = open_clip.create_model(name, pretrained=weights)
        self.clip.transformer = None          # the text half is not needed
        self.requires_grad_(False).eval()
        # CLIP has its own normalisation values, different from ImageNet's.
        self.register_buffer("mean", torch.tensor(open_clip.OPENAI_DATASET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(open_clip.OPENAI_DATASET_STD).view(1, 3, 1, 1))

    def forward(self, images):
        return self.clip.encode_image((images.float() / 255 - self.mean) / self.std, normalize=True)

    def without_areas(self, image, grid):
        """Describe one image grid x grid + 1 times: complete, then with one area left out.

        A transformer reads a list of patches, so patches can simply be removed. Nothing
        artificial (blur, gray) has to be put in their place.
        """
        vit = self.clip.visual
        patches = vit.conv1((image.float() / 255 - self.mean) / self.std)
        side = patches.shape[-1]
        tokens = torch.cat([vit.class_embedding.view(1, 1, -1), patches.flatten(2).transpose(1, 2)], 1)
        tokens = (tokens + vit.positional_embedding)[0]
        area = torch.arange(side, device=tokens.device) * grid // side
        area = (area[:, None] * grid + area[None, :]).flatten()       # area number of each patch
        first = torch.zeros(1, dtype=torch.long, device=tokens.device)  # the summary token stays
        kept = torch.stack([torch.cat([first, torch.where(area != a)[0] + 1]) for a in range(grid * grid)])
        outputs = []
        for batch in (tokens[None], tokens[kept]):
            summary = vit.ln_post(vit.transformer(vit.ln_pre(batch))[:, 0]) @ vit.proj
            outputs.append(nn.functional.normalize(summary, dim=-1))
        return torch.cat(outputs)
