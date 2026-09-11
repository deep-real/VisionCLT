from __future__ import annotations

import json
import os
import warnings
from collections.abc import Generator, Iterator, Sequence
from typing import Any, Literal, cast

from torchvision import datasets
import torch
from torch.utils.data import DataLoader, Dataset
from safetensors.torch import save_file
from tqdm import tqdm
from transformer_lens.hook_points import HookedRootModule
from transformers import AutoModel, AutoProcessor
from vit_prisma.models.model_loader import load_hooked_model
from vit_prisma.models.base_vit import HookedViT

from sae_lens.constants import DTYPE_MAP
from sae_lens.training.mixing_buffer import mixing_buffer


# TODO: Make an activation store config class to be consistent with the rest of the code.
class VisionActivationsStore:
    """
    Class for streaming tokens and generating and storing activations
    while training SAEs.
    """
    def __init__(
        self,
        imagenet_root: str,
        model_name: str,
        hook_name: list[str],
        hook_name_out: list[str],
        context_size: int,
        d_in: int,
        n_batches_in_buffer: int,
        total_training_tokens: int,
        store_batch_size: int,
        train_batch_size_tokens: int,
        model_device: torch.device,
        dtype: str = 'float32',
    ):
        self.model = load_hooked_model(model_name, device=model_device)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.dataset = datasets.ImageNet(
            root=imagenet_root,
            split="val",
        )
        self.image_dataloader = DataLoader(self.dataset, shuffle=True, batch_size=store_batch_size, collate_fn=self._collate_fn, drop_last=True, num_workers=8)

        self.hook_name = hook_name
        self.hook_name_out = hook_name_out
        self.n_layers = len(hook_name)
        self.context_size = context_size
        self.d_in = d_in
        self.n_batches_in_buffer = n_batches_in_buffer
        self.half_buffer_size = n_batches_in_buffer // 2
        self.total_training_tokens = total_training_tokens
        self.store_batch_size = store_batch_size
        self.train_batch_size_tokens = train_batch_size_tokens
        self.device = torch.device('cpu')
        self.dtype = DTYPE_MAP[dtype]
        self.image_iterator = self._iterate_batch_images()

        self._dataloader = None

    def _collate_fn(self, batch) -> torch.Tensor:
        images = [record[0] if isinstance(record, (tuple, list)) else record for record in batch]
        processed = self.processor(images=images, return_tensors="pt")["pixel_values"]
        return processed

    def _iterate_batch_images(
        self,
    ):
        while True:
            for batch in self.image_dataloader:
                batch.requires_grad_(False)
                yield batch.to(_get_model_device(self.model))

    @torch.no_grad()
    def get_activations(self, batch_tokens: torch.Tensor):
        """
        Returns activations of shape (batches, context, num_layers, d_in)

        d_in may result from a concatenated head dimension.
        """
        layerwise_activations_cache = self.model.run_with_cache(
            batch_tokens,
            names_filter=self.hook_name + self.hook_name_out,
        )[1]

        stacked_activations = torch.stack([layerwise_activations_cache[hook_name] for hook_name in self.hook_name], dim=2) # (n_batches, n_context, n_layers, d_in)
        stacked_activations_out = torch.stack([layerwise_activations_cache[hook_name] for hook_name in self.hook_name_out], dim=2)

        return stacked_activations, stacked_activations_out

    @torch.no_grad()
    def get_raw_buffer(
        self,
        n_batches_in_buffer: int,
        shuffle: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Loads the next n_batches_in_buffer batches of activations into a tensor and returns it.

        The primary purpose here is maintaining a shuffling buffer.

        If raise_on_epoch_end is True, when the dataset it exhausted it will automatically refill the dataset and then raise a StopIteration so that the caller has a chance to react.
        """
        batch_size = self.store_batch_size
        d_in = self.d_in
        total_size = batch_size * n_batches_in_buffer

        refill_iterator = range(0, total_size, batch_size)
        # Initialize empty tensor buffer of the maximum required size with an additional dimension for layers
        new_buffer_activations = torch.zeros(
            (total_size, self.context_size, self.n_layers, d_in),
            dtype=self.dtype,  # type: ignore
            device=self.device,
        )
        new_buffer_activations_out = torch.zeros(
            (total_size, self.context_size, self.n_layers, d_in),
            dtype=self.dtype,  # type: ignore
            device=self.device,
        )

        for refill_batch_idx_start in tqdm(
            refill_iterator, leave=False, desc="Refilling buffer"
        ):
            # move batch toks to gpu for model
            refill_batch_tokens = next(self.image_iterator)
            refill_activations, refill_activations_out = self.get_activations(refill_batch_tokens)
            # move acts back to cpu
            refill_activations.to(self.device)
            refill_activations_out.to(self.device)
            new_buffer_activations[
                refill_batch_idx_start : refill_batch_idx_start + batch_size, ...
            ] = refill_activations

            new_buffer_activations_out[
                refill_batch_idx_start : refill_batch_idx_start + batch_size, ...
            ] = refill_activations_out

        new_buffer_activations = new_buffer_activations.reshape(-1, self.n_layers, d_in)
        new_buffer_activations_out = new_buffer_activations_out.reshape(-1, self.n_layers, d_in)
        if shuffle:
            new_buffer_activations, new_buffer_activations_out = permute_together(
                [new_buffer_activations, new_buffer_activations_out]
            )

        return (
            new_buffer_activations,
            new_buffer_activations_out,
        )


    def _iterate_activations(self) -> Generator[torch.Tensor, None, None]:
        """
        Iterate over the filtered tokens in the buffer.
        """
        while True:
            try:
                yield self.get_raw_buffer(
                    self.half_buffer_size
                )
            except StopIteration:
                warnings.warn(
                    "All samples in the training dataset have been exhausted, beginning new epoch."
                )
                try:
                    yield self.get_raw_buffer(self.half_buffer_size)
                except StopIteration:
                    raise ValueError(
                        "Unable to fill buffer after starting new epoch. Dataset may be too small."
                    )

    def get_data_loader(
        self,
    ) -> Iterator[Any]:
        """
        Return an auto-refilling stream of filtered and mixed activations.
        """
        return mixing_buffer(
            buffer_size=self.n_batches_in_buffer * self.context_size,
            batch_size=self.train_batch_size_tokens,
            activations_loader=self._iterate_activations(),
        )

    def next_batch(self) -> torch.Tensor:
        """Get next batch, updating buffer if needed."""
        return self.__next__()

    def __len__(self) -> int:
        return len(self.dataset) * self.context_size

    # VisionActivationsStore should be an iterator
    def __next__(self) -> torch.Tensor:
        if self._dataloader is None:
            self._dataloader = self.get_data_loader()
        return next(self._dataloader)

    def __iter__(self) -> Iterator[torch.Tensor]:
        return self

def _get_model_device(model: HookedRootModule) -> torch.device:
    if hasattr(model, "W_E"):
        return model.W_E.device  # type: ignore
    return next(model.parameters()).device  # type: ignore

def permute_together(tensors: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Permute tensors together."""
    permutation = torch.randperm(tensors[0].shape[0])
    return tuple(t[permutation] for t in tensors)

if __name__ == "__main__":
    dataloader = VisionActivationsStore(
        model_name="openai/clip-vit-base-patch16",
        hook_name=[f"blocks.{layer}.hook_resid_mid" for layer in range(12)],
        hook_name_out=[f"blocks.{layer}.hook_mlp_out" for layer in range(12)],
        context_size=197,
        d_in=768,
        n_batches_in_buffer=64,
        total_training_tokens=10_000_000,
        store_batch_size=64,
        train_batch_size_tokens=4096,
        model_device=torch.device('cuda:0'),
    )
    print(len(dataloader))