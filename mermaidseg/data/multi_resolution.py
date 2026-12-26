"""Train with a shared crop size and a variable number of images per microbatch."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from copy import copy, deepcopy
from typing import Any

import torch
from torch.utils.data import ConcatDataset, Dataset, Sampler

from mermaidseg.config import MultiResolutionConfig
from mermaidseg.data.base import VersionDataset
from mermaidseg.data.config import DataSection
from mermaidseg.data.transforms import compile_transform
from mermaidseg.model.distributed import DistContext, broadcast_generator_from_rank0

Size = tuple[int, int]
Index = tuple[int, Size]


class MultiResolutionBatchSampler(Sampler[list[Index]]):
    """Shard a single shuffled pass. Drop the tail if the next global batch cannot fit."""

    def __init__(
        self,
        count: int,
        config: MultiResolutionConfig,
        ctx: DistContext,
        generator: torch.Generator,
    ) -> None:
        """Require a full batch even when the first draw selects the largest preset."""
        largest = max(batch for _, _, batch in config.presets) * ctx.world_size
        if count < largest:
            raise ValueError(f"largest global batch needs {largest} images, have {count}")
        self.count = count
        self.presets = config.presets
        self.ctx = ctx
        self.generator = generator

    def __iter__(self) -> Iterator[list[Index]]:
        """Synchronize the shuffle, preset and orientation draws at each pass."""
        if self.ctx.distributed:
            broadcast_generator_from_rank0(self.generator)
        order = torch.randperm(self.count, generator=self.generator)
        start = 0
        while start < self.count:
            # One uniform draw picks both the preset and the orientation.
            draw = int(torch.randint(2 * len(self.presets), (), generator=self.generator))
            h, w, per_rank = self.presets[draw // 2]
            size = (h, w) if draw % 2 == 0 else (w, h)
            end = start + per_rank * self.ctx.world_size
            if end > self.count:
                break
            offset = start + per_rank * self.ctx.rank
            yield [(i, size) for i in order[offset : offset + per_rank].tolist()]
            start = end


def _at_size(dataset: VersionDataset, section: DataSection, size: Size) -> VersionDataset:
    """Share tables and source rows. Each view keeps its crop even on an empty-mask retry."""
    train = section.datasets[dataset.source_name].train
    assert train is not None and train.transform is not None
    spec = deepcopy(train.transform)
    if "RandomResizedCrop" not in spec or "ratio" not in spec["RandomResizedCrop"]:
        raise ValueError(f"{dataset.source_name}: mixed training requires RandomResizedCrop.ratio")
    crop = spec["RandomResizedCrop"]
    h, w = size
    crop["size"] = size
    crop["ratio"] = [bound * w / h for bound in crop["ratio"]]
    view = copy(dataset)
    view.transform = compile_transform(spec)
    return view


class MultiResolutionDataset(Dataset):
    """One view per shape, preserving the original repeated dataset order."""

    def __init__(
        self,
        datasets: Sequence[VersionDataset],
        section: DataSection,
        config: MultiResolutionConfig,
    ) -> None:
        """Compile each distinct dataset and orientation once."""
        sizes = {size for h, w, _ in config.presets for size in ((h, w), (w, h))}
        self.views: dict[Size, ConcatDataset] = {}
        for size in sorted(sizes):
            views = {ds: _at_size(ds, section, size) for ds in dict.fromkeys(datasets)}
            self.views[size] = ConcatDataset([views[ds] for ds in datasets])
        self.count = sum(len(ds) for ds in datasets)

    def __len__(self) -> int:
        """Count images including repeats."""
        return self.count

    def __getitem__(self, index: Index) -> tuple[Any, ...]:
        """Read one image through the sampled crop transform."""
        item, size = index
        return self.views[size][item]
