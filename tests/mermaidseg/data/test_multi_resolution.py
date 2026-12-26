"""Mixed training through real readers, plus CPU checks for rank agreement."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from pydantic import ValidationError
from torch.utils.data import DataLoader

from mermaidseg.config import MultiResolutionConfig
from mermaidseg.data import DenseDataset, PointDataset
from mermaidseg.data.multi_resolution import MultiResolutionBatchSampler, MultiResolutionDataset
from mermaidseg.io import load_section, setup_config
from mermaidseg.model.distributed import DistContext
from tests.mermaidseg.data.conftest import ImageSpec, open_written


@pytest.mark.parametrize(
    "presets", [[], [[0, 16, 1]], [[16, 31, 1]], [[16, 16, -2]], [[16, 16, True]], [[16, 16]]]
)
def test_invalid_presets(presets):
    with pytest.raises(ValidationError):
        MultiResolutionConfig.model_validate({"presets": presets})


def test_shards_agree_on_shape_and_drop_incomplete_tail(monkeypatch):
    cfg = MultiResolutionConfig(presets=[(16, 32, 3), (32, 32, 1)])
    states = []

    def broadcast(g):
        if not states:
            states.append(g.get_state())
        else:
            g.set_state(states[0])

    monkeypatch.setattr(
        "mermaidseg.data.multi_resolution.broadcast_generator_from_rank0", broadcast
    )

    def batches(rank):
        return list(
            MultiResolutionBatchSampler(
                301, cfg, DistContext(rank, 4), torch.Generator().manual_seed(rank)
            )
        )

    ranks = [batches(rank) for rank in range(4)]
    assert ranks[0] == batches(0)
    indices = []
    shapes = set()
    for shards in zip(*ranks, strict=True):
        shape = shards[0][0][1]
        shapes.add(shape)
        for shard in shards:
            assert len(shard) == (1 if shape == (32, 32) else 3)
            assert all(size == shape for _, size in shard)
            indices.extend(i for i, _ in shard)
    assert shapes == {(16, 32), (32, 16), (32, 32)}
    assert 289 < len(indices) == len(set(indices)) < 301
    assert (
        indices
        == torch.randperm(301, generator=torch.Generator().manual_seed(0)).tolist()[: len(indices)]
    )
    with pytest.raises(ValueError, match="largest global batch"):
        MultiResolutionBatchSampler(11, cfg, DistContext(0, 4), torch.Generator())


def test_the_same_reseed_repeats_the_batches_of_a_resumed_run():
    cfg = MultiResolutionConfig(presets=[(16, 32, 3), (32, 32, 1)])
    generator = torch.Generator()
    sampler = MultiResolutionBatchSampler(200, cfg, DistContext(), generator)

    def batches(seed):
        generator.manual_seed(seed)
        return list(sampler)

    assert batches(7) == batches(7)
    assert batches(7) != batches(8)


def test_production_presets_cover_every_orientation():
    training = load_section("configs/training_config_cbm_final_hires.yaml", "training")
    presets = training.multi_resolution.presets
    assert len(presets) == 12
    # Four squares, and eight rectangles in two orientations.
    assert len({size for h, w, _ in presets for size in ((h, w), (w, h))}) == 20


def test_dense_and_point_batches_keep_repeats_crop_ratios_and_mask_rows(tmp_path):
    section = load_section("configs/data_config.yaml", "data")
    points = PointDataset(
        open_written(
            tmp_path,
            name="coralnet",
            kind="points",
            images=[ImageSpec("p")],
            labels={1: "a"},
            points=[("p", 4, 4, 1)],
        ),
        split="train",
        global_offset=0,
    )
    dense = DenseDataset(
        open_written(
            tmp_path,
            name="coralscapes_v2",
            kind="dense",
            images=[ImageSpec("d", mask=np.ones((8, 8), np.uint8))],
            labels={1: "a"},
        ),
        split="train",
        global_offset=0,
    )
    points.set_source_rows(np.array([7]))
    dense.set_source_rows(np.array([11]))
    for ds in [points, dense]:
        section.datasets[ds.source_name].train.transform = {
            "RandomResizedCrop": {"size": [256, 256], "scale": [1, 1], "ratio": [1, 1]}
        }
    cfg = MultiResolutionConfig(presets=[(16, 32, 3)])
    data = MultiResolutionDataset([points, dense, dense], section, cfg)
    assert len(data) == 3
    for size in [(16, 32), (32, 16)]:
        batch = [(i, size) for i in range(3)]
        images, masks, rows = next(iter(DataLoader(data, batch_sampler=[batch])))
        assert images.shape == (3, 3, *size) and masks.shape == (3, *size)
        assert masks.flatten(1).any(dim=1).all()
        assert rows.tolist() == [7, 11, 11]
        view = data.views[size].datasets[0]
        assert view.transform.transforms[0].ratio == (size[1] / size[0],) * 2
        assert view.images is points.images
    assert points.transform is None
    assert section.datasets["coralnet"].train.transform["RandomResizedCrop"]["ratio"] == [1, 1]
    del section.datasets["coralnet"].train.transform["RandomResizedCrop"]
    with pytest.raises(ValueError, match="coralnet"):
        MultiResolutionDataset([points], section, cfg)


@pytest.mark.parametrize("name", ["cbm_final", "dev/smoke", "dev/probe"])
def test_mixed_recipe_and_handover(name):
    job = yaml.safe_load(Path(f"sagemaker/runs/{name}_resmixed.yaml").read_text())["train"]
    args = job["args"]
    assert "--batch-size" not in args and "--grad-accum-steps" not in args
    cfg = setup_config(
        {k: args[args.index(f"--{k}-config") + 1] for k in ("data", "model", "training", "logger")},
        resolution=int(args[args.index("--resolution") + 1]),
    )
    assert cfg.model.input_size == [512, 512]
    assert cfg.training.batch_size == 32 and cfg.training.grad_accum_steps == 2
    assert cfg.training.world_size == 4 and cfg.training.taxonomic_loss.kl_weight == 0.5
    assert len(cfg.training.multi_resolution.presets) == 12
    base_args = yaml.safe_load(Path(f"sagemaker/runs/{name}.yaml").read_text())["train"]["args"]
    base = load_section(base_args[base_args.index("--training-config") + 1], "training")
    assert base.multi_resolution is None
    assert base.label_space == cfg.training.label_space
    if name == "cbm_final":
        assert base.epochs * base.iterations_per_train_epoch == 300000
        assert cfg.training.epochs * cfg.training.iterations_per_train_epoch == 50000
        assert job["init_weights"] == "model_checkpoints/cbm_final/model_final"
