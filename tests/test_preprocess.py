"""Stage 1: records, x86-exact resize, tensors, augmentation determinism and the training loader.

Runs on the synthetic dataset; the two real-data checks are skipped when RAM-H1200 is not available.
"""

from __future__ import annotations

import hashlib
import platform

import cv2
import numpy as np
import pytest
import torch

from thesis_final.config import compose
from thesis_final.data.dataset import BEDataset, load_split, make_train_loader
from thesis_final.data.records import load_records
from thesis_final.data.transforms import IMAGENET_MEAN, IMAGENET_STD, pad_to_square, read_roi, resize_linear_x86
from thesis_final.paths import expand_path

from conftest import JOINTS, synthetic_overrides

# sha256 over the per-image sha256 hex digests of all 2240 validation ROIs (record order) after resizing to 224,
# measured with OpenCV's own cv2.resize(INTER_LINEAR) on x86_64.
REAL_VAL_X86_DIGEST = 'a0d6242edca0f71e5a30874c037701e7ed95edd544c4315130cf03871408f9b4'
# Same construction for random images (seeded below); pins resize_linear_x86 on every platform.
SYNTHETIC_X86_DIGEST = 'cf52cc46673d90b0813fd08de267d59673b4c88fcc2c5f3c901735acaab9bfcf'
SHAPES = ((170, 170, 224, 224), (75, 200, 224, 224), (247, 180, 224, 224), (100, 90, 61, 37),
          (512, 333, 288, 288), (31, 47, 224, 224))  # fmt: skip


@pytest.fixture(scope='module')
def cfg(synthetic_data):
    return compose([*synthetic_overrides(synthetic_data), 'backbone.input_size=224'])


@pytest.fixture(scope='module')
def records(cfg):
    return {s: load_split(cfg, s) for s in ('train', 'val', 'test')}


def _stack(ds, n=None):
    return torch.stack([ds[i]['img'] for i in range(n or len(ds))])


# ------------------------------------------------------------------ records


def test_records_order_and_fields(cfg, records):
    assert [len(r) for r in records.values()] == [6 * 16, 4 * 16, 4 * 16]
    first = records['train'][:16]
    assert [r['joint'] for r in first] == JOINTS and len({r['case'] for r in first}) == 1
    assert first[0]['patient'] == 'SYN_P0000' and first[0]['side'] == 'L'
    patients = [{r['patient'] for r in recs} for recs in records.values()]
    assert not (patients[0] & patients[1]) and not (patients[0] & patients[2])


def test_limit_takes_first_records(cfg, records):
    c = compose([*synthetic_overrides(cfg.profile.data_root), 'data.limit=7'])
    assert load_split(c, 'val') == records['val'][:7]


# ------------------------------------------------------------------ resize


def test_default_resize_impl_is_x86():
    assert compose(['profile=local']).preprocess.resize_impl == 'x86'


def test_x86_resize_golden_digest():
    rng = np.random.default_rng(2026)
    hashes = []
    for h, w, oh, ow in SHAPES:
        img = rng.integers(0, 256, (h, w), dtype=np.uint8)
        hashes.append(hashlib.sha256(resize_linear_x86(img, ow, oh).tobytes()).hexdigest())
    assert hashlib.sha256(''.join(hashes).encode()).hexdigest() == SYNTHETIC_X86_DIGEST


def test_x86_resize_close_to_exact_bilinear_and_shapes():
    rng = np.random.default_rng(0)
    for h, w, oh, ow in SHAPES:
        img = rng.integers(0, 256, (h, w), dtype=np.uint8)
        out = resize_linear_x86(img, ow, oh)
        assert out.shape == (oh, ow) and out.dtype == np.uint8
        exact = cv2.resize(img.astype(np.float64), (ow, oh), interpolation=cv2.INTER_LINEAR)  # exact bilinear
        assert np.abs(out - exact).max() < 1.0
    flat = np.full((50, 60), 77, np.uint8)
    assert (resize_linear_x86(flat, 224, 224) == 77).all()
    with pytest.raises(ValueError):
        resize_linear_x86(np.zeros((4, 4, 3), np.uint8), 8, 8)


@pytest.mark.skipif(platform.machine() not in ('x86_64', 'AMD64'), reason='compares with OpenCV on x86 only')
def test_x86_resize_equals_local_cv2_on_x86():
    """Output width 224 (every catalogue backbone). For widths that are not a multiple of 8, OpenCV's last columns
    depend on the CPU's SIMD path, so they are not compared here."""
    rng = np.random.default_rng(1)
    for h, w, oh, ow in [s for s in SHAPES if s[3] == 224]:
        img = rng.integers(0, 256, (h, w), dtype=np.uint8)
        assert np.array_equal(resize_linear_x86(img, ow, oh), cv2.resize(img, (ow, oh), interpolation=cv2.INTER_LINEAR))


def test_x86_resize_real_validation_digest(real_data_cfg):
    """All 2240 real validation ROIs (every joint type and size) are bit-identical to OpenCV on x86."""
    c = real_data_cfg
    recs = load_records(expand_path(c.profile.data_root), 'val', list(c.data.joints))
    hashes = [hashlib.sha256(read_roi(r['img_path'], 224, 'stretch', 'x86').tobytes()).hexdigest() for r in recs]
    assert len(hashes) == 2240
    assert hashlib.sha256(''.join(hashes).encode()).hexdigest() == REAL_VAL_X86_DIGEST


def test_pad_square_keeps_aspect(records):
    rec = next(r for r in records['test'] if (lambda s: s[0] != s[1])(cv2.imread(r['img_path'], 0).shape))
    raw = cv2.imread(rec['img_path'], cv2.IMREAD_GRAYSCALE)
    sq = pad_to_square(raw)
    h, w = raw.shape
    assert sq.shape == (max(h, w),) * 2
    top, left = (max(h, w) - h) // 2, (max(h, w) - w) // 2
    assert np.array_equal(sq[top : top + h, left : left + w], raw)
    out = read_roi(rec['img_path'], 224, 'pad_square')
    assert out.shape == (224, 224) and not np.array_equal(out, read_roi(rec['img_path'], 224, 'stretch'))


# ------------------------------------------------------------------ tensors


def test_tensor_scaling_and_labels(cfg, records):
    recs = records['test'][:16]
    ds = BEDataset.from_config(cfg, recs, train=False)
    x = _stack(ds)
    assert x.dtype == torch.float32 and x.shape == (16, 1, 224, 224)
    expected = torch.from_numpy(read_roi(recs[3]['img_path'], 224).astype(np.float32) / 255.0)
    assert torch.equal(x[3, 0], expected)
    item = ds[3]
    assert int(item['score']) == recs[3]['score'] and int(item['label']) == [0, 1, 2, 3, 5].index(recs[3]['score'])
    assert float(item['weight']) == 1.0 and item['joint'] == recs[3]['joint']


def test_preload_off_equals_preload_on(cfg, records):
    recs = records['test'][:20]
    on = BEDataset.from_config(cfg, recs, train=False)
    off = BEDataset(recs, preload=False, resize_impl=cfg.preprocess.resize_impl)
    assert off.cache is None and torch.equal(_stack(on), _stack(off))


def test_three_channels_and_imagenet_normalize(cfg, records):
    recs = records['test'][:4]
    one = _stack(BEDataset.from_config(cfg, recs, train=False))
    c = compose([*synthetic_overrides(cfg.profile.data_root), 'backbone.input_size=224',
                 'backbone.in_channels=3', 'backbone.normalize=imagenet'])  # fmt: skip
    three = _stack(BEDataset.from_config(c, recs, train=False))
    assert three.shape == (4, 3, 224, 224)
    mean = torch.tensor(IMAGENET_MEAN)[None, :, None, None]
    std = torch.tensor(IMAGENET_STD)[None, :, None, None]
    assert torch.allclose(three * std + mean, one.expand(-1, 3, -1, -1), atol=1e-6)


def test_other_input_size(cfg, records):
    c = compose([*synthetic_overrides(cfg.profile.data_root), 'backbone.input_size=288'])
    assert BEDataset.from_config(c, records['test'][:2], train=False)[0]['img'].shape == (1, 288, 288)


# ------------------------------------------------------------------ augmentation


@pytest.mark.parametrize('preset', ['strong', 'base'])
def test_augment_deterministic_per_seed(cfg, records, preset):
    c = compose([*synthetic_overrides(cfg.profile.data_root), 'backbone.input_size=224', f'augment={preset}'])
    recs = records['train'][:32]
    plain = _stack(BEDataset.from_config(c, recs, train=False))
    a1 = _stack(BEDataset.from_config(c, recs, train=True, seed=42))
    a2 = _stack(BEDataset.from_config(c, recs, train=True, seed=42))
    b = _stack(BEDataset.from_config(c, recs, train=True, seed=43))
    assert torch.equal(a1, a2)
    assert not torch.equal(a1, plain) and not torch.equal(a1, b)


def test_seed_aug_false_uses_no_fixed_seed(cfg, records):
    c = compose([*synthetic_overrides(cfg.profile.data_root), 'train.seed_aug=false'])
    ds = BEDataset.from_config(c, records['train'][:4], train=True, seed=42)
    assert ds.transform is not None and ds.transform.seed is None


def test_eval_split_never_augmented(cfg, records):
    assert BEDataset.from_config(cfg, records['val'][:4], train=False, seed=42).transform is None


def test_train_loader_reproducible_with_workers(cfg, records):
    """Two loaders with the same seed and 2 workers give identical batches; the order changes between epochs."""
    seed, workers, bs = 42, 2, 16
    recs = records['train'][:64]
    loaders = [make_train_loader(BEDataset.from_config(cfg, recs, train=True, seed=seed), bs, seed, workers)
               for _ in range(2)]  # fmt: skip
    epochs = []
    for _ in range(2):  # one pass per loader per epoch, as in the training loop
        order = []
        for ba, bb in zip(*loaders, strict=True):
            assert ba['case'] == bb['case'] and ba['joint'] == bb['joint']
            assert torch.equal(ba['img'], bb['img']) and torch.equal(ba['label'], bb['label'])
            order += [f'{c}/{j}' for c, j in zip(ba['case'], ba['joint'])]
        epochs.append(order)
    assert epochs[0] != epochs[1]  # the generator keeps advancing
