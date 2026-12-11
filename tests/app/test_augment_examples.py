"""Step 2.2: the augmentation examples report the parameters that were applied, within the configured ranges."""

from __future__ import annotations

import numpy as np

from sim.augment import examples

STEPS = [
    {'name': 'ShiftScaleRotate', 'p': 1.0, 'params': {'shift_limit': [-0.0625, 0.0625], 'rotate_limit': [-15, 15]}},
    {'name': 'RandomBrightnessContrast', 'p': 1.0, 'params': {'brightness_limit': [-0.35, 0.35]}},
    {'name': 'RandomGamma', 'p': 1.0, 'params': {'gamma_limit': [70, 140]}},
    {'name': 'GaussianBlur', 'p': 1.0, 'params': {'blur_limit': 0, 'sigma_limit': [0.1, 1.5]}},
]


def test_every_transform_is_reported_within_its_range():
    img = np.random.default_rng(0).integers(0, 256, (224, 224), dtype=np.uint8)
    exs = examples(img, STEPS, seed=0, n=12)
    assert len(exs) == 12
    for e in exs:
        assert e.image.shape == img.shape and e.image.dtype == np.uint8
        got = dict(e.applied)
        assert list(got) == [s['name'] for s in STEPS]
        ssr = got['ShiftScaleRotate']
        assert -15 <= ssr['rotate'] <= 15
        assert 0.85 <= ssr['scale_x'] <= 1.15
        assert abs(ssr['dx']) <= 224 * 0.25 and abs(ssr['dy']) <= 224 * 0.25
        assert 0.6 <= got['RandomBrightnessContrast']['alpha'] <= 1.4
        assert 0.7 <= got['RandomGamma']['gamma'] <= 1.4
        blur = got['GaussianBlur']
        assert (blur['ksize'] == 1 and blur['sigma'] == 0) or 2 / 7 <= blur['sigma'] <= 1.5 + 1e-9


def test_same_seed_same_examples_and_none_without_steps():
    img = np.full((224, 224), 128, np.uint8)
    a, b = examples(img, STEPS, seed=3, n=3), examples(img, STEPS, seed=3, n=3)
    assert all(np.array_equal(x.image, y.image) for x, y in zip(a, b))
    assert examples(img, [], seed=0, n=3) == []


def test_skipped_transforms_are_not_reported():
    img = np.full((224, 224), 128, np.uint8)
    steps = [dict(STEPS[2], p=0.0), dict(STEPS[3], p=1.0)]
    for e in examples(img, steps, seed=1, n=5):
        assert [n for n, _ in e.applied] == ['GaussianBlur']


def test_blur_sigma_is_recovered_exactly():
    from albumentations.augmentations.blur.functional import create_gaussian_kernel_1d

    from sim.augment import _readable

    for sigma in (0.3, 0.77, 1.5):
        got = _readable('GaussianBlur', {'kernel': create_gaussian_kernel_1d(sigma, 0)}, (224, 224))
        assert abs(got['sigma'] - sigma) < 1e-9
