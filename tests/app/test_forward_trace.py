"""Steps 4-9: the step-by-step forward pass must equal the model's own forward, and each worked number must equal
the traced value. Uses a randomly initialised ResNet-34 (no checkpoint or download needed)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip('torch')
timm = pytest.importorskip('timm')

from sim.forward import bn_affine, conv_window, geometries, run_trace, window_mask  # noqa: E402


@pytest.fixture(scope='module')
def model_and_trace():
    torch.manual_seed(0)
    m = timm.create_model('resnet34', pretrained=False, in_chans=1, num_classes=5).eval()
    for mod in m.modules():  # non-trivial BatchNorm statistics
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2)
    x = np.random.default_rng(0).random((1, 224, 224), dtype=np.float32)
    return m, x, run_trace(m, x)


def test_trace_equals_model_forward(model_and_trace):
    m, x, tr = model_and_trace
    with torch.no_grad():
        ref = m(torch.from_numpy(x)[None])[0].numpy()
    np.testing.assert_allclose(tr.logits, ref, rtol=0, atol=1e-5)
    assert tr.conv1.shape == (64, 112, 112) and tr.pool.shape == (64, 56, 56)
    assert [len(tr.stage_blocks(s)) for s in range(1, 5)] == [3, 4, 6, 3]
    assert tr.blocks[-1].out.shape == (512, 7, 7) and tr.gap.shape == (512,)
    np.testing.assert_allclose(tr.gap, tr.blocks[-1].out.mean(axis=(1, 2)), rtol=1e-6, atol=1e-6)


def test_conv1_bn_relu_pool_by_hand(model_and_trace):
    m, x, tr = model_and_trace
    w = m.conv1.weight.detach().numpy()
    for i, j, c in [(0, 0, 3), (56, 40, 17), (111, 111, 63)]:
        win = conv_window(x, w, i, j, stride=2, pad=3)
        assert np.isclose((win * w[c]).sum(), tr.conv1[c, i, j], atol=1e-5)
        a, b = bn_affine(m.bn1)
        assert np.isclose(a[c] * tr.conv1[c, i, j] + b[c], tr.bn1[c, i, j], atol=1e-5)
        assert tr.relu1[c, i, j] == max(tr.bn1[c, i, j], 0)
    for i, j, c in [(0, 0, 5), (30, 20, 9), (55, 55, 60)]:
        mask = window_mask(112, i, j, 3, 2, 1)
        win = conv_window(tr.relu1[c : c + 1], np.zeros((1, 1, 3, 3)), i, j, stride=2, pad=1)[0]
        assert np.isclose(win[mask].max(), tr.pool[c, i, j])


def test_block_arithmetic(model_and_trace):
    m, _, tr = model_and_trace
    for blk_tr in (tr.blocks[0], tr.stage_blocks(2)[0], tr.blocks[-1]):
        blk = getattr(m, f'layer{blk_tr.stage}')[blk_tr.index]
        w = blk.conv2.weight.detach().numpy()
        c = 7
        i = j = blk_tr.out.shape[1] // 2
        win = conv_window(blk_tr.relu1, w, i, j, stride=1, pad=1)
        assert np.isclose((win * w[c]).sum(), blk_tr.conv2[c, i, j], atol=1e-4)
        np.testing.assert_allclose(blk_tr.total, blk_tr.bn2 + blk_tr.shortcut, atol=1e-5)
        np.testing.assert_allclose(blk_tr.out, np.maximum(blk_tr.total, 0), atol=0)


def test_geometry_matches_known_resnet34_values(model_and_trace):
    m, _, _ = model_and_trace
    g = geometries(m, 224)
    assert (g['conv1'].size, g['conv1'].jump, g['conv1'].rf) == (112, 2, 7)
    assert (g['pool'].size, g['pool'].jump, g['pool'].rf) == (56, 4, 11)
    assert [(g[f's{s}b{n - 1}'].size, g[f's{s}b{n - 1}'].jump, g[f's{s}b{n - 1}'].rf) for s, n in
            ((1, 3), (2, 4), (3, 6), (4, 3))] == [(56, 4, 59), (28, 8, 179), (14, 16, 547), (7, 32, 899)]  # fmt: skip
    assert g['conv1'].index(0) == 0 and g['conv1'].index(223) == 111 and g['s4b2'].index(112) == 4
    assert g['conv1'].box(0, 0, 224) == (0, 0, 4, 4)
