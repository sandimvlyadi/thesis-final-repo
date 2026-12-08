"""Configuration system: defaults = final model, group composition, overrides, validation."""

import pytest
from omegaconf import OmegaConf

from thesis_final.config import ConfigError, compose, load_saved_config, recipe_diff, save_config, to_yaml
from thesis_final.paths import CONFIG_DIR


@pytest.fixture
def cfg():
    return compose(['profile=local'])


def test_default_is_final_model(cfg):
    assert cfg.groups.backbone == 'resnet34' and cfg.groups.augment == 'strong'
    assert cfg.backbone.timm_name == 'resnet34' and cfg.backbone.pretrained == 'imagenet'
    assert cfg.backbone.in_channels == 1 and cfg.backbone.normalize == 'none'
    assert cfg.preprocess.resize_mode == 'stretch' and cfg.preprocess.resize_impl == 'x86'
    assert cfg.confidence_split.mode == 'off'
    assert list(cfg.run.seeds) == [42, 1337, 2026]
    assert list(cfg.data.classes) == [0, 1, 2, 3, 5]
    t = cfg.train
    assert (t.lr, t.weight_decay, t.batch_size, t.epochs, t.min_steps) == (1e-4, 1e-3, 32, 50, 2000)
    assert (t.logit_adjust_tau, t.monitor, t.seed_aug, t.workers) == (1.0, 'qwk', True, 4)
    assert (t.layer_decay, t.warmup) == (1.0, 0.0)
    assert cfg.calibrate.alpha == 0.10 and cfg.calibrate.grouping == 'mondrian_grade'
    assert cfg.calibrate.score_tol == 1e-9
    assert cfg.evaluate.ece_bins == 15 and cfg.evaluate.n_boot == 0
    assert cfg.run.name == 'resnet34'


def test_strong_augment_preset(cfg):
    steps = {s.name: s for s in cfg.augment.steps}
    assert list(steps) == ['ShiftScaleRotate', 'RandomBrightnessContrast', 'RandomGamma', 'GaussianBlur']
    assert steps['ShiftScaleRotate'].p == 0.8 and list(steps['ShiftScaleRotate'].params.rotate_limit) == [-15, 15]
    assert steps['ShiftScaleRotate'].params.border_mode == 0
    assert steps['RandomBrightnessContrast'].p == 0.9
    assert list(steps['RandomBrightnessContrast'].params.brightness_limit) == [-0.35, 0.35]
    assert list(steps['RandomGamma'].params.gamma_limit) == [70, 140]
    assert list(steps['GaussianBlur'].params.sigma_limit) == [0.1, 1.5] and steps['GaussianBlur'].p == 0.3


def test_augment_yaml_lists_every_constructor_arg():
    """Every constructor argument is written out, so a library default change cannot alter the recipe silently."""
    import inspect

    import albumentations as A

    for preset in ('strong', 'base'):
        for step in OmegaConf.load(CONFIG_DIR / 'augment' / f'{preset}.yaml').steps:
            sig = inspect.signature(getattr(A, step.name).__init__)
            expected = {n for n in sig.parameters if n not in ('self', 'p', 'args', 'kwargs')}
            assert set(step.params) == expected, (preset, step.name, expected ^ set(step.params))


def test_augment_yaml_equals_short_form():
    """The explicit YAML presets build the same transforms as their short constructor calls."""
    import albumentations as A

    def build(preset):
        steps = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / 'augment' / f'{preset}.yaml').steps)

        def conv(v):
            return tuple(v) if isinstance(v, list) else v

        return [getattr(A, s['name'])(p=s['p'], **{k: conv(v) for k, v in s['params'].items()}) for s in steps]

    short = {
        'strong': [
            A.ShiftScaleRotate(rotate_limit=15, p=0.8),
            A.RandomBrightnessContrast(brightness_limit=0.35, contrast_limit=0.35, p=0.9),
            A.RandomGamma(gamma_limit=(70, 140), p=0.5),
            A.GaussianBlur(sigma_limit=(0.1, 1.5), p=0.3),
        ],
        'base': [A.ShiftScaleRotate(rotate_limit=10), A.RandomBrightnessContrast(p=0.5)],
    }
    for preset, ref in short.items():
        ours = build(preset)
        assert [type(t) for t in ours] == [type(t) for t in ref]
        for a, b in zip(ours, ref):
            assert a.p == b.p
            assert a.get_transform_init_args() == b.get_transform_init_args(), (preset, type(a).__name__)


@pytest.mark.parametrize('name,ld,wu', [('resnet34', 1.0, 0.0), ('convnext_tiny', 1.0, 0.0), ('vit_small', 0.75, 0.1)])
def test_backbone_selection_sets_schedule(name, ld, wu):
    c = compose(['profile=local', f'backbone={name}'])
    assert c.backbone.name == name and c.run.name == name
    assert (c.train.layer_decay, c.train.warmup) == (ld, wu)


def test_dotted_override_and_explicit_schedule():
    c = compose(['profile=local', 'backbone=vit_small', 'train.lr=3e-4', 'train.layer_decay=0.9', 'run.seeds=[1,2]'])
    assert c.train.lr == 3e-4 and c.train.layer_decay == 0.9 and list(c.run.seeds) == [1, 2]


def test_off_word_kept_as_string():
    c = compose(['profile=local', 'confidence_split.mode=off'])
    assert c.confidence_split.mode == 'off'


def test_profile_is_not_recipe():
    local, gpu, colab = compose(['profile=local']), compose(['profile=gpu']), compose(['profile=colab'])
    assert recipe_diff(local, gpu) == [] and recipe_diff(local, colab) == []
    assert local.profile.device == 'cpu' and local.profile.amp is False
    assert gpu.profile.device == 'cuda' and gpu.profile.amp is True
    assert colab.profile.sync.enabled and colab.profile.sync.required


def test_profile_paths_from_environment(monkeypatch):
    c = compose(['profile=colab'])
    assert c.profile.sync.remote == 'gdrive:thesis-final-repo/runs'
    assert compose(['profile=gpu']).profile.sync.rclone_config is None
    monkeypatch.setenv('RAM_H1200_ROOT', '/data/ramh1200/BE')
    monkeypatch.setenv('THESIS_FINAL_REMOTE', 'box:experiments')
    monkeypatch.setenv('RCLONE_CONF', '/etc/rclone.conf')
    g = compose(['profile=gpu'])
    assert g.profile.data_root == '/data/ramh1200/BE'
    assert g.profile.sync.remote == 'box:experiments/runs' and g.profile.sync.rclone_config == '/etc/rclone.conf'
    assert compose(['profile=colab']).profile.setup.data_bundle == 'box:experiments/data/ram_h1200_be_bundle.tar.gz'
    assert 'box:experiments' in to_yaml(g)  # the saved configuration holds the resolved values


def test_profile_file_cannot_set_recipe(tmp_path):
    bad = tmp_path / 'bad.yaml'
    bad.write_text((CONFIG_DIR / 'profile' / 'local.yaml').read_text() + 'lr: 0.1\n')
    with pytest.raises(ConfigError, match='profile schema'):
        compose([f'profile={bad}'])


def test_amp_forced_off_without_cuda():
    c = compose(['profile=local', 'profile.amp=true'])
    assert c.profile.amp is False


@pytest.mark.parametrize(
    'override,msg',
    [
        ('train.lr=-1', 'train.lr'),
        ('train.monitor=loss', 'train.monitor'),
        ('preprocess.resize_mode=crop', 'resize_mode'),
        ('backbone.normalize=imagenet', 'in_channels=3'),
        ('backbone.in_channels=2', 'in_channels'),
        ('backbone.pretrained=/does/not/exist.pt', 'pretrained'),
        ('confidence_split.mode=load', 'confidence_split.path'),
        ('confidence_split.oof.workers=-1', 'confidence_split.oof'),
        ('confidence_split.md5=xyz', 'md5'),
        ('calibrate.alpha=1.5', 'alpha'),
        ('calibrate.grouping=cluster', 'grouping'),
        ('run.name=Bad Name', 'run.name'),
        ('run.seeds=[1,1]', 'duplicates'),
        ('profile.sync.required=true', 'sync.enabled'),
        ('backbone.timm_kwargs.img_size=384', 'img_size'),
    ],
)
def test_invalid_rejected(override, msg):
    with pytest.raises(ConfigError, match=msg):
        compose(['profile=local', override])


def test_unknown_key_and_group_rejected():
    with pytest.raises(ConfigError, match='Unknown key'):
        compose(['profile=local', 'train.focal_gamma=2'])
    with pytest.raises(ConfigError, match='Available'):
        compose(['profile=local', 'backbone=resnet50'])


def test_saved_config_roundtrip(tmp_path, cfg):
    path = tmp_path / 'config.yaml'
    path.write_text(to_yaml(cfg))
    assert recipe_diff(load_saved_config(path), cfg) == []


def test_saved_config_from_other_machine_loads(tmp_path):
    """A load-mode run created on another machine (CSV path absent here) can still be loaded."""
    cfg = compose(['profile=local'])
    cfg.confidence_split.mode = 'load'
    cfg.confidence_split.path = '/content/conf_split.csv'
    save_config(cfg, tmp_path / 'config.yaml')
    loaded = load_saved_config(tmp_path / 'config.yaml')
    assert OmegaConf.select(loaded, 'confidence_split.path') == '/content/conf_split.csv'
