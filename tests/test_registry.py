import pytest
from Compocyte.core.models import registry
from Compocyte.core.models.dummy_classifier import DummyClassifier
from Compocyte.core.models.log_reg import LogisticRegression


def test_builtin_names_resolve():
    assert registry.get('dummy') is DummyClassifier
    assert registry.get('logistic_regression') is LogisticRegression
    from Compocyte.core.models.dense_torch import DenseTorch
    assert registry.get('dense_torch') is DenseTorch
    # normalization: CamelCase history, dashes, case, whitespace
    assert registry.get(' Logistic-Regression ') is LogisticRegression
    from Compocyte.core.models.trees import BoostedTrees
    assert registry.get('BoostedTrees') is BoostedTrees


def test_builtin_names_listed():
    names = registry.available()
    for expected in ('dummy', 'logistic_regression', 'dense_torch',
                     'boosted_trees'):
        assert expected in names


def test_unknown_name_raises_keyerror():
    with pytest.raises(KeyError):
        registry.get('no_such_classifier_xyz')


def test_boosted_trees_resolves_to_class():
    # Importable without catboost installed; only instantiation needs it.
    from Compocyte.core.models.trees import BoostedTrees
    assert registry.get('boosted_trees') is BoostedTrees


def test_missing_backend_hint(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'catboost', None)
    from Compocyte.core.models.trees import BoostedTrees
    with pytest.raises(ImportError, match=r"Compocyte\[boosted\]"):
        BoostedTrees(labels=['a', 'b'])


def test_pretrained_fails_fast_without_torch(monkeypatch):
    import sys
    from Compocyte.pretrained import _builtin as pretrained_mod

    monkeypatch.setitem(sys.modules, 'torch', None)

    def _should_not_download(*args, **kwargs):
        raise AssertionError("pooch.retrieve must not be called when torch is missing")

    monkeypatch.setattr(pretrained_mod.pooch, 'retrieve', _should_not_download)

    with pytest.raises(ImportError, match=r"Compocyte\[pretrained\]"):
        pretrained_mod.pbmc_pretrained()

    with pytest.raises(ImportError, match=r"Compocyte\[pretrained\]"):
        pretrained_mod.til_pretrained()


def test_pyproject_modular_extras():
    from pathlib import Path
    import tomllib

    pyproject_path = Path(__file__).resolve().parents[1] / 'pyproject.toml'
    data = tomllib.loads(pyproject_path.read_text(encoding='utf-8'))

    base_deps = {d.split('==')[0].split('>=')[0].strip().lower()
                 for d in data['project']['dependencies']}
    assert {'anndata', 'scanpy', 'scikit-learn', 'pooch'}.issubset(base_deps)
    for heavy in ('torch', 'catboost', 'balanced-loss', 'cytopus', 'dask',
                  'leidenalg', 'pygraphviz', 'seacells'):
        assert heavy not in base_deps

    extras = data['project']['optional-dependencies']
    for key in ('pretrained', 'torch', 'train', 'boosted', 'focal',
                'trees', 'atlas', 'tutorials', 'dev', 'all', 'docs'):
        assert key in extras
    assert 'Compocyte[torch]' in extras['pretrained']
    assert 'Compocyte[torch]' in extras['train']
    assert 'Compocyte[focal]' in extras['train']
