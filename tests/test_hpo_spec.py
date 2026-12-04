import json

import pytest

from src.hpo.spec import HpoSpec, load_hpo_spec


def test_load_hpo_spec_resolves_json_defaults(tmp_path):
    config_path = tmp_path / "minimal.json"
    config_path.write_text(json.dumps({"dataset": {"name": "hamming_balls"}}))

    spec = load_hpo_spec(config_path)

    assert isinstance(spec, HpoSpec)
    assert spec.raw == {"dataset": {"name": "hamming_balls"}}
    assert spec.config_path == config_path
    assert spec.study_name == "minimal"
    assert spec.n_trials == 60
    assert spec.sampler_seed == 42
    assert spec.objective.requested_metric == "tvd"
    assert spec.output_base.name == "hpo"
    assert spec.dataset_spec == {"name": "hamming_balls"}
    assert spec.fixed_config == {}
    assert spec.search_space == {}


def test_load_hpo_spec_rejects_unknown_top_level_keys(tmp_path):
    config_path = tmp_path / "bad.json"
    config_path.write_text(json.dumps({"dataset": {"name": "hamming_balls"}, "pruner": "median"}))

    with pytest.raises(ValueError, match="Unsupported HPO config keys: pruner"):
        load_hpo_spec(config_path)


def test_load_hpo_spec_requires_dataset(tmp_path):
    config_path = tmp_path / "bad.json"
    config_path.write_text(json.dumps({"study_name": "missing_dataset"}))

    with pytest.raises(ValueError, match="requires dataset"):
        load_hpo_spec(config_path)


@pytest.mark.parametrize("field", ["dataset", "plot", "fixed_config", "search_space", "best_retrains"])
def test_load_hpo_spec_rejects_wrong_dict_field_shape(tmp_path, field):
    config = {"dataset": {"name": "hamming_balls"}, field: []}
    config_path = tmp_path / "bad.json"
    config_path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match=f"{field!r} must be a dict"):
        load_hpo_spec(config_path)
