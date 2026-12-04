import numpy as np
import pytest
import inspect

from src.datasets import DatasetBundle, SUPPORTED_DATASETS, build_dataset_bundle
from src.run import run_boosting_experiment


def test_supported_datasets_are_catalog_owned():
    assert SUPPORTED_DATASETS == ("hopfield", "hamming_balls")


def test_hopfield_bundle_builds_binary_training_data_and_exact_probs():
    bundle = build_dataset_bundle(
        dataset_spec={
            "name": "hopfield",
            "params": {
                "n_qubits": 6,
                "n_patterns": 2,
                "beta": 1.5,
                "pattern_seed": 3,
                "max_exact_states": 128,
            },
        },
        config={"train_samples": 32, "data_seed": 11},
    )

    assert isinstance(bundle, DatasetBundle)
    assert bundle.dataset_name == "Hopfield (6q, 2p)"
    assert bundle.n_qubits == 6
    assert bundle.x_train.shape == (32, 6)
    assert bundle.x_train.dtype == np.int8
    assert set(np.unique(bundle.x_train)).issubset({0, 1})
    assert bundle.exact_probs is not None
    assert bundle.exact_probs.shape == (64,)
    assert np.isclose(bundle.exact_probs.sum(), 1.0)


def test_bundle_builds_evaluation_policy_with_dataset_capabilities():
    exact_probs = np.full(4, 0.25)
    bundle = DatasetBundle(
        dataset_name="Synthetic",
        x_train=np.array([[0, 0], [1, 1]], dtype=np.int8),
        exact_probs=exact_probs,
    )

    policy = bundle.build_evaluation_policy(
        sigma=1.0,
        shots=16,
        skip_sampling=True,
        final_eval_sampling=True,
    )

    assert policy.x_train is bundle.x_train
    assert policy.exact_probs is exact_probs
    assert policy.final_sampling_enabled is True


def test_runner_interface_accepts_dataset_bundle_not_scattered_dataset_kwargs():
    params = inspect.signature(run_boosting_experiment).parameters

    assert "dataset" in params
    assert params["dataset"].annotation is DatasetBundle
    assert "dataset_name" not in params
    assert "x_train" not in params
    assert "exact_probs" not in params


def test_hamming_balls_bundle_builds_binary_training_data_and_exact_probs():
    bundle = build_dataset_bundle(
        dataset_spec={
            "name": "hamming_balls",
            "params": {
                "n_qubits": 6,
                "K": 3,
                "p": 0.1,
                "pattern_seed": 5,
                "max_exact_states": 128,
            },
        },
        config={"train_samples": 32, "data_seed": 13},
    )

    assert bundle.dataset_name == "Hamming Balls (n=6, K=3, p=0.1)"
    assert bundle.x_train.shape == (32, 6)
    assert bundle.x_train.dtype == np.int8
    assert set(np.unique(bundle.x_train)).issubset({0, 1})
    assert bundle.exact_probs is not None
    assert bundle.exact_probs.shape == (64,)
    assert np.isclose(bundle.exact_probs.sum(), 1.0)


@pytest.mark.parametrize("dataset_name", ["bas", "parity", "mnist", "hamming_ball"])
def test_unsupported_dataset_keys_raise_clear_error(dataset_name):
    with pytest.raises(ValueError) as exc_info:
        build_dataset_bundle(
            dataset_spec={"name": dataset_name, "params": {}},
            config={"train_samples": 4, "data_seed": 0},
        )

    message = str(exc_info.value)
    assert f"Unsupported dataset '{dataset_name}'" in message
    assert "Supported datasets: hopfield, hamming_balls" in message
