from novarec.config import load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg["eval"]["k_retrieval"] == 100
    assert cfg["split"]["longtail_max_train_interactions"] == 5


def test_override_merges():
    cfg = load_config("configs/dev_small.yaml")
    assert cfg["models"]["two_tower"]["epochs"] == 2
    assert cfg["models"]["two_tower"]["dim"] == 64  # untouched keys survive
