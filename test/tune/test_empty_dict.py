import pytest

from flaml import CFO, BlendSearch, tune
from flaml.tune.trial import flatten_dict, unflatten_dict

ALGORITHMS = [CFO, BlendSearch]


def _run(algorithm, model, points_to_evaluate=None):
    """The value of "model" in every trial."""
    models = []

    def evaluate(config):
        models.append(config["model"])
        return {"loss": (config["x"] - 0.3) ** 2}

    tune.run(
        evaluate,
        config={"model": model, "x": tune.uniform(0, 1)},
        search_alg=algorithm(seed=1, points_to_evaluate=points_to_evaluate),
        metric="loss",
        mode="min",
        num_samples=40,
        verbose=0,
    )
    return models


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("other", ["default", {"lr": tune.uniform(0, 1)}], ids=["string", "dict"])
def test_empty_choice(algorithm, other):
    models = _run(algorithm, tune.choice([{}, other]))

    assert len(models) == 40
    assert all(model in ({}, "default") or set(model) == {"lr"} for model in models)
    assert {} in models
    if algorithm is BlendSearch:
        assert any(model != {} for model in models)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_empty_constant(algorithm):
    assert _run(algorithm, {}) == [{}] * 40


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_nested_empty_constant(algorithm):
    models = _run(algorithm, {"options": {}, "lr": tune.uniform(0, 1)})

    assert len(models) == 40
    assert all(set(model) == {"options", "lr"} and model["options"] == {} for model in models)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_point_without_the_empty_constant(algorithm):
    """A point to evaluate can leave out a constant, which is then taken from the space."""
    space = tune.choice([{"options": {}, "lr": tune.uniform(0, 1)}, "default"])

    models = _run(algorithm, space, points_to_evaluate=[{"model": {"lr": 0.5}, "x": 0.5}])

    assert models[0] == {"options": {}, "lr": 0.5}
    assert all(model == "default" or set(model) == {"options", "lr"} for model in models)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("points", [None, [{"model": {}, "x": 0.9}, {"model": {}, "x": 0.5}]], ids=["", "points"])
@pytest.mark.parametrize(
    "model", [{}, tune.choice([{}, {"options": {}, "lr": tune.randint(1, 4)}])], ids=["constant", "choice"]
)
def test_results_flattened_by_ray(algorithm, model, points):
    """Ray flattens the results and drops their empty dicts. The configs must not depend on that."""

    def configs(report):
        space = {"model": model, "x": tune.uniform(0, 1)}
        searcher = algorithm(
            space=space, metric="loss", mode="min", seed=1, cost_attr="cost", points_to_evaluate=points
        )
        suggested = []
        for trial in map(str, range(40)):
            config = searcher.suggest(trial)
            if config:
                suggested.append(config)
                result = {"loss": (config["x"] - 0.3) ** 2, "cost": 1, "config": config}
                searcher.on_trial_complete(trial, report(result))
        return suggested

    flattened = configs(flatten_dict)

    assert all("model" in config for config in flattened)
    assert flattened == configs(dict)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("seed", range(3))
def test_same_discrete_config_in_flattened_results(algorithm, seed):
    """A config that is proposed again must be recognized, also if its result lacks the empty dict."""

    def configs(report):
        space = {"model": tune.choice([{}, "default"]), "a": tune.randint(1, 6), "b": tune.choice([1, 2, 3])}
        searcher = algorithm(space=space, metric="loss", mode="min", seed=seed, cost_attr="cost")
        suggested = []
        for trial in map(str, range(60)):
            config = searcher.suggest(trial)
            if config:
                suggested.append(config)
                result = {"loss": (config["a"] - 4) ** 2 + config["b"], "cost": 1, "config": config}
                searcher.on_trial_complete(trial, report(result))
        assert all(searcher._result.values()), "a finished config has no result"
        return suggested

    assert configs(flatten_dict) == configs(dict)


def test_empty_start_point_in_flattened_results():
    """CFO compares the start points, also one that has nothing but an empty dict."""

    def configs(report):
        space = {"model": tune.choice([{}, {"lr": tune.randint(1, 9)}])}
        points = [{"model": {}}, {"model": {"lr": 2}}]
        searcher = CFO(space=space, metric="loss", mode="min", seed=1, cost_attr="cost", points_to_evaluate=points)
        suggested = []
        for trial in map(str, range(20)):
            config = searcher.suggest(trial)
            if config:
                suggested.append(config)
                result = {"loss": config["model"].get("lr", 1), "cost": 1, "config": config}
                searcher.on_trial_complete(trial, report(result))
        return suggested

    assert configs(flatten_dict) == configs(dict)


@pytest.mark.parametrize("model", [{}, {"k": 1, "options": {}}])
def test_blendsearch_trials_do_not_share_a_dict(model):
    models = []

    def evaluate(config):
        models.append(config["model"])
        return {"loss": (config["x"] - 0.3) ** 2}

    space = {"model": model, "x": tune.uniform(0, 1)}
    tune.run(evaluate, space, search_alg=BlendSearch(seed=1), metric="loss", mode="min", num_samples=40, verbose=0)

    assert models == [model] * 40
    assert len({id(model) for model in models}) == 40


def test_objective_adds_to_the_empty_dict():
    """The trials must not share one empty dict."""
    models = []

    def evaluate(config):
        models.append(dict(config["model"]))
        if len(models) == 5:
            config["model"]["dropout"] = 0.1
        return {"loss": (config["x"] - 0.3) ** 2}

    space = {"model": {}, "x": tune.uniform(0, 1)}
    tune.run(evaluate, space, search_alg=CFO(seed=1), metric="loss", mode="min", num_samples=10, verbose=0)

    assert models == [{}] * 10


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("report", [dict, flatten_dict])
def test_choices_that_differ_in_an_empty_dict(algorithm, report):
    space = {"model": tune.choice([{}, {"a": {}}])}
    searcher = algorithm(space=space, metric="loss", mode="min", seed=1, cost_attr="cost")
    models = []
    for trial in map(str, range(20)):
        config = searcher.suggest(trial)
        if config:
            models.append(config["model"])
            searcher.on_trial_complete(trial, report({"loss": 1, "cost": 1, "config": config}))

    assert sorted(models, key=len) == [{}, {"a": {}}]


def test_low_cost_partial_config():
    space = {"model": {}, "x": tune.uniform(0, 1)}
    models = []
    tune.run(
        lambda config: models.append(config["model"]) or {"loss": (config["x"] - 0.3) ** 2},
        space,
        search_alg=BlendSearch(seed=1, low_cost_partial_config={"model": {}, "x": 0.1}),
        metric="loss",
        mode="min",
        num_samples=40,
        verbose=0,
    )

    assert models == [{}] * 40


def test_flatten_dict_keep_empty():
    nested = {"a": {"b": 1, "c": {}}, "d": {}}

    flat = flatten_dict(nested, keep_empty=True)

    assert flat == {"a/b": 1, "a/c": {}, "d": {}}
    assert unflatten_dict(flat) == nested
    assert flatten_dict(nested) == {"a/b": 1}
