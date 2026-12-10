"""
A trained model as ONNX, to predict without the code that defined and trained it.

:meth:`OnnxModel.export` writes one model of an experiment's run, with its best weights, as ``model.onnx`` -
next to ``onnx-model.yaml``: the run's learning task without its models, and whether the model forecasts
a normal distribution. :class:`OnnxModel` loads such a directory and predicts with onnxruntime. It needs
neither keras nor the package of the model's class - only damast's pipelines and the transformers they
name.

Export needs ``damast[ml,onnx]`` and the package of the model's class; prediction ``damast[onnx]``.

Example::

    OnnxModel.export("results/20261022-153833-forecast", "DeadReckoning-forecast", "models/dead-reckoning")

    model = OnnxModel("models/dead-reckoning")
    rows = model.task.pipeline.transform(df=adf).collect()
    output = model.predict(window)  # (batch, sequence_length, features) -> as the keras model's

Glossary:

- run: the directory of one :class:`damast.ml.experiments.Experiment`, with its report and a directory
  per trained model
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from damast.core.dataprocessing import DataProcessingPipeline

__all__ = [
    "DESCRIPTION_FILENAME",
    "ONNX_FILENAME",
    "OnnxModel",
]

#: The model's graph and weights
ONNX_FILENAME: str = "model.onnx"

#: What the model was trained for, see :meth:`OnnxModel.export`
DESCRIPTION_FILENAME: str = "onnx-model.yaml"


class OnnxModel:
    """
    A model written by :meth:`export`, predicting with onnxruntime.

    :param directory: The directory :meth:`export` wrote
    :param base_dir: Directory the task's pipeline writes to; a new temporary one by default
    :raise FileNotFoundError: If the directory holds no exported model
    """

    #: Name of the model in its run, ``<class>-<label>``
    name: str
    #: Name of the run it was exported from
    source_run: str
    #: The learning task as attributes - ``window``, ``features``, ``targets``, ... - with its ``pipeline``
    task: SimpleNamespace
    #: Whether the output holds the means, then the log-variances, of a normal distribution
    probabilistic: bool
    #: The bounds the model's loss clips its log-variances to, if it is probabilistic
    log_variance_bounds: tuple[float, float] | None

    def __init__(self, directory: str | Path, base_dir: str | Path | None = None):
        import onnxruntime

        directory = Path(directory)
        if not (directory / DESCRIPTION_FILENAME).exists():
            raise FileNotFoundError(f"{self.__class__.__name__}: no exported model in {directory}")

        description = yaml.safe_load((directory / DESCRIPTION_FILENAME).read_text())
        self.name = description["model"]
        self.source_run = description["source_run"]
        self.probabilistic = description["probabilistic"]
        bounds = description.get("log_variance_bounds")
        self.log_variance_bounds = tuple(bounds) if bounds else None

        task = description["learning_task"]
        pipeline = DataProcessingPipeline(**{**task["pipeline"],
                                             "base_dir": base_dir or tempfile.mkdtemp(prefix="damast-onnx-")})
        self.task = SimpleNamespace(**{**task, "pipeline": pipeline})

        self._session = onnxruntime.InferenceSession(str(directory / ONNX_FILENAME),
                                                     providers=["CPUExecutionProvider"])
        window = self._session.get_inputs()[0]
        self._input = window.name
        # keras < 3.13 exports torch models with the batch size they were traced with, not an open one
        self._batch_size = window.shape[0] if isinstance(window.shape[0], int) else None

    @classmethod
    def export(cls, run_dir: str | Path, model: str, destination: str | Path) -> Path:
        """
        Write one trained model of a run, with its best weights, as ONNX and its description.

        The description (:data:`DESCRIPTION_FILENAME`) holds:

        - ``model``, ``source_run``: the model's name in its run (``<class>-<label>``) and the run's
        - ``learning_task``: the run's learning task without its models; its pipeline names every transformer
          by the module that defines it, so that a run whose transformers moved still loads
        - ``probabilistic``: whether the model forecasts a normal distribution - then its output holds the
          means, then the log-variances - with ``log_variance_bounds``, the bounds its loss clips them to

        Needs ``damast[ml,onnx]`` and the package of the model's class, which a prediction does not.

        :param run_dir: The run
        :param model: Name of the model in the run, ``<class>-<label>``
        :param destination: Directory to write to; created if needed, its files replaced
        :return: The destination
        :raise ValueError: If the run has no such model
        """
        # imported here, so that a prediction needs neither keras nor the models' packages
        from damast.ml import losses
        from damast.ml.experiments import DAMAST_EXPERIMENT_REPORT, Experiment

        run_dir, destination = Path(run_dir), Path(destination)
        experiment = Experiment.from_file(run_dir / DAMAST_EXPERIMENT_REPORT)
        task = experiment.learning_task

        names = {f"{d.model.__name__}-{task.label}": d for d in task.models}
        if model not in names:
            raise ValueError(f"{cls.__name__}.export: {run_dir} has no model '{model}' - choose from {sorted(names)}")

        trained = experiment.instantiate_model(names[model], output_dir=run_dir, suffix=f"-{task.label}")
        trained.load_best_weights()

        # keras exports a model only once it has been called, which builds its graph
        trained.model(np.zeros((1, task.sequence_length, len(task.features)), dtype=np.float32))
        destination.mkdir(parents=True, exist_ok=True)
        trained.model.export(str(destination / ONNX_FILENAME), format="onnx", verbose=False)

        loss = experiment._loss(trained, task.training_parameters.loss_function)
        probabilistic = isinstance(loss, losses.GaussianNLL)
        description = {
            "model": model,
            "source_run": run_dir.name,
            "probabilistic": probabilistic,
            "learning_task": {**dict(task), "models": []},
        }
        if probabilistic:
            description["log_variance_bounds"] = [loss.min_log_variance, loss.max_log_variance]

        (destination / DESCRIPTION_FILENAME).write_text(yaml.safe_dump(description, sort_keys=False))
        return destination

    def predict(self, windows: np.ndarray) -> np.ndarray:
        """
        The model's output for a batch of input windows, as the keras model gives it.

        :param windows: Of shape ``(batch, sequence_length, features)``
        :return: The output, e.g. ``(batch, forecast_length, targets)`` - or ``2 * targets`` if probabilistic
        """
        windows = np.asarray(windows, dtype=np.float32)
        if self._batch_size is None:
            return self._session.run(None, {self._input: windows})[0]

        batches = [windows[start:start + self._batch_size] for start in range(0, len(windows), self._batch_size)]
        return np.concatenate([self._session.run(None, {self._input: batch})[0] for batch in batches])
