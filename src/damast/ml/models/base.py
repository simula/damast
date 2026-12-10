from __future__ import annotations

import functools
import gc
import glob
import importlib
import inspect
import logging
import shutil
import subprocess
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Generator, Iterable
from pathlib import Path
from tempfile import gettempdir
from typing import Any, ClassVar, NamedTuple

import keras.callbacks
import keras.utils
import numpy as np
import pandas as pd

from damast.core import DataSpecification
from damast.core.types import DataFrame, XDataFrame
from damast.ml import keras

logger = logging.getLogger(__name__)

__all__ = [
    "BaseModel",
    "ModelInstanceDescription"
]

HISTORY_FILENAME = 'training-history.csv'

#: How long the graphviz probe below waits before declaring the installation unusable
GRAPHVIZ_PROBE_TIMEOUT = 10


@functools.cache
def graphviz_is_usable() -> bool:
    """
    Whether the graphviz ``dot`` executable is installed and answers, probed at most once.

    `keras.utils.plot_model` probes graphviz by rendering a graph through `pydot`, and a
    broken installation can leave that subprocess hanging instead of failing - e.g. a
    chocolatey-installed graphviz on Windows whose plugins were never registered with
    ``dot -c``. A hang cannot be caught like an exception, so bound the probe here and skip
    plotting altogether when it does not come back.
    """
    dot = shutil.which("dot")
    if dot is None:
        return False

    try:
        return subprocess.run([dot, "-V"], capture_output=True,
                              timeout=GRAPHVIZ_PROBE_TIMEOUT).returncode == 0
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning(f"graphviz_is_usable: '{dot} -V' did not answer -- {e}")
        return False
CHECKPOINT_BEST = "checkpoint.best.weights.h5"
MODEL_TF_KERAS = "model.tf.keras"


class BaseModel(ABC):
    """
    BaseModel for Machine Learning Models

    :param name: A name for this model - by default this will be the class name
    :param features: List of the input feature names
    :param targets: List of the target feature names
    :param distribution_strategy: A tensorflow distribution strategy when trying to distribute the training across
                         multiple devices
    :param output_dir: model / experiment specific output directory
    """

    #: Input specification for this model
    input_specs: ClassVar[OrderedDict[str, DataSpecification]]
    features: list[str]

    #: Output specification for this model
    output_specs: ClassVar[OrderedDict[str, DataSpecification]]
    targets: list[str]

    #: Name of this model
    name: str
    #: Underlying keras model
    model: keras.Model

    #: Name of the loss this model trains with, e.g. ``"damast>GaussianNLL"`` for a forecast of a normal
    #: distribution - None for the experiment's loss. A subclass or an instance may set it.
    loss_function: str | None = None

    # Computation
    distribution_strategy: object | None

    #: The directory where all the model output will be stored
    model_dir: Path

    #: History of the training
    history: keras.callbacks.History

    def __init__(self,
                 features: list[str],
                 targets: list[str] | None = None,
                 name: str | None = None,
                 distribution_strategy = None,
                 output_dir: Path = Path(gettempdir())
                 ):
        if not hasattr(self, "input_specs"):
            raise RuntimeError(f"{self.__class__.__name__}.__init__: input_specs are not set")

        if not hasattr(self, "output_specs"):
            raise RuntimeError(f"{self.__class__.__name__}.__init__: output_specs are not set")

        if name is None:
            self.name = self.__class__.__name__

        if distribution_strategy is None:
            if keras.backend.backend() == "tensorflow":
                import tensorflow as tf
                self.distribution_strategy = tf.distribute.get_strategy()
            else:
                self.distribution_strategy = None

        if name is None:
            name = self.__class__.__name__

        if features is not None:
            self.features = features

        if targets is not None:
            self.targets = targets

        self.name = name
        self.model_dir = output_dir / self.name
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self._init_model()
        assert self.model is not None

    @abstractmethod
    def _init_model(self):
        """
        Initialize the internal keras model, i.e. self.model.
        """

    def load_weights(self,
                     checkpoint_filepath: str | Path):
        """
        Load the model weight from an existing checkpoint named by the checkpoint_filepath

        :param checkpoint_filepath: Name of the checkpoint filepath (prefix)
        """
        if self.model is None:
            raise RuntimeError(
                f"{self.__class__}.load_weights: you need to initialize the model first via _init_model()")

        self.model.load_weights(checkpoint_filepath)

    def build(self,
              optimizer: str | keras.optimizers.Optimizer = keras.optimizers.Adam(0.001),
              loss_function: str | keras.losses.Loss = "mse",
              metrics: list[str] | list[keras.metrics.Metric] = ["mse"],
              **kwargs):
        """
        Build / Compile the actual model

        :param optimizer: Name of the optimizer or an instance of keras.optimizers.Optimizer
        :param loss_function:  Name of the loss function or an instance of keras.losses.Loss
        :param metrics: List of names of the metrics that shall be used, or list of instance of keras.metrics.Metrics
        :param kwargs: additional arguments that can be forwarded to keras.engine.training.Model.compile
        """
        def _build_impl():
            # Plotting of the model
            self.plot()

            # https://keras.io/api/models/model_training_apis/
            self.model.compile(
                optimizer=optimizer,
                loss=loss_function,
                # see
                metrics=metrics,
                **kwargs
            )
            self.model.summary()

        if self.distribution_strategy and keras.backend.backend() == "tensorflow":
            with self.distribution_strategy.scope():
                _build_impl()
        else:
            _build_impl()

    def plot(self,
             suffix=".png") -> Path:
        """
        Plot the current model instance.

        :param suffix: Suffix that shall be used for the plot file
        :return: Path to the plotted file
        """

        plots_outputdir = self.model_dir / "plots"
        plots_outputdir.mkdir(parents=True, exist_ok=True)

        filename = plots_outputdir / f"{self.name}{suffix}"
        if not graphviz_is_usable():
            # the plot is for documentation only - do not hold up building the model for it
            logger.warning(f"{self.__class__.__name__}.plot: graphviz is not usable, so"
                           f" {self.name} is not plotted - see https://graphviz.org/download/")
            return filename

        plot_options = {"show_shapes": True, "expand_nested": True}
        # graphviz' default orthogonal edge routing can abort ("Trapezoid-table overflow"),
        # e.g. for stacked residual blocks, so draw polyline edges instead - where keras
        # supports selecting the edge style
        if "splines" in inspect.signature(keras.utils.plot_model).parameters:
            plot_options["splines"] = "polyline"

        try:
            keras.utils.plot_model(model=self.model, to_file=str(filename), **plot_options)
        except Exception as e:
            # the plot is for documentation only - do not fail building the model over it
            logger.warning(f"{self.__class__.__name__}.plot: could not plot {self.name} -- {e}")

        return filename

    @property
    def checkpoints_dir(self) -> Path:
        """
        Directory for the checkpoints.

        :return: Path to the checkpoints directory
        """
        return self.model_dir / "checkpoints"

    @property
    def evaluation_file(self) -> Path:
        """
        Path to the evaluation file storing the results

        :return: evaluation file
        """
        return self.model_dir / f'evaluation-{CHECKPOINT_BEST}.csv'

    def train(self,
              training_data: Generator,
              validation_data: Generator,
              monitor: str = "val_loss",
              mode: str = "min",
              epochs: int = 1,
              initial_epoch: int = 0,
              save_history: bool = True,
              patience: int = 10,
              min_delta: float = 0.0,
              reduce_lr_patience: int | None = None,
              reduce_lr_factor: float = 0.5,
              **kwargs) -> None:
        """
        Train the model, keeping the weights of its best epoch - a model without trainable weights, e.g. a fixed
        baseline, only evaluated instead (:meth:`_evaluate_untrained`).

        :param training_data: The training data
        :param validation_data: The validation data
        :param monitor: The quantity that decides the best epoch, early stopping and the learning rate
        :param mode: Whether ``monitor`` is best at its ``min`` or ``max``
        :param epochs: The most epochs to train
        :param initial_epoch: The epoch to start from
        :param save_history: Whether to write the history of the training after every epoch
        :param patience: Epochs without an improvement of ``monitor``, after which the training stops
        :param min_delta: Smallest change of ``monitor`` that counts as an improvement
        :param reduce_lr_patience: Epochs without an improvement, after which the learning rate is multiplied by
            ``reduce_lr_factor`` - None to keep the learning rate
        :param reduce_lr_factor: Factor the learning rate is reduced by
        """
        if not self.model.trainable_weights:
            self._evaluate_untrained(training_data,
                                     validation_data,
                                     steps=kwargs.get("steps_per_epoch"),
                                     validation_steps=kwargs.get("validation_steps"),
                                     batch_size=kwargs.get("validation_batch_size"),
                                     save_history=save_history)
            return

        try:
            callbacks = []
            # check https://keras.io/api/callbacks/ for available callbacks
            checkpoint_filepath = self.checkpoints_dir / CHECKPOINT_BEST
            if keras.backend.backend() == "tensorflow":
                # https://www.tensorflow.org/tensorboard/get_started
                tensorboard_cb = keras.callbacks.TensorBoard(log_dir=str(self.model_dir / "logs"),
                                                             histogram_freq=1
                                                             )
                callbacks.append(tensorboard_cb)

            model_checkpoint_cb = keras.callbacks.ModelCheckpoint(
                filepath=checkpoint_filepath,
                save_weights_only=True,
                monitor=monitor,
                mode=mode,
                save_best_only=True)
            callbacks.append(model_checkpoint_cb)

            # before the history: it adds the learning rate to the epoch's logs
            if reduce_lr_patience is not None:
                callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor=monitor,
                                                                   mode=mode,
                                                                   patience=reduce_lr_patience,
                                                                   min_delta=min_delta,
                                                                   factor=reduce_lr_factor))

            if save_history:
                # written after every epoch, so that a running training can be followed and compared
                callbacks.append(keras.callbacks.CSVLogger(str(self.model_dir / HISTORY_FILENAME),
                                                           append=initial_epoch > 0))

            early_stopping_cb = keras.callbacks.EarlyStopping(monitor=monitor,
                                                              mode=mode,
                                                              patience=patience,
                                                              min_delta=min_delta,
                                                              restore_best_weights=True)
            callbacks.append(early_stopping_cb)

            # log_hyperparams_cb = hp.KerasCallback(logdir=self.model_dir / "logs",
            #                                       hparams)

            class CleanupCallback(keras.callbacks.Callback):
                def on_train_batch_begin(self, epoch, logs=None):
                    gc.collect()
            cleanup_cb = CleanupCallback()
            callbacks.append(cleanup_cb)

            # Allow to checkpoint per epoch
            self.history = self.model.fit(training_data,
                                          validation_data=validation_data,
                                          epochs=epochs,
                                          initial_epoch=initial_epoch,
                                          callbacks=callbacks,
                                          **kwargs
                                          )
        except Exception as e:
            raise RuntimeError(f"{self.__class__.__name__}: Training of {self.name} failed") from e

    def _evaluate_untrained(self,
                            training_data: Generator,
                            validation_data: Generator,
                            steps: int | None,
                            validation_steps: int | None,
                            save_history: bool,
                            batch_size: int | None = None) -> None:
        """
        Instead of the training of a model without trainable weights, which could not change it: its weights as
        the best checkpoint, and as its history one epoch - its losses and metrics on the training and the
        validation data, as an epoch of :meth:`train` records them.

        :param training_data: The training data
        :param validation_data: The validation data - batches, or the inputs and targets of fixed windows
        :param steps: The training batches to evaluate on - all if None
        :param validation_steps: The validation batches to evaluate on - all if None
        :param save_history: Whether to write the history
        :param batch_size: The batch size of validation data given as inputs and targets
        """
        logger.info(f"{self.__class__.__name__}._evaluate_untrained: {self.name} has no trainable weights - not"
                    f" trained, only evaluated")
        self.history = None

        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_weights(self.checkpoints_dir / CHECKPOINT_BEST)
        if not save_history:
            return

        fit = self.model.evaluate(training_data, steps=steps, return_dict=True, verbose=0)
        if isinstance(validation_data, tuple):
            # fixed validation windows, as inputs and targets - all of them
            validation = self.model.evaluate(*validation_data, batch_size=batch_size, return_dict=True, verbose=0)
        else:
            validation = self.model.evaluate(validation_data, steps=validation_steps, return_dict=True, verbose=0)
        row = {
            "epoch": 0,
            **fit,
            **{f"val_{name}": value for name, value in validation.items()},
        }
        columns = ["epoch", *sorted(set(row) - {"epoch"})]
        pd.DataFrame([row], columns=columns).to_csv(self.model_dir / HISTORY_FILENAME, index=False)

    def get_evaluations(self) -> DataFrame:
        """
        Read the evaluation results from the evaluation file.

        :raise FileNotFoundError: If evaluation result file does not exist
        """
        if self.evaluation_file.exists():
            return XDataFrame.read_csv(self.evaluation_file)

        raise FileNotFoundError(f"There is are no evaluation results for {self.name} available: {self.evaluation_file} "
                                "does not exist")

    def save(self) -> Path:
        """
        Save the model in the model directory.

        :return: Path to the saved model.
        """
        filename = self.model_dir / MODEL_TF_KERAS
        self.model.save(filepath=filename)
        return filename

    def evaluate(self,
                 label: str,
                 evaluation_data: Generator,
                 **kwargs) -> dict[str, Any]:
        """
        Evaluate this model.

        :param label: Custom label for this evaluation, e.g., can be the name of the dataset being used
        :param evaluation_data: The data that shall be used for evaluation
        :return: DataFrame listing all performed evaluation results for this model
        """
        self.load_best_weights()

        # Evaluate the model against the provided data using the weights/checkpoint
        # with the (so far) best performance
        evaluation: dict[str, float] = self.model.evaluate(evaluation_data,
                                                           return_dict=True,
                                                           verbose=0,
                                                           **kwargs)

        evaluation_column_names = ["dataset"]
        evaluation_results: list[Any] = [label]
        for name, value in evaluation.items():
            evaluation_column_names.append(name)
            evaluation_results.append(value)

        result_df = pd.DataFrame([evaluation_results], columns=evaluation_column_names)
        # one row per evaluation: appended to the file of the earlier ones, with the header only once
        result_df.to_csv(self.evaluation_file, mode="a", header=not self.evaluation_file.exists(), index=False)

        return evaluation

    def load_best_weights(self):
        """
        Load the weights of the best checkpoint, as written in :func:`train`.

        :raise RuntimeError: If there is no such checkpoint
        """
        checkpoint_best = self.checkpoints_dir / CHECKPOINT_BEST
        if not glob.glob(f"{checkpoint_best}*"):
            raise RuntimeError(f"{self.__class__}.load_best_weights: could not find the checkpoint data"
                               f" with best weights: {checkpoint_best} does not exist")
        self.load_weights(checkpoint_filepath=checkpoint_best)

    def predict_batches(self, batches: Iterable[tuple[np.ndarray, np.ndarray]]
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict batch after batch with the weights of the best checkpoint, keeping the true values.

        The inputs are not kept, only their last step - e.g. to tell the windows of a moving and a
        stationary object apart afterwards.

        :param batches: Batches of (X, y), e.g. a single pass over fixed windows
        :return: The true values, the predictions and the last input step of each window
        """
        self.load_best_weights()
        y_true, y_pred, last_inputs = [], [], []
        for X, y in batches:
            y_true.append(np.asarray(y))
            y_pred.append(keras.ops.convert_to_numpy(self.model.predict_on_batch(X)))
            last_inputs.append(np.asarray(X)[:, -1, :])
        if not y_true:
            raise RuntimeError(f"{self.__class__.__name__}.predict_batches: no batch to predict")
        return np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(last_inputs)


class ModelInstanceDescription(NamedTuple):
    """
    Provide a description of a model instance to allow serialization.
    """
    model: type[BaseModel]
    parameters: dict[str, str]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelInstanceDescription:
        if "module_name" not in data:
            raise ValueError(f"{cls.__name__}.from_dict: missing 'module' specification")
        if "class_name" not in data:
            raise ValueError(f"{cls.__name__}.from_dict: missing 'class' specification")

        module_name = data["module_name"]
        class_name = data["class_name"]

        m_module = importlib.import_module(module_name)
        if not hasattr(m_module, class_name):
            raise ImportError(f"{cls.__name__}.from_dict: could not import '{class_name}' from '{m_module}'")

        model = getattr(m_module, class_name)

        parameters = data.get("parameters", {})
        return ModelInstanceDescription(model=model,
                                        parameters=parameters)

    def __iter__(self):
        yield "module_name", self.model.__module__
        yield "class_name", self.model.__qualname__
        yield "parameters", self.parameters
