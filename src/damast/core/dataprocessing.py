"""
Module containing decorators and classes to model data processing pipelines
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import os
import tempfile
import traceback as tc
from collections import OrderedDict
from logging import Logger, getLogger
from pathlib import Path
from typing import Any

import polars
import pydantic
import yaml
from tqdm import tqdm

import damast.version
from damast.core.processing_graph import Node, ProcessingGraph
from damast.core.transformations import PipelineElement

from . import deferred
from .constants import DAMAST_DEFAULT_DATASOURCE
from .dataframe import AnnotatedDataFrame
from .deferred import Deferred, PendingQueries
from .metadata import DataSpecification, MetaData
from .pydantic_export import PydanticExporter
from .tracking import PipelineElementTracker, RowCountTracker, TimingTracker

__all__ = [
    "DataProcessingPipeline",
    "PipelineElement",
]

logger: Logger = getLogger(__name__)

DAMAST_PIPELINE_SUFFIX: str = ".damast.ppl"
"""Suffix of :class:`DataProcessingPipeline` files created in :func:`DataProcessingPipeline.save`
and used by :func:`DataProcessingPipeline.load`"""

DAMAST_STATS_SUFFIX: str = ".stats.yaml"
"""Suffix of the per-run report created by :func:`DataProcessingPipeline.save_stats`"""

VAEX_STATE_SUFFIX: str = ".vaex-state.json"
"""Suffix of :class:`DataProcessingPipeline` files created in :func:`DataProcessingPipeline.save_state`
and used by :func:`DataProcessingPipeline.load_state`"""


class DataProcessingPipeline(PipelineElement):
    """
    A data-processing pipeline for a sequence of transformers

    :param name: Name of the pipeline
    :param base_dir: Base directory towards which transformer output which be relative
    :param steps: Steps that form the basis for this pipeline
    :param inplace_transformation: If true, the input :class:`damast.core.dataframe.AnnotatedDataFrame` is not
        copied when calling :func:`transform`. Else input data-frame is untouched
    :param name_mappings: Name mappings that should be applied to individual transformations.
    :param trackers: Observers of what each step does to the data, see
        :class:`damast.core.tracking.PipelineElementTracker`. What they report ends up in
        :func:`processing_stats`. Defaults to a :class:`damast.core.tracking.TimingTracker` and a
        :class:`damast.core.tracking.RowCountTracker`; pass a list to add to or replace those, e.g.
        a :class:`damast.core.tracking.KeyTracker` to also count distinct entities. An empty list
        collects nothing.

    :raises ValueError: If any of the transformer names are `None`
    :raises AttributeError: If the transformer is missing the :func:`transform` function
    :raises AttributeError: If transformer is missing input or output decoration
    :raises RuntimeError: If the sequence of transformers does not satisfy the sequential requirements
    """

    #: Name of the processing pipeline
    name: str
    description: str

    #: Base path (which is forwarded to transformers, when calling
    #: transform)
    _base_dir: Path

    #: The output specs - as specified by decorators
    _output_specs: list[DataSpecification]

    #: Check if the pipeline is ready to be run
    is_ready: bool
    # The processing graph that define this pipeline
    processing_graph: ProcessingGraph

    _inplace_transformation: bool
    _name_mappings: dict[str, dict[str, str]]
    _processing_stats: dict[str, dict[str, Any]]

    #: Observers of what each step does to the data
    _trackers: list[PipelineElementTracker]
    #: uuids of the steps between their start and their end, to keep a tracker from seeing one twice
    _steps_in_flight: set[Any]

    _meta: dict[str, str]

    def __init__(self, *,
                 name: str,
                 description: str = "",
                 base_dir: str | Path = tempfile.gettempdir(),
                 processing_graph: list[tuple[str, dict[str, Any] | PipelineElement]] | ProcessingGraph = None,
                 inplace_transformation: bool = False,
                 name_mappings: dict[str, dict[str, str]] = { DAMAST_DEFAULT_DATASOURCE: {}},
                 meta: dict[str, str] | None = None,
                 trackers: list[PipelineElementTracker] | None = None,
                 ):
        super().__init__()

        self.name = name
        self.description = description
        self._base_dir = Path(base_dir)

        self._output_specs = []
        self._inplace_transformation = inplace_transformation

        self._name_mappings = name_mappings
        self._processing_stats = {}
        #: What the last transform() run still has to compute, see damast.core.deferred
        self._pending: PendingQueries | None = None

        self._trackers = list(trackers) if trackers is not None else [TimingTracker(), RowCountTracker()]
        self._steps_in_flight = set()

        self.processing_graph = ProcessingGraph()
        if processing_graph:
            if isinstance(processing_graph, ProcessingGraph):
                self.processing_graph = processing_graph
            elif isinstance(processing_graph, dict):
                self.processing_graph = ProcessingGraph.from_dict(processing_graph)
            elif isinstance(processing_graph, list):
                for step in processing_graph:
                    name, instance = step
                    if isinstance(instance, PipelineElement):
                        self.processing_graph.add_node(Node(
                                name=name,
                                transformer=instance
                            )
                        )
                    elif isinstance(instance, dict):
                        self.processing_graph.add_node(Node(
                                name=name,
                                transformer=PipelineElement.create_new(**instance)
                            )
                        )
                    else:
                        raise ValueError(f"{self.__class__.__name__}.__init__: could not instantiate PipelineElement"
                                     f" from {type(step)}")

        # Regardless of how the processing graph was constructed above (an existing
        # ProcessingGraph, a dict as produced when loading a saved pipeline, or a list of
        # steps), every transformer needs to point back to this pipeline - e.g. for the
        # on_transform_start/on_transform_end hooks and for @artifacts validation, which
        # reads 'parent_pipeline.base_dir' directly.
        for node in self.processing_graph.nodes():
            node.transformer.set_parent(pipeline=self)

        self.is_ready = False

        if meta is not None:
            self._meta = meta
        else:
            self._meta = {
                'damast_version': damast.version.__version__
            }

    @property
    def base_dir(self):
        return self._base_dir

    @base_dir.setter
    def base_dir(self, value):
        if type(value) is Path:
            self._base_dir = value
        else:
            self._base_dir = Path(value)

    @property
    def processing_stats(self) -> dict[str, dict[str, Any]]:
        """
        What the :attr:`trackers` reported about each step of the last :func:`transform` run.

        Keyed by step name, holding the merged result of every tracker, e.g.
        ``{"my_step": {"processing_time_in_s": 0.1, "input_dataframe_length": {...},
        "output_dataframe_length": 123, "rows_removed": 7, ...}}``. Filled in as steps run, so it
        also reflects partial progress if a pipeline fails mid-run.

        Statistics that need the data are computed when the result is - by
        :func:`AnnotatedDataFrame.export`, :func:`AnnotatedDataFrame.collect` or
        :func:`AnnotatedDataFrame.execute`. If that has not happened yet, accessing this runs the
        pipeline to compute them (but not the result).
        """
        if self._pending is not None and not self._pending.done:
            self._pending.run()
        return self._processing_stats

    @property
    def trackers(self) -> list[PipelineElementTracker]:
        """
        The observers of what each step does to the data, see
        :class:`damast.core.tracking.PipelineElementTracker`.

        Settable, so that a pipeline from :func:`load` - which is built from the saved file alone,
        and whose trackers are therefore the defaults - can be given different ones.
        """
        return self._trackers

    @trackers.setter
    def trackers(self, value: list[PipelineElementTracker]):
        self._trackers = list(value)

    @property
    def output_specs(self):
        if not self.is_ready:
            raise RuntimeError(
                f"{self.__class__.__name__}.output_specs: pipeline is not yet ready to run. "
                f"Please call 'prepare()' to set the correct output specs"
            )

        return self._output_specs

    def add(
            self,
            name: str,
            transformer: PipelineElement,
            name_mappings: dict[str, str] | None = None,
    ) -> DataProcessingPipeline:
        """
        Add a pipeline step

        :param name: Name of the step
        :param transformer: The transformer that shall be executed
        :param name_mappings: Allow to define a name mapping for this pipeline element instance
        :return:
        """
        transformer.set_parent(pipeline=self)
        if name_mappings is not None:
            if len(transformer.input_specs) == 1 and DAMAST_DEFAULT_DATASOURCE not in name_mappings:
                # the declared names, not input_specs/output_specs: a mapping maps from the name
                # as declared, so a pattern like 'reverse_{{local_index}}' must be matched in that
                # form - its resolved form is not a key one can map from
                known_spec = transformer.declared_names
                transformer._name_mappings = { DAMAST_DEFAULT_DATASOURCE: name_mappings.copy() }

                unknown = set(name_mappings.keys()) - known_spec
                unassigned = known_spec - set(name_mappings.keys())
                if unknown:
                    msg = f"{transformer.__class__.__name__}: cannot map from: {', '.join(unknown)}"
                    if unassigned:
                        msg += f", did you mean to map from one of: {', '.join(unassigned)}?"
                    raise ValueError(msg)

        self.processing_graph.add_node(
                Node(name=name,
                     transformer=transformer
                     )
        )
        self.is_ready = False
        return self

    def join(
            self,
            name: str,
            operator: PipelineElement,
            data_source: DataProcessingPipeline | None = None,
            name_mappings: dict[str, str] | None = None,
    ) -> DataProcessingPipeline:
        """
        Add a pipeline step

        :param name: Name of the step
        :param transformer: The transformer that shall be executed
        :param name_mappings: Allow to define a name mapping for this pipeline element instance
        :return:
        """
        operator.set_parent(pipeline=self)
        if name_mappings is not None:
            operator._name_mappings = name_mappings.copy()

        self.processing_graph.join(
                name=name,
                processing_graph=data_source.processing_graph if data_source else None,
                operator=operator
        )
        self.is_ready = False
        return self

    def extend(self, pipeline: DataProcessingPipeline) -> DataProcessingPipeline:
        """
        Append the steps of another pipeline, e.g. to chain a reusable pipeline after own steps.

        The steps are copied, under their names and with their name mappings, so `pipeline` stays
        usable on its own and the result saves as a flat sequence of steps.

        Example:

        ```python
        pipeline = DataProcessingPipeline(name="release").add("clean", DropMissingOrNan(),
                                                              name_mappings={"x": "mmsi"})
        pipeline.extend(VoyageKAnonymity(key_env="AIS_PSEUDONYM_KEY"))
        ```

        Args:
            pipeline: Pipeline whose steps to append - it must have a single datasource

        Returns:
            This pipeline

        Raises:
            ValueError: If `pipeline` joins more than one datasource
        """
        if len(pipeline.processing_graph.datasource_nodes()) > 1:
            raise ValueError(f"{self.__class__.__name__}.extend: cannot append '{pipeline.name}',"
                             " which joins several datasources")

        for node in pipeline.processing_graph.nodes():
            if node.is_datasource():
                continue
            transformer = copy.deepcopy(node.transformer)
            transformer.set_parent(pipeline=self)
            self.processing_graph.add_node(Node(name=node.name, transformer=transformer))

        self.is_ready = False
        return self

    @classmethod
    def validate(
            cls, processing_graph: ProcessingGraph, metadata: dict[str, MetaData]
    ) -> dict[str, Any]:
        """
        Validate the existing pipeline and collect the minimal input and output data specification.

        :param steps: processing steps
        :param metadata: the input metadata for this pipeline as dictionary of input datasource to metadata
        :return: The minimal output specification for this pipeline
        """
        processing_graph.clear_state()

        current_specs: dict[list[DataSpecification]] = {}
        for ds_name, ds_metadata in metadata.items():
            # Keep track of the expected (minimal) specs at each step in the pipeline
            current_specs[ds_name] = copy.deepcopy(
                ds_metadata.columns
            )

        for idx, node in enumerate(processing_graph.nodes(), start=1):
            if node.name is None:
                raise ValueError(
                    f"{cls.__name__}.validate: missing name processing step"
                )

            if not hasattr(node.transformer, "transform"):
                raise AttributeError(
                    f"{cls.__name__}.validate: processing step '{node.name}' does not fulfill the"
                    f" TransformerMixin requirements - no method 'fit_transform' found"
                )

            try:
                logger.info(f"#{idx} validate {node}")
                if node.name in current_specs and node.is_datasource():
                    datasource = node.name
                    md = MetaData(columns=current_specs[datasource], annotations=[])
                    node_input_specs = list(node.transformer.input_specs.values())[0]
                    fulfillment = md.get_fulfillment(expected_specs=node_input_specs)
                    if not fulfillment.is_met():
                        raise RuntimeError(
                            f"{cls.__name__}.validate: Input requirements are not fulfilled (for datasource '{node.transformer}'). "
                            f"Current input available (at step '{node.name}'): {fulfillment.to_str(indent=4)}"
                        )
                    node.validation_output_spec = DataSpecification.merge_lists(node_input_specs,
                                                                                current_specs[datasource])
                else:
                    for i in node.inputs():
                        for from_node,to_node,data in processing_graph._graph.in_edges(node, data=True):
                            slot = data['slot']

                            md = MetaData(columns=from_node.validation_output_spec, annotations=[])
                            fulfillment = md.get_fulfillment(expected_specs=node.transformer.input_specs[slot])
                            if not fulfillment.is_met():
                                raise RuntimeError(
                                    f"{cls.__name__}.validate: Input requirements are not fulfilled {node} (for {slot=}). "
                                     f"Current input available (at step '{node.name}'): {fulfillment.to_str(indent=4)}"
                                )

                            if not node.validation_output_spec:
                                # A declared output (re)defines its column - e.g. a step may change
                                # a column's type - as AnnotatedDataFrame.update() does at runtime
                                node.validation_output_spec = DataSpecification.merge_lists(
                                    from_node.validation_output_spec, node.transformer.output_specs,
                                    strategy=DataSpecification.MergeStrategy.OTHER)
                            else:
                                node.validation_output_spec = DataSpecification.merge_lists(node.transformer.output_specs, node.validation_output_spec)

                            if node.transformer.exclusive_output:
                                output_columns = {spec.name for spec in node.transformer.output_specs}
                                node.validation_output_spec = [spec for spec in node.validation_output_spec
                                                               if spec.name in output_columns]
                            dropped = node.transformer.dropped_columns()
                            node.validation_output_spec = [spec for spec in node.validation_output_spec
                                                           if spec.name not in dropped]

            except Exception as e:
                msg = ''.join(tc.format_exception(e)[-2:])
                raise RuntimeError(f"Validation of step #{idx} in pipeline ({node}) failed: name_mappings: {node.transformer.name_mappings}"
                                   f"{msg}")

        return {"processing_graph": processing_graph, "output_spec": node.validation_output_spec}

    @classmethod
    def _declared_interface(
            cls, processing_graph: ProcessingGraph
    ) -> tuple[dict[str, list[DataSpecification]], list[DataSpecification]]:
        """
        Statically compute the pipeline's minimal input/output contract from the declared
        ``@input``/``@output`` decorators alone - no data required.

        Walks ``processing_graph`` once, tracking - per node - which columns are known to be
        available on its output. Whenever a step's declared input requirement is not yet
        covered by what is known available, it is attributed to the datasource feeding that
        branch (added to that datasource's minimal required-input set) and treated as available
        from then on, so a later step needing the same column doesn't count it twice. This
        mirrors `validate`'s data-driven fulfillment walk, but infers the requirement instead of
        checking it against real data.

        Args:
            processing_graph: The processing graph to walk

        Returns:
            A tuple ``(required, output_spec)``: ``required`` maps each datasource name to its
            minimal list of required `DataSpecification`, and ``output_spec`` is the pipeline's
            minimal guaranteed output column list

        Raises:
            RuntimeError: If a step's input requirement can only be attributed to more than one
                datasource, because it first surfaces after those datasources have been joined,
                or to none, because an upstream step with exclusive output drops it
        """
        required: dict[str, list[DataSpecification]] = {
            ds_node.name: [] for ds_node in processing_graph.datasource_nodes()
        }
        known: dict[str, list[DataSpecification]] = {}
        origin: dict[str, set] = {}

        node = None
        for node in processing_graph.nodes():
            if node.is_datasource():
                known[node.uuid] = []
                origin[node.uuid] = {node.name}
                continue

            merged_known: list[DataSpecification] = []
            merged_origin: set = set()
            for from_node, _to_node, data in processing_graph._graph.in_edges(node, data=True):
                slot = data["slot"]
                available_names = {s.name for s in known[from_node.uuid]}
                expected = node.transformer.input_specs.get(slot, [])
                missing = [s for s in expected if s.name not in available_names]

                if missing:
                    from_origins = origin[from_node.uuid]
                    if not from_origins:
                        raise RuntimeError(
                            f"{cls.__name__}._declared_interface: step '{node.name}' requires"
                            f" column(s) {[s.name for s in missing]}, which are dropped by an"
                            " upstream step with exclusive output"
                        )
                    if len(from_origins) != 1:
                        raise RuntimeError(
                            f"{cls.__name__}._declared_interface: step '{node.name}' requires"
                            f" column(s) {[s.name for s in missing]} that cannot be statically"
                            " attributed to a single datasource - they are only known missing"
                            f" after datasources {sorted(from_origins)} have already been"
                            " joined. Declare them explicitly before the join instead."
                        )
                    (origin_ds,) = from_origins
                    required[origin_ds] = DataSpecification.merge_lists(missing, required[origin_ds])
                    known[from_node.uuid] = DataSpecification.merge_lists(missing, known[from_node.uuid])

                merged_known = DataSpecification.merge_lists(known[from_node.uuid], merged_known)
                merged_origin |= origin[from_node.uuid]

            known[node.uuid] = DataSpecification.merge_lists(node.transformer.output_specs, merged_known)
            origin[node.uuid] = merged_origin
            if node.transformer.exclusive_output:
                # nothing else passes this step - so no datasource can supply further columns
                output_columns = {spec.name for spec in node.transformer.output_specs}
                known[node.uuid] = [spec for spec in known[node.uuid] if spec.name in output_columns]
                origin[node.uuid] = set()
            dropped = node.transformer.dropped_columns()
            known[node.uuid] = [spec for spec in known[node.uuid] if spec.name not in dropped]

        output_spec = known[node.uuid] if node is not None else []
        return required, output_spec

    def input_metadata(self, datasource: str = DAMAST_DEFAULT_DATASOURCE) -> MetaData:
        """
        The minimal input contract for one of this pipeline's datasources - the columns it
        must supply - statically derived from the declared ``@input``/``@output`` decorators of
        every step in its chain. No data, and no prior call to `prepare`, is required.

        Example:

        ```python
        pipeline = DataProcessingPipeline(name="p").add("step", MyTransformer())
        metadata = pipeline.input_metadata()
        ```

        Args:
            datasource: Name of the datasource - as passed to `add`/`join`, or the default
                `DAMAST_DEFAULT_DATASOURCE` for a single-datasource pipeline

        Returns:
            `MetaData` describing the minimal columns required from ``datasource``

        Raises:
            ValueError: If ``datasource`` does not name a datasource of this pipeline
            RuntimeError: See `_declared_interface`
        """
        required, _ = self._declared_interface(self.processing_graph)
        if datasource not in required:
            raise ValueError(
                f"{self.__class__.__name__}.input_metadata: unknown datasource '{datasource}',"
                f" known datasources: {sorted(required.keys())}"
            )
        return MetaData(columns=required[datasource], annotations=[])

    def output_metadata(self) -> MetaData:
        """
        This pipeline's minimal guaranteed output contract, statically derived from the
        declared ``@input``/``@output`` decorators of every step. No data, and no prior call to
        `prepare`, is required.

        .. note::
            This differs from `output_specs` (populated by `prepare`), which reflects what the
            pipeline actually produced the last time it ran against real data - informed by
            observed dtypes and value ranges. `output_metadata` only reports what every run is
            guaranteed to produce by declaration.

        Example:

        ```python
        pipeline = DataProcessingPipeline(name="p").add("step", MyTransformer())
        metadata = pipeline.output_metadata()
        ```

        Returns:
            `MetaData` describing the pipeline's minimal guaranteed output columns

        Raises:
            RuntimeError: See `_declared_interface`
        """
        _, output_spec = self._declared_interface(self.processing_graph)
        return MetaData(columns=output_spec, annotations=[])

    def validate_record(
            self, record: dict[str, Any], datasource: str = DAMAST_DEFAULT_DATASOURCE
    ) -> pydantic.BaseModel:
        """
        Validate a single record against this pipeline's declared input contract for
        ``datasource``, before it is wrapped into an `AnnotatedDataFrame` and submitted to
        `transform`.

        Example:

        ```python
        pipeline = DataProcessingPipeline(name="p").add("step", MyTransformer())
        pipeline.validate_record({"mmsi": 123456789, "lon": 10.5, "lat": 59.9})
        ```

        Args:
            record: The record to validate, as a plain dict of column name to value
            datasource: Name of the datasource ``record`` is meant for

        Returns:
            The validated (range/type-checked) `pydantic.BaseModel` instance

        Raises:
            pydantic.ValidationError: If ``record`` does not conform to ``datasource``'s
                minimal input contract
            ValueError: If ``datasource`` does not name a datasource of this pipeline
        """
        model = PydanticExporter().to_pydantic_model(self.input_metadata(datasource))
        return model(**record)

    def save(self, dir: str | Path) -> Path:
        """
        Save the processing pipeline

        :param dir: directory where to save this pipeline
        """
        base_dir = Path(dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        filename = base_dir / f"{self.name}{DAMAST_PIPELINE_SUFFIX}"

        with open(filename, "w") as f:
            yaml.dump(dict(self), f)
        return filename

    def fingerprint(self) -> dict[str, Any]:
        """
        What determines this pipeline's result - for a key of it, e.g. in an experiment's protocol.

        Unlike its description (``dict(pipeline)``), it holds no random node ids and no directories: steps are
        numbered in the order they were added, edges refer to those numbers. Each step has the SHA-256 of its
        class' source, so that a change of the code - not only of the parameters - changes it.

        :return: ``name``, ``steps`` (per step its ``name``, ``transformer`` description and ``source`` digest,
            None if the source is unavailable) and ``edges``
        """
        nodes = list(self.processing_graph.nodes())
        index = {str(node.uuid): position for position, node in enumerate(nodes)}
        graph = dict(self.processing_graph)

        return {
            "name": self.name,
            "steps": [
                {
                    "name": node.name,
                    "transformer": dict(node.transformer),
                    "source": self.source_digest(type(node.transformer)),
                }
                for node in nodes
            ],
            "edges": [{"from": index[edge["from"]], "to": index[edge["to"]], "slot": edge["slot"]}
                      for edge in graph["edges"]],
        }

    @classmethod
    def source_digest(cls, klass: type) -> str | None:
        """
        The SHA-256 of a class' source.

        :param klass: The class
        :return: The digest, None if the source is not available - e.g. for a class defined interactively
        """
        try:
            source = inspect.getsource(klass)
        except (OSError, TypeError):
            return None

        return hashlib.sha256(source.encode("utf-8")).hexdigest()

    def stays_within(self, column: str) -> bool:
        """
        Whether every step combines only rows sharing a value of the column - see :meth:`steps_across`.

        :param column: The column the data would be split by
        :return: True if the pipeline gives the same result on the data split by the column, part by part
        """
        return not self.steps_across(column)

    def steps_across(self, column: str) -> list[str]:
        """
        The steps that may combine rows with different values of the column - as declared by
        :attr:`damast.core.transformations.PipelineElement.LOCALITY`, so a join of another datasource among them.

        :param column: The column the data would be split by
        :return: The names of those steps
        """
        return [node.name for node in self.processing_graph.nodes() if not node.transformer.stays_within(column)]

    def check_partitionable(self, column: str) -> None:
        """
        Ensure that the pipeline can run on the data split by the column, one part after another: every step
        stays within the column's values, and every tracker merges the statistics of the parts.

        :param column: The column the data would be split by
        :raise ValueError: If a step may combine rows across values of the column, or a tracker cannot merge
        """
        steps = self.steps_across(column)
        if steps:
            raise ValueError(f"{self.__class__.__name__} '{self.name}': the steps {steps} may combine rows with"
                             f" different '{column}' - declare their LOCALITY if they do not")

        trackers = [tracker.__class__.__name__ for tracker in self._trackers if not tracker.merges()]
        if trackers:
            raise ValueError(f"{self.__class__.__name__} '{self.name}': the trackers {trackers} cannot merge the"
                             f" statistics of parts")

    def merge_processing_stats(self, runs: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
        """
        Make the statistics of runs on disjoint parts of the data those of this pipeline - as if it had run
        on all the data once - see :meth:`damast.core.tracking.PipelineElementTracker.merge`.

        :param runs: :func:`processing_stats` of each run
        :return: The merged statistics, now :func:`processing_stats`
        """
        merged = {}
        for step in runs[0] if runs else []:
            reports = [run.get(step, {}) for run in runs]
            statistics = merged.setdefault(step, {})
            for tracker in self._trackers:
                statistics.update(tracker.merge(reports))

        self._processing_stats = merged
        return merged

    def load_stats(self, filename: str | Path) -> dict[str, dict[str, Any]]:
        """
        Take the statistics of a run as written by :meth:`save_stats` - e.g. of a run whose result is reused.

        :param filename: The file :meth:`save_stats` wrote
        :return: The statistics, now :func:`processing_stats`
        """
        with open(filename) as f:
            self._processing_stats = yaml.safe_load(f)["steps"] or {}

        return self._processing_stats

    def save_stats(self, dir: str | Path | None = None) -> Path:
        """
        Save the statistics of the last :func:`transform` run - see :func:`processing_stats`.

        Written automatically at the end of :func:`transform`, so that a run leaves an audit trail
        of what each step did even without an experiment tracker.

        :param dir: Directory to write to, :attr:`base_dir` if not given
        :return: The path of the written report
        """
        base_dir = Path(dir) if dir is not None else self.base_dir
        base_dir.mkdir(parents=True, exist_ok=True)
        filename = base_dir / f"{self.name}{DAMAST_STATS_SUFFIX}"

        with open(filename, "w") as f:
            # sort_keys=False: the steps are a sequence of events, so alphabetising them would
            # lose the execution order the statistics only make sense in
            yaml.dump({"name": self.name, "steps": self._processing_stats}, f, sort_keys=False)
        return filename

    def __iter__(self):
        yield "name", self.name
        yield "description", self.description
        yield "meta", self._meta
        yield "base_dir", str(self.base_dir)
        yield "processing_graph", dict(self.processing_graph)

    def save_state(self,
                   df: AnnotatedDataFrame,
                   dir: str | Path) -> Path:
        """
        Save the processing pipeline

        :param dir: directory where to save this pipeline
        """
        filename = Path(dir) / f"{self.name}{VAEX_STATE_SUFFIX}"
        #df.lazyframe.state_write(file=filename)
        df.lazyframe.serialize(filename)
        return filename

    @classmethod
    def load(cls, path: str | Path, name: str = "*") -> DataProcessingPipeline:
        """
        Load a :class:`DataProcessingPipeline` from file (without suffix :attr:`DAMAST_PIPELINE_SUFFIX`)

        :param path: Directory containing pipeline(s) (with fiven suffix) or pipeline filename
        :name: Name of file(s) without suffix. Can be a Regex expression
        """
        basename = f"{name}{DAMAST_PIPELINE_SUFFIX}"
        path = Path(path)
        if path.is_dir():
            files = list(path.glob(basename))
        elif path.is_file():
            files = [path]
        else:
            raise RuntimeError("{self.__class__.__name__}.load: {path}"
                               " is neither directory nor file")

        if len(files) == 1:
            filename = files[0]
        elif len(files) == 0:
            raise FileNotFoundError(
                f"{cls.__name__}.load: could not find '{basename}' in {dir}"
            )
        else:
            raise RuntimeError(
                f"{cls.__name__}.load: multiple pipeline available, pls be more specific:"
                f" {','.join([x.name for x in files])}"
            )

        with open(filename, "r") as f:
            data = yaml.load(f, Loader=yaml.SafeLoader)

        return cls(**data)

    @classmethod
    def load_state(
            cls, df: AnnotatedDataFrame, dir: str | Path, name: str = "*"
    ) -> AnnotatedDataFrame:
        """
        Load a ``vaex`` state (from file) to a :class:`damast.core.AnnotatedDataFrame`.

        :param df: The data-frame
        :param dir: Directory of vaex state file
        :param name: Regex describing vaex state file (without :attr:`VAEX_STATE_SUFFIX`)
        :raises FileNotFoundError: If no files found
        :raises RuntimeError: If multiple vaex-states satisfies the ``name`` requirement.
        :return: The data-frame with applied state
        """
        basename = f"{name}{VAEX_STATE_SUFFIX}"
        dir_path = Path(dir)

        files = list(dir_path.glob(basename))
        if len(files) == 1:
            filename = files[0]
        elif len(files) == 0:
            raise FileNotFoundError(
                f"{cls.__name__}.load: could not find '{basename}' in {dir_path}"
            )
        else:
            raise RuntimeError(
                f"{cls.__name__}.load: multiple pipeline available, pls be more specific:"
                f" {','.join([x.name for x in files])}"
            )

        #df.dataframe.state_load(file=filename)
        df.lazyframe = df.dataframe.deserialize(filename)
        return df

    def prepare(self,
                name_mappings: dict[str, dict[str, any]] | None = None,
                **dataframes) -> DataProcessingPipeline:
        """
        Prepare the pipeline by applying necessary name mapping and validating all steps that define the pipeline.

        A :class:`DataProcessingPipeline` must be prepared before execution.

        :returns: This instance of data processing pipeline
        """
        if not dataframes:
            raise RuntimeError("DataProcessingPipeline.prepare: missing dataframes")

        pipeline = copy.deepcopy(self)

        # Update the pipeline mapping with a temporary overlay
        if name_mappings:
            for df_name, df_name_mapping in name_mappings.items():
                if df_name in pipeline.name_mappings:
                    pipeline.name_mappings[df_name].update(df_name_mapping)
                else:
                    pipeline.name_mappings[df_name] = df_name_mapping

        # At this stage, ensure that the dataframes conforms to their metadata
        metadata = OrderedDict()
        for name, df in dataframes.items():
            try:
                df.validate_metadata()
            except ValueError as e:
                raise RuntimeError(
                    f"{self.__class__.__name__}.prepare: specification of the provided AnnotatedDataFrame '{name}'"
                    f" does not match its data. If you modified the frame after construction ensure"
                    f" consistency between 'data' and 'metadata' by using "
                    f" AnnotatedDataFrame.validate_metadata()"
                    f" -- {e}"
                ) from e

            # The pipeline will define a name mapping (only for items in its interface)
            if name in pipeline.name_mappings:
                for k, v in pipeline.name_mappings[name].items():
                    for node in pipeline.processing_graph.nodes():
                        pipeline_element = node.transformer

                        for dataset, mapping in pipeline_element.name_mappings.items():
                            for from_val, to_val in mapping.items():
                                if to_val == k:
                                    pipeline_element.name_mappings[dataset][from_val] = v

            metadata[name] = df.metadata

        validation_result = pipeline.validate(processing_graph=pipeline.processing_graph,
                                          metadata=metadata)

        pipeline.processing_graph = validation_result["processing_graph"]
        pipeline._output_specs: list[DataSpecification] = validation_result["output_spec"]

        pipeline.is_ready = True
        return pipeline

    def transform(self,
                  df: AnnotatedDataFrame,
                  name_mappings: dict[str, dict[str,any]] | None = None,
                  verbose: bool = False,
                  **kwargs) -> AnnotatedDataFrame:
        """
        Apply pipeline on given annotated dataframe

        This only builds the lazy plan of the result. What needs the data - checking each step's
        output against its metadata, the trackers' statistics and the result's updated metadata -
        is computed together with the result, in the single streaming pass of
        :func:`AnnotatedDataFrame.export`, :func:`AnnotatedDataFrame.collect` or
        :func:`AnnotatedDataFrame.execute` on the returned frame. A violation is raised from there,
        naming the step, and the statistics report (:func:`save_stats`) is written then.

        .. note::
            If any filters are applied by the pipeline, these are executed at the end of the
            transformation.

        :param df: The input dataframe
        :returns: The transformed dataframe
        """
        # the statistics describe this run, so anything a previous one left behind has to go
        self._processing_stats = {}
        self._steps_in_flight = set()
        self._pending = PendingQueries()
        # an input still pending from another pipeline's run is computed in this run's pass
        for dataframe in [df, *kwargs.values()]:
            if isinstance(dataframe, AnnotatedDataFrame) and dataframe.pending is not None:
                self._pending.absorb(dataframe.pending)
        with deferred.running(self._pending):
            adf = self._transform(df, name_mappings=name_mappings, verbose=verbose, **kwargs)

        self._pending.on_complete(self.save_stats)
        adf.pending = self._pending
        return adf

    def _transform(self,
                   df: AnnotatedDataFrame,
                   name_mappings: dict[str, dict[str, any]] | None,
                   verbose: bool,
                   **kwargs) -> AnnotatedDataFrame:
        """See :func:`transform` - runs with the pending queries of the run in place."""
        self._pending.label = "input"

        dataframes = { DAMAST_DEFAULT_DATASOURCE: df }
        for x in self.processing_graph.get_joins():
            if x.name not in kwargs:
                raise RuntimeError("DataProcessingPipeline.transform: "
                                   "missing data source argument"
                                   f" for join '{x}' - found {kwargs.keys()}")
            dataframes[x.name] = kwargs[x.name]

        for label, dataframe in dataframes.items():
            if not isinstance(df, AnnotatedDataFrame):
                raise TypeError(
                    f"{self.__class__.__name__}.transform"
                    f" expected an annotated dataframe for processing ({label=}), "
                    f"got {type(df)}"
                )

        pipeline = self.prepare(name_mappings=name_mappings, **dataframes)

        for name, df in dataframes.items():
            if df.is_empty():
                raise RuntimeError(
                    f"{self.__class__.__name__}.transform: there is no data available to transform using datasource '{name}'"
            )

        if pipeline._inplace_transformation:
            in_dataframes = dataframes
        else:
            in_dataframes = {x: copy.deepcopy(y) for x,y in dataframes.items()}

        adf = pipeline._run(in_dataframes, verbose=verbose)
        assert isinstance(adf, AnnotatedDataFrame)
        self._pending.label = "result metadata"
        adf.validate_metadata(validation_mode=damast.core.ValidationMode.UPDATE_METADATA)
        return adf

    def _run(self,
             dataframes: dict[str, AnnotatedDataFrame],
             verbose: bool = True) -> AnnotatedDataFrame:
        iterator = enumerate(self.processing_graph.nodes(), start=1)
        if not verbose:
            iterator = tqdm(iterator, desc="Step ", total=len(self.processing_graph))

        for idx, node in iterator:
            # ensure clean state
            if node.result:
                self.processing_graph.clear_state()

            try:
                logger.info(f"#{idx} run {node}")
                if node.name in dataframes and node.is_datasource():
                    node.result = node.transformer.fit_transform(dataframes[node.name])
                    AnnotatedDataFrame.ensure_type(node.result)
                else:
                    node.result = self.processing_graph.execute(node)

                if verbose:
                    print(f"Preview step #{idx} {node} (1 row)")
                    print(f"{node.result.head(1).collect()}")
            except Exception as e:
                # Keep the full original traceback - truncating to the last frames only
                # hides exactly where in the pipeline element (not in damast internals) the
                # error actually originated.
                msg = ''.join(tc.format_exception(e))
                for slot, df in self.processing_graph.get_current_inputs(node).items():
                    msg += f"\ninput '{slot}': "
                    if df is None:
                        msg += "<not available>"
                    else:
                        try:
                            msg += f"\n{df.head(1).collect()}"
                        except Exception as preview_error:
                            msg += f"<failed to preview: {preview_error}>"

                if 'DAMAST_INTERACTIVE' in os.environ:
                    if str(os.environ['DAMAST_INTERACTIVE']).lower() == "true":
                        breakpoint()

                raise RuntimeError(f"Step #{idx} in pipeline ({node}) failed: name_mappings: {node.transformer.name_mappings}\n\
                        {msg}") from e
        return node.result


    def on_transform_start(self,
                           step: PipelineElement,
                           dataframes: dict[str, AnnotatedDataFrame]):
        """
        Let every tracker see a step's input before it runs - see :attr:`trackers`.

        This also outputs a message in INFO log level.
        """
        # a step is announced once per datasource, so without this a tracker would see a join twice
        if step.uuid in self._steps_in_flight:
            return
        self._steps_in_flight.add(step.uuid)

        logger.info(f"[transform] start: {step.__class__.__name__} - {step.name_mappings}")

        step_name = self.processing_graph[step.uuid].name
        pending = deferred.current()
        if pending is not None:
            pending.label = f"step '{step_name}' ({step.__class__.__name__})"

        self._processing_stats[step_name] = {}
        for tracker in self._trackers:
            tracker.on_step_start(step, dataframes)

    def on_transform_end(self,
                         step: PipelineElement,
                         adf: AnnotatedDataFrame):
        """
        Collect what every tracker has to report about a step that just ran - see :attr:`trackers`.

        The trackers' results are merged into :func:`processing_stats` under the step's name.
        This also outputs a message in INFO log level.
        """
        if step.uuid not in self._steps_in_flight:
            return
        self._steps_in_flight.discard(step.uuid)

        step_name = self.processing_graph[step.uuid].name
        statistics = self._processing_stats.setdefault(step_name, {})
        pending = deferred.current()

        # A tracker's query reads only the columns it needs, so after projection pushdown its plan no longer
        # matches the pipeline's: polars would scan the input and redo every earlier step once per query.
        # A cache point shares the step's output between the result and all queries of the single pass.
        # The select on top is not a no-op for polars (2.1, 2.2): a plan whose root is a cache over a subplan
        # reading another cache twice - a step joining its input with itself - panics when collected.
        if pending is not None and any(tracker.READS_DATA for tracker in self._trackers):
            adf.lazyframe = adf.lazyframe.cache().select(polars.all())

        for tracker in self._trackers:
            report = tracker.on_step_end(step, {DAMAST_DEFAULT_DATASOURCE: adf})
            if not isinstance(report, Deferred):
                statistics.update(report)
            elif pending is not None:
                pending.add(report, statistics.update)
            else:
                statistics.update(report.resolve())

        # Report whatever the trackers happened to measure, so that a custom set of them degrades
        # the message instead of breaking it
        details = []
        if "processing_time_in_s" in statistics:
            details.append(f"{statistics['processing_time_in_s']} seconds")
        if "output_dataframe_length" in statistics:
            details.append(f"{statistics['output_dataframe_length']} remaining rows")
        logger.info(f"[transform] end: {step.__class__.__name__} - {step.name_mappings}"
                    f"{': ' + ', '.join(details) if details else ''}")

    def __repr__(self) -> str:
        """
        Create the representation string for this :class:`DataProcessingPipeline`.

        :returns: String representation
        """
        return self.to_str()

    def to_str(self, indent_level: int = 0) -> str:
        return self.processing_graph.to_str(indent_level=indent_level)

    def __deepcopy__(self, memo) -> DataProcessingPipeline:
        pipeline = copy.copy(self)

        pipeline._name_mappings = copy.deepcopy(self._name_mappings)
        pipeline._processing_stats = copy.deepcopy(self._processing_stats)
        pipeline.processing_graph = copy.deepcopy(self.processing_graph)
        pipeline._output_specs = [copy.deepcopy(x) for x in self._output_specs]
        # '_trackers' stays shared on purpose: 'prepare' copies the pipeline, but the transformers
        # keep calling the original's hooks, so the caller's own tracker instances are the ones
        # that run and hold state
        return pipeline

    #: The run's pending queries hold LazyFrames, whose plans may contain UDFs that capture this
    #: pipeline's elements - see :func:`PipelineElement.__getstate__`
    _RUNTIME_ATTRIBUTES = (*PipelineElement._RUNTIME_ATTRIBUTES, "_pending", "_steps_in_flight")

    def __setstate__(self, state: dict[str, Any]):
        super().__setstate__(state)

        self.__dict__.setdefault("_pending", None)
        self.__dict__.setdefault("_steps_in_flight", set())

    def describe(self) -> str:
        """
        Render a saved pipeline's interface and steps, without needing any input data.

        The 'Interface' section lists, per datasource, the columns its first consuming step
        declares - this is the external contract for that datasource: a step further downstream
        consumes columns the pipeline itself has already produced, not the raw datasource.
        """
        lines = [f"Pipeline: {self.name}"]
        if self.description:
            lines.append(f"Description: {self.description}")
        lines.append(f"Base dir: {self.base_dir}")

        graph = self.processing_graph

        lines.append("")
        lines.append("Interface:")
        required, _ = self._declared_interface(graph)
        for ds_node in graph.datasource_nodes():
            lines.append(f"  {ds_node.name}:")
            if not list(graph.successors(ds_node)):
                lines.append("    (no steps consume this datasource)")
                continue

            specs = required.get(ds_node.name, [])
            if not specs:
                lines.append("    (no column requirements declared)")
            else:
                lines.append(DataSpecification.to_str(specs, indent_level=2).rstrip("\n"))

        lines.append("")
        lines.append("Steps:")
        for idx, node in enumerate(graph.nodes(), start=1):
            # node.transformer.to_str() already includes the class name as its first line
            lines.append(f"#{idx} {node.name}")
            lines.append(node.transformer.to_str(indent_level=1).rstrip("\n"))

        return "\n".join(lines)

def polar_data_type_constructor(loader, tag_suffix, node):
    module_whitelist = ["polars.datatypes.classes"]
    for m in module_whitelist:
        if tag_suffix.startswith(m):
            module = importlib.import_module(m)
            object_name = tag_suffix.replace(m + ".","")
            return getattr(module, object_name)

    raise ValueError(f"damast.core.dataprocessing: no constructor registered for {tag_suffix=}")

yaml.SafeLoader.add_multi_constructor("tag:yaml.org,2002:python/name:", polar_data_type_constructor)
