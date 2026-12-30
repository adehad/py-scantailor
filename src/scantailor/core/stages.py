"""What a stage declares, and the check of a stage list.

An output is a type, a subclass of :class:`Pixels`, :class:`Transformation` or
:class:`Measurement`. A stage is a function under :func:`stage`, and its
signature is its declaration: every parameter but the :class:`PageRun` names an
output the stage reads, and the return annotation names the outputs it writes.
What connects two stages is the type they both name. A stage takes a value from
the nearest stage above that writes the type or a subclass of it, so another
stage that writes a :class:`ContentArea` can replace or follow Select Content
without a change to Margins.

:func:`plan` takes a proposed list and answers, from the declarations alone,
whether the stages can run in that order and what a user should know about it.
:func:`dependents` answers which stages use what given ones write.
"""

import inspect
import types
from abc import abstractmethod
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from importlib import import_module
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Final,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np
from pydantic import BaseModel, ConfigDict

from scantailor.core.models import ImageId, OrthogonalDegrees, PageId
from scantailor.core.page_geometry import PageFrame, PageGeometry, boxes_seen_in
from scantailor.core.stage_findings import (
    QT_TRANSLATE_NOOP,
    Effect,
    Finding,
    Rule,
    StageName,
)
from scantailor.core.transformation import ImageTransformation, Rect
from scantailor.filters.page_layout.params import Params as MarginsParams
from scantailor.filters.select_content.params import Params as SelectContentParams

if TYPE_CHECKING:
    from scantailor.core.pipeline import PipelineOptions
    from scantailor.core.stage_sequence import StageSequence

_FIX_ORIENTATION: Final = StageName("st-fix-orientation", "Fix Orientation")

type Polygon = tuple[tuple[float, float], ...]
"""Corners as x and y, in the pixels of the scan after Fix Orientation."""


class Scope(StrEnum):
    """How often a stage runs, widest first.

    :func:`plan` refuses a page stage above a scan stage, because the pages are
    known only once every scan stage has run.
    """

    SCAN = "scan"
    """Once for each scanned image, before it is cut into pages.

    Both halves of a spread share the result.
    """
    PAGE = "page"
    """Once for each page, so each half of a spread has its own result."""


class StageOutput(BaseModel):
    """One thing a stage can offer to the stages below it.

    A subclass is one output. Its docstring says what it holds, and its fields
    are the value.
    """

    model_config = ConfigDict(frozen=True)

    label: ClassVar[str]
    """What a message to the user calls the output, such as "the content box"."""

    provided: ClassVar[bool] = False
    """Whether the host has a value of this type before any stage runs.

    A class says it for itself, as ``class Scan(Pixels, provided=True)``. A
    subclass does not inherit it. Only the host's own types may set it, because
    :func:`plan` takes it at its word.
    """

    def __init_subclass__(cls, *, provided: bool = False, **config: Any) -> None:
        """Note whether the host provides the new output."""
        super().__init_subclass__(**config)
        cls.provided = provided


class Pixels(StageOutput):
    """An image. The value is a handle to the pixels and does not hold them."""


class Transformation(StageOutput):
    """A value that places the page on the scan.

    The host applies it to the page's geometry as soon as the stage returns it,
    and composes every one of them into the transformation a page is resampled
    through.
    """

    @abstractmethod
    def place(self, geometry: PageGeometry) -> PageGeometry:
        """Return a page's geometry with this value in it.

        Args:
            geometry (PageGeometry): The geometry the stages above left.
        """


class Measurement(StageOutput):
    """Any other value, which the host keeps for the stages that read it."""


class Scan(Pixels, provided=True):
    """The scan's pixels, on the scan's own grid.

    Every list has them, so a read of them needs no stage that writes them. A
    stage that writes them replaces the pixels.
    """

    label = QT_TRANSLATE_NOOP("StageFinding", "the scan")


class Turn(Transformation):
    """The quarter turns and the trim that put a scan upright.

    The host turns the pixels themselves, which loses nothing, so every other
    output is in the pixels of the turned scan.
    """

    label = QT_TRANSLATE_NOOP("StageFinding", "the turn")
    degrees: OrthogonalDegrees
    """Clockwise rotation."""
    trim: Polygon | None = None
    """What the trim keeps of the scan; None keeps all of it."""

    def place(self, geometry: PageGeometry) -> PageGeometry:
        """Return the geometry cropped to the trim."""
        if self.trim is None:
            return geometry
        return replace(geometry, trim_area=np.array(self.trim, dtype=np.float64))


class SplitLine(Transformation):
    """Where a scan is cut into its pages."""

    label = QT_TRANSLATE_NOOP("StageFinding", "the split line")
    page_area: Polygon | None = None
    """The part of the scan that is this page; None is the whole scan."""

    def place(self, geometry: PageGeometry) -> PageGeometry:
        """Return the geometry cropped to the page."""
        if self.page_area is None:
            return geometry
        return replace(geometry, page_area=np.array(self.page_area, dtype=np.float64))


class Skew(Transformation):
    """The rotation and the shear that straighten a page."""

    label = QT_TRANSLATE_NOOP("StageFinding", "the angle")
    rotation_deg: float
    oblique_deg: float

    def place(self, geometry: PageGeometry) -> PageGeometry:
        """Return the geometry turned and sheared by the angles."""
        return replace(
            geometry, rotation_deg=self.rotation_deg, oblique_deg=self.oblique_deg
        )


class ContentArea(Measurement):
    """The content box and the page box, in the view they were found in.

    Margins lays the page out around the content box and Output whitens outside
    of it.
    """

    label = QT_TRANSLATE_NOOP("StageFinding", "the content box")
    selection: SelectContentParams
    """The boxes, with the drawings they come from when the user drew them."""
    view: tuple[tuple[float, float, float], ...]
    """The 3x3 matrix from the scan's pixels to the view Select Content ran in."""

    def seen_in(self, xform: ImageTransformation) -> tuple[Rect, Rect]:
        """Return the page box and the content box in another view.

        Args:
            xform (ImageTransformation): The transformation to that view.

        Returns:
            tuple[Rect, Rect]: The page box, which is the whole view when none is
            stored, and the content box.
        """
        return boxes_seen_in(self.selection, np.array(self.view), xform)


class Sheet(Transformation):
    """The sheet a page is laid on.

    It is the content with its margins, aligned in the size the pages share.
    """

    label = QT_TRANSLATE_NOOP("StageFinding", "the margins")
    content: tuple[float, float, float, float]
    """Left, top, width and height of the content in the view Margins works in."""
    margins: MarginsParams
    shared_size_mm: tuple[float, float]
    """Width and height of the largest of the pages that are aligned together."""
    content_outline: Polygon
    """The corners of the content."""

    def place(self, geometry: PageGeometry) -> PageGeometry:
        """Return the geometry cropped to the sheet."""
        x, y, width, height = self.content
        content = Rect(x=x, y=y, width=width, height=height)
        frame = PageFrame(content, self.margins, self.shared_size_mm)
        return replace(geometry, frame=frame)


class OutputPage(Pixels):
    """The page as it is written to the output folder."""

    label = QT_TRANSLATE_NOOP("StageFinding", "the output page")


_STORED_NAMES: Final[Mapping[str, type[StageOutput]]] = {
    "pixels": Pixels,
    "scan": Scan,
    "output_page": OutputPage,
    "transformation": Transformation,
    "turn": Turn,
    "split_line": SplitLine,
    "skew": Skew,
    "sheet": Sheet,
    "measurement": Measurement,
    "content_area": ContentArea,
}
"""The part of a path in a project file that stands for each output of the host.

The names are in saved projects, so one stays when its class is renamed.
"""


def stored_names(outputs: Iterable[type[StageOutput]]) -> tuple[str, ...]:
    """Return what a project file calls outputs, each path once.

    A path names the host types an output derives from, widest first, as in
    ``measurement/content_area``. A type that is not the host's own ends at the
    nearest host type. A version that lacks the last type still knows an earlier one.

    Args:
        outputs (Iterable[type[StageOutput]]): The types, as in :attr:`Stage.writes`.
    """
    names = {output: name for name, output in _STORED_NAMES.items()}
    paths = (
        "/".join(names[base] for base in reversed(output.__mro__) if base in names)
        for output in outputs
    )
    return tuple(dict.fromkeys(paths))


def outputs_named(names: Iterable[str]) -> tuple[type[StageOutput], ...]:
    """Return the outputs that :func:`stored_names` gave these names.

    Args:
        names (Iterable[str]): The paths. Each gives the last type in it that this
            version knows. One of an unknown kind gives :class:`StageOutput`, which
            :func:`dependents` takes for any output.
    """
    return tuple(_nearest_known(name.split("/")) for name in names)


def _nearest_known(path: Sequence[str]) -> type[StageOutput]:
    if path[0] not in _STORED_NAMES:
        return StageOutput
    return next(_STORED_NAMES[part] for part in reversed(path) if part in _STORED_NAMES)


def _host_type(output: type[StageOutput]) -> type[StageOutput]:
    known = _STORED_NAMES.values()
    return next(base for base in output.__mro__ if base in known)


@dataclass(kw_only=True)
class PageRun:
    """One run of one stage on one page, as the stage's function sees it."""

    page_id: PageId
    """The page."""
    settings: StageSequence
    """The project's stage settings, which the stage reads and stores its own in."""
    options: PipelineOptions
    """The options of the run."""
    detect: bool
    """Whether the stage may detect what is not stored yet."""
    geometry: PageGeometry
    """The page's geometry as the stages above placed it."""
    metadata: dict[str, object] = field(default_factory=dict)
    """What the stage settled on, for the caller and the log. The stage fills it."""


@dataclass(frozen=True)
class From:
    """Names the stage a parameter reads its output from.

    It goes in the annotation, as ``Annotated[ContentArea, From(other)]``. A
    parameter without it reads from the nearest stage above that writes the type.
    """

    stage: Stage
    """The stage to read from."""


@dataclass(frozen=True)
class Read:
    """One output a stage reads, as its signature says."""

    output: type[StageOutput]
    """The type of the output. A stage that writes a subclass satisfies the read."""
    optional: bool = False
    """The annotation allows None, so the stage also runs when no stage in the list
    writes the output.
    """
    source: Stage | None = None
    """The stage to read it from.

    None reads it from the nearest stage above that writes it.
    """


@dataclass(frozen=True)
class Prefers:
    """A stage that gives a better result when it runs above the declaring one."""

    stage: Stage
    """The stage that should come first."""
    reason: str
    """What the user gets when the stage does not come first, as a sentence."""


@dataclass(frozen=True, kw_only=True)
class Stage:
    """A stage: what :func:`stage` makes of a function.

    Calling it calls the function.
    """

    id: str
    """Its name in a stage list. Built-in ids start with ``st-``."""
    name: str
    """What the user calls it."""
    scope: Scope | None
    """Whether it runs once per scanned image or once per page; None when unknown."""
    version: int = 1
    """A number that goes up when the stage gives other results for the same
    settings, or stores settings an earlier one cannot read.
    """
    run: Callable[..., object] = field(repr=False)
    """The function."""
    parameters: tuple[tuple[str, Read | None], ...] = ()
    """The function's parameters in order, each with the read it stands for, or None for
    the :class:`PageRun`.
    """
    writes: tuple[type[StageOutput], ...] = ()
    """The outputs the function returns."""
    prefers: tuple[Prefers, ...] = ()
    """Stages it works better below."""
    left_out: str = ""
    """What the pages are like without it, as a sentence for the user."""

    @property
    def named(self) -> StageName:
        """How a finding names the stage."""
        return StageName(self.id, self.name)

    @property
    def reads(self) -> tuple[Read, ...]:
        """The outputs the function reads."""
        return tuple(read for _, read in self.parameters if read is not None)

    def __call__(self, *args: object, **kwargs: object) -> object:
        """Call the function."""
        return self.run(*args, **kwargs)

    def __reduce__(self) -> tuple[Callable[[str, str], Stage], tuple[str, str]]:
        """Pickle a stage as the name its module holds it under.

        The decorator leaves the stage where the function was, so the function
        cannot be pickled by its own name.
        """
        return _declared, (self.run.__module__, self.run.__qualname__)


def _declared(module: str, name: str) -> Stage:
    return getattr(import_module(module), name)


def stage[**P, R: StageOutput | tuple[StageOutput, ...] | None](
    *,
    id: str,
    name: str,
    scope: Scope,
    version: int = 1,
    prefers: tuple[Prefers, ...] = (),
    left_out: str = "",
) -> Callable[[Callable[P, R]], Stage]:
    """Declare a function as a stage.

    The signature is the declaration. A parameter annotated :class:`PageRun`
    gets the run. Every other parameter reads the output its annotation names:
    ``T`` must be written above, ``T | None`` may be missing, and
    ``Annotated[T, From(other)]`` reads it from one stage. The function returns
    the outputs it writes: one, a tuple of several, or None.

    A parameter is recognised by its type alone. Its name carries no meaning,
    and the parameters may come in any order.

    Args:
        id (str): The stage's name in a stage list.
        name (str): What the user calls it.
        scope (Scope): How often it runs.
        version (int): As for :attr:`Stage.version`.
        prefers (tuple[Prefers, ...]): Stages it works better below.
        left_out (str): As for :attr:`Stage.left_out`.

    Returns:
        Callable[[Callable[P, R]], Stage]: Turns the function into its stage.

    Raises:
        TypeError: From the returned decorator, when the signature leaves a
            parameter or the return without an annotation, names a type that is
            neither an output with a label nor the run, has a parameter with a
            default or one that cannot be passed by name, or writes an output
            twice. The message names the stage and the parameter.
    """

    def declare(run: Callable[P, R]) -> Stage:
        hints = get_type_hints(run, include_extras=True)
        parameters = []
        for parameter in inspect.signature(run).parameters.values():
            where = f"{name}: the parameter {parameter.name}"
            _refuse_uncallable(parameter, where)
            if parameter.name not in hints:
                msg = f"{where} has no annotation"
                raise TypeError(msg)
            parameters.append((parameter.name, _read(hints[parameter.name], where)))
        if "return" not in hints:
            msg = f"{name}: the function has no return annotation"
            raise TypeError(msg)
        return Stage(
            id=id,
            name=name,
            scope=scope,
            version=version,
            run=run,
            parameters=tuple(parameters),
            writes=_written(hints["return"], name),
            prefers=prefers,
            left_out=left_out,
        )

    return declare


def _refuse_uncallable(parameter: inspect.Parameter, where: str) -> None:
    """Refuse a parameter that :func:`arguments` cannot fill as declared."""
    by_name = (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    if parameter.kind not in by_name:
        msg = f"{where} cannot be passed by name"
        raise TypeError(msg)
    if parameter.default is not parameter.empty:
        msg = f"{where} has a default. Allow None when the output may be missing"
        raise TypeError(msg)


def _read(hint: object, where: str) -> Read | None:
    """Return the read an annotation stands for, or None for the run."""
    hint, outer = _without_marks(hint)
    optional = False
    if get_origin(hint) in (Union, types.UnionType):
        members = [each for each in get_args(hint) if each is not type(None)]
        if len(members) > 1:
            msg = f"{where} names several types. Give each its own parameter"
            raise TypeError(msg)
        optional = True
        hint = members[0]
    hint, inner = _without_marks(hint)
    source = outer or inner
    if hint is not PageRun:
        return Read(_output(hint, where), optional, source)
    if optional or source:
        msg = f"{where} is the run, which every stage gets. Annotate it PageRun alone"
        raise TypeError(msg)
    return None


def _without_marks(hint: object) -> tuple[object, Stage | None]:
    """Return an annotation without ``Annotated``, and the stage it named."""
    if get_origin(hint) is not Annotated:
        return hint, None
    hint, *marks = get_args(hint)
    return hint, next((mark.stage for mark in marks if isinstance(mark, From)), None)


def _written(hint: object, name: str) -> tuple[type[StageOutput], ...]:
    """Return the outputs a return annotation names."""
    if hint is type(None):
        return ()
    named = get_args(hint) if get_origin(hint) is tuple else (hint,)
    outputs = tuple(_output(each, f"{name}: the return") for each in named)
    twice = [output for output in outputs if outputs.count(output) > 1]
    if twice:
        msg = f"{name}: the return has {twice[0].__name__} twice"
        raise TypeError(msg)
    return outputs


def _output(hint: object, where: str) -> type[StageOutput]:
    kinds = (Pixels, Transformation, Measurement)
    if not (isinstance(hint, type) and issubclass(hint, kinds)):
        msg = f"{where} is annotated {hint}, which is neither an output nor the run"
        raise TypeError(msg)
    if not isinstance(getattr(hint, "label", None), str):
        msg = f"{where} is annotated {hint.__name__}, which has no label"
        raise TypeError(msg)
    return hint


def arguments(
    declared: Stage,
    run: PageRun,
    scan: Scan,
    above: Mapping[str, Sequence[StageOutput]],
) -> dict[str, object]:
    """Return the keyword arguments a stage's function is called with.

    A parameter gets the value of the nearest stage above that returned its
    type, or of the stage it names. A parameter that reads the scan gets
    ``scan`` unless a stage above replaced the pixels.

    Args:
        declared (Stage): The stage about to run.
        run (PageRun): What the parameter annotated :class:`PageRun` gets.
        scan (Scan): The handle to the scan's pixels.
        above (Mapping[str, Sequence[StageOutput]]): What each stage that ran
            returned, by stage id, in the order they ran.

    Raises:
        LookupError: If a parameter that does not allow None has no value.
    """
    found: dict[str, object] = {}
    for name, read in declared.parameters:
        if read is None:
            found[name] = run
            continue
        if read.source is None:
            offered = [value for values in above.values() for value in values]
        else:
            offered = list(above.get(read.source.id, ()))
        matching = [value for value in offered if isinstance(value, read.output)]
        if matching:
            found[name] = matching[-1]
        elif _provided(read) and isinstance(scan, read.output):
            found[name] = scan
        elif read.optional:
            found[name] = None
        else:
            msg = f"{declared.name} has no value for {name}"
            raise LookupError(msg)
    return found


@dataclass(frozen=True)
class Plan:
    """What there is to say about one stage list, or about a change to it."""

    findings: tuple[Finding, ...] = ()
    """Everything there is to say; empty when the list runs as well as it can."""

    @property
    def refusals(self) -> tuple[Finding, ...]:
        """Why the list cannot run; empty when it can."""
        return self._with(Effect.REFUSED)

    @property
    def warnings(self) -> tuple[Finding, ...]:
        """What works in this order but gives a worse result."""
        return self._with(Effect.WORSE)

    @property
    def notes(self) -> tuple[Finding, ...]:
        """What a user may not expect of this order, though the result is as good."""
        return self._with(Effect.NOTE)

    @property
    def losses(self) -> tuple[Finding, ...]:
        """What the pages lose with the stages that a change takes out."""
        return self._with(Effect.LOST)

    def _with(self, effect: Effect) -> tuple[Finding, ...]:
        return tuple(each for each in self.findings if each.effect is effect)


def plan(order: Sequence[Stage], turned_scans: Sequence[ImageId] = ()) -> Plan:
    """Check a proposed stage list.

    A stage that sits too high gets one refusal, which names the furthest stage
    it has to pass, so that one move mends it. That move can bring up another
    refusal, between stages that were in a good order before it.

    Args:
        order (Sequence[Stage]): The stages, first to last.
        turned_scans (Sequence[ImageId]): The scans of the project with a turn or a
            trim stored. Every stored coordinate is in the turned scan's pixels, so
            such a project cannot lose Fix Orientation, which applies them.

    Returns:
        Plan: The refusals and the warnings.
    """
    if not order:
        return Plan((Finding(Rule.EMPTY_LIST),))
    findings = [*_repeats(order), *_unmet_reads(order)]
    for index, stage in enumerate(order):
        below = order[index + 1 :]
        too_high = _must_pass(stage, order[:index], below)
        if too_high:
            # ``max`` keeps the first of equals, so the first rule gives the reason.
            _, finding = max(too_high, key=lambda found: below.index(found[0]))
            findings.append(finding)
    if turned_scans and all(stage.id != _FIX_ORIENTATION.id for stage in order):
        findings.append(
            Finding(
                Rule.SCANS_STAY_TURNED, (_FIX_ORIENTATION,), scans=tuple(turned_scans)
            )
        )
    return Plan((*findings, *_broken_preferences(order), *_runs_later(order)))


def _repeats(order: Sequence[Stage]) -> list[Finding]:
    ids = [stage.id for stage in order]
    repeated = {stage.id: stage for stage in order if ids.count(stage.id) > 1}
    return [Finding(Rule.LISTED_TWICE, (stage.named,)) for stage in repeated.values()]


def _unmet_reads(order: Sequence[Stage]) -> list[Finding]:
    """Refuse a read that no place in the list could satisfy.

    A stage never satisfies its own read. One that reads an output and offers
    it again, changed, takes it from another stage.
    """
    found = []
    for index, stage in enumerate(order):
        others = [*order[:index], *order[index + 1 :]]
        for read in stage.reads:
            source = read.source
            named = [other for other in others if source and other.id == source.id]
            rule, about = None, (stage.named,)
            if source and source.id == stage.id:
                rule = Rule.READS_FROM_ITSELF
            elif source and not named:
                if not read.optional:
                    rule, about = Rule.SOURCE_NOT_LISTED, (stage.named, source.named)
            elif named and not _offering(named, read):
                rule, about = Rule.SOURCE_LACKS_OUTPUT, (stage.named, named[0].named)
            elif not (read.optional or _provided(read) or _offering(others, read)):
                rule = Rule.NOTHING_WRITES_INPUT
            if rule is not None:
                found.append(Finding(rule, about, detail=read.output.label))
    return found


def _must_pass(
    stage: Stage, above: Sequence[Stage], below: Sequence[Stage]
) -> list[tuple[Stage, Finding]]:
    """Return why a stage cannot sit above stages that are below it now.

    Args:
        stage (Stage): The stage that may be too high.
        above (Sequence[Stage]): The stages listed above it.
        below (Sequence[Stage]): The stages listed below it.

    Returns:
        list[tuple[Stage, Finding]]: A stage to pass and why, rule by rule.
    """
    scopes = list(Scope)
    found = [
        (Rule.PAGE_ABOVE_SCAN, other, "")
        for other in below
        if stage.scope is not None
        and other.scope is not None
        and scopes.index(other.scope) < scopes.index(stage.scope)
    ]
    for read in stage.reads:
        makers = _offering(below, read)
        if makers and not _offering(above, read):
            found.append((Rule.READS_FROM_BELOW, makers[0], read.output.label))
    for other in below:
        if _offers(stage, OutputPage) and (
            _offers(other, Transformation) or _offers(other, Scan)
        ):
            found.append((Rule.CHANGES_WRITTEN_PAGE, other, ""))
        # Every stage that places the page runs before any page is rendered,
        # on a shrunk gray scan. Margins is one of them, because the size the
        # pages share has to be known by then.
        if _offers(stage, Scan) and _offers(other, Transformation):
            found.append((Rule.CHANGES_SCAN_TOO_EARLY, other, ""))
    return [
        (other, Finding(rule, (stage.named, other.named), detail))
        for rule, other, detail in found
    ]


def _offers(stage: Stage, output: type[StageOutput]) -> bool:
    """Tell whether a stage writes an output or a subclass of it."""
    return any(issubclass(written, output) for written in stage.writes)


def _provided(read: Read) -> bool:
    """Tell whether the host can satisfy a read without any stage."""
    return read.output.provided and read.source is None


def _offering(stages: Sequence[Stage], read: Read) -> list[Stage]:
    """Return the stages a read can be satisfied by, in their order."""
    if _provided(read):
        return []
    return [
        stage
        for stage in stages
        if (read.source is None or read.source.id == stage.id)
        and _offers(stage, read.output)
    ]


def in_run_order(stage_list: Sequence[Stage]) -> list[Stage]:
    """Return the stages of a list in the order they run.

    A stage that writes a :class:`Sheet`, listed above one that writes a
    :class:`Skew`, runs just after it, because the sheet is laid out in the view the
    straightened page gives.

    Args:
        stage_list (Sequence[Stage]): The stages, first to last. They need not be
            ones the pipeline can run.
    """
    order = list(stage_list)
    # Each goes right below its stage, so the last one first keeps them in order.
    for stage, other in reversed(_overtaken(stage_list)):
        order.remove(stage)
        order.insert(order.index(other) + 1, stage)
    return order


def _overtaken(order: Sequence[Stage]) -> list[tuple[Stage, Stage]]:
    """Return each stage that runs later than listed, with the one it runs after."""
    pairs = []
    for index, stage in enumerate(order):
        turning = [other for other in order[index + 1 :] if _offers(other, Skew)]
        if turning and _offers(stage, Sheet):
            pairs.append((stage, turning[-1]))
    return pairs


def _runs_later(order: Sequence[Stage]) -> list[Finding]:
    return [
        Finding(Rule.RUNS_LATER, (stage.named, other.named))
        for stage, other in _overtaken(order)
    ]


def dependents(order: Sequence[Stage], given: Collection[str]) -> dict[str, Stage]:
    """Return the stages that use what given stages write.

    A stage uses the nearest value above of each type it reads, and every
    :class:`Transformation` above, because those place the page it works on. A stage
    of which :func:`outputs_named` does not know what it writes counts as used by
    every stage after it. One that uses a dependent stage is dependent too.

    Args:
        order (Sequence[Stage]): The stages in the order they run.
        given (Collection[str]): Ids of the stages to start from.

    Returns:
        dict[str, Stage]: By the id of each dependent stage, the first given one it
            depends on. The given stages are not among the ids.
    """
    origins = {stage.id: stage for stage in order if stage.id in given}
    for index, stage in enumerate(order):
        if stage.id in given:
            continue
        used = _used_by(stage, order[:index])
        origin = next((origins[each.id] for each in used if each.id in origins), None)
        if origin is not None:
            origins[stage.id] = origin
    return {id_: origin for id_, origin in origins.items() if id_ not in given}


def _used_by(stage: Stage, above: Sequence[Stage]) -> list[Stage]:
    """Return the stages above whose outputs reach a stage, in their order."""
    nearest = []
    for read in stage.reads:
        makers = [maker for maker in above if _may_offer(maker, read)]
        nearest += makers[-1:]
    return [
        maker
        for maker in above
        if _offers(maker, Transformation)
        or StageOutput in maker.writes
        or maker in nearest
    ]


def _may_offer(maker: Stage, read: Read) -> bool:
    """Tell whether a stage writes what is read, as far as its types say.

    A type from :func:`outputs_named` can stand for any that derives from it.
    """
    wanted = read.output
    return (read.source is None or read.source.id == maker.id) and any(
        issubclass(written, wanted) or written is _host_type(wanted)
        for written in maker.writes
    )


def _broken_preferences(order: Sequence[Stage]) -> list[Finding]:
    found = []
    for index, stage in enumerate(order):
        for preferred in stage.prefers:
            below = [s for s in order[index + 1 :] if s.id == preferred.stage.id]
            if below:
                about = (stage.named, below[0].named)
                found.append(Finding(Rule.BETTER_BELOW, about, preferred.reason))
    return found
