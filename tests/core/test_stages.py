"""A stage's signature is its declaration, and a stage list is checked from it."""

from dataclasses import replace
from itertools import permutations
from pathlib import Path
from typing import Annotated

import pytest

from scantailor.core import pipeline, stages
from scantailor.core.models import ImageId
from scantailor.core.stage_findings import Finding, Rule, in_words


class Words(stages.Measurement):
    """The words on a page."""

    label = "the words"


class TightBox(stages.ContentArea):
    """A content box that hugs the text."""


class Film(stages.Pixels):
    """The scan as a negative."""

    label = "the film"


class Loose(stages.StageOutput):
    """An output that is of no kind the host knows."""

    label = "the loose end"


def _page_stage(name: str):
    """Declare a page stage that is not built in, with its lower-case name as its id."""
    return stages.stage(id=name.lower(), name=name, scope=stages.Scope.PAGE)


@_page_stage("Denoise")
def denoise(scan: stages.Scan) -> stages.Scan:
    return scan


@_page_stage("OCR")
def ocr() -> Words:
    return Words()


@_page_stage("Index")
def index(words: Words) -> None:
    pass


@_page_stage("Finder")
def finder(scan: stages.Scan) -> tuple[Words, TightBox]:
    raise NotImplementedError


TURNED = tuple(ImageId(file_path=Path(f"{name}.png")) for name in "ab")
SKEW = stages.Skew(rotation_deg=1.0, oblique_deg=0.0)
BUILT_IN = pipeline.DEFAULT_STAGES
FIX_ORIENTATION, SPLIT_PAGES, DESKEW, SELECT_CONTENT, MARGINS, OUTPUT = BUILT_IN


def _moved(stage: stages.Stage, above: stages.Stage) -> list[stages.Stage]:
    """The default list with one stage moved to just above another."""
    order = [listed for listed in BUILT_IN if listed != stage]
    order.insert(order.index(above), stage)
    return order


def _without(stage: stages.Stage) -> list[stages.Stage]:
    return [listed for listed in BUILT_IN if listed != stage]


def _told(findings: tuple[Finding, ...]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return each finding in words, with the ids of its stages."""
    return tuple(
        (in_words(each), tuple(stage.id for stage in each.stages)) for each in findings
    )


def test_the_default_list_runs_without_a_warning():
    checked = stages.plan(BUILT_IN)

    assert checked.refusals == ()
    assert checked.warnings == ()


def test_a_stage_listed_twice_is_refused():
    twice = [*BUILT_IN[:3], DESKEW, *BUILT_IN[3:]]

    assert _told(stages.plan(twice).refusals) == (
        ("Deskew is in the list twice.", (DESKEW.id,)),
    )


def test_a_page_stage_above_a_scan_stage_is_refused():
    assert _told(stages.plan(_moved(DESKEW, above=SPLIT_PAGES)).refusals) == (
        (
            "Deskew works on a page, and Split Pages below it works on a scan. "
            "Move Deskew below Split Pages.",
            (DESKEW.id, SPLIT_PAGES.id),
        ),
    )


def test_a_stage_above_the_one_that_makes_what_it_reads_is_refused():
    assert _told(stages.plan(_moved(MARGINS, above=SELECT_CONTENT)).refusals) == (
        (
            "Margins needs the content box from Select Content, which is further "
            "down. Move Margins below Select Content.",
            (MARGINS.id, SELECT_CONTENT.id),
        ),
    )


def test_a_read_that_no_stage_makes_is_refused_unless_it_is_optional():
    assert stages.plan(_without(SELECT_CONTENT)).refusals == ()
    assert _told(stages.plan([*BUILT_IN, index]).refusals) == (
        ("Index needs the words, which no stage in the list provides.", ("index",)),
    )


def test_a_read_from_a_named_stage_that_is_not_listed_is_refused():
    @_page_stage("Ink")
    def ink(box: Annotated[stages.ContentArea, stages.From(SELECT_CONTENT)]) -> None:
        pass

    assert stages.plan([*BUILT_IN, ink]).refusals == ()
    assert _told(stages.plan([*_without(SELECT_CONTENT), ink]).refusals) == (
        (
            "Ink needs the content box from Select Content, which is not in the list.",
            ("ink", SELECT_CONTENT.id),
        ),
    )


def test_a_read_of_an_output_the_named_stage_does_not_offer_is_refused():
    @_page_stage("Ink")
    def ink(scan: Annotated[stages.Scan, stages.From(DESKEW)]) -> None:
        pass

    assert _told(stages.plan([*BUILT_IN, ink]).refusals) == (
        (
            "Ink asks Deskew for the scan, which Deskew does not offer.",
            ("ink", DESKEW.id),
        ),
    )


def test_a_special_kind_of_scan_needs_the_stage_that_writes_it():
    class SharpScan(stages.Scan):
        """The scan with sharper letters."""

        label = "the sharp scan"

    @_page_stage("Sharpen")
    def sharpen(scan: stages.Scan) -> SharpScan:
        return SharpScan()

    @_page_stage("Ink")
    def ink(scan: SharpScan) -> None:
        pass

    assert stages.plan([sharpen, ink]).refusals == ()
    assert _told(stages.plan([ink, sharpen]).refusals) == (
        (
            "Ink needs the sharp scan from Sharpen, which is further down. "
            "Move Ink below Sharpen.",
            ("ink", "sharpen"),
        ),
    )
    assert _told(stages.plan([ink]).refusals) == (
        ("Ink needs the sharp scan, which no stage in the list provides.", ("ink",)),
    )


def test_a_reader_above_the_stage_it_names_is_told_to_move_below_it():
    @_page_stage("Ink")
    def ink(scan: Annotated[stages.Scan, stages.From(denoise)]) -> None:
        pass

    order = [*BUILT_IN[:-1], ink, denoise, OUTPUT]
    assert _told(stages.plan(order).refusals) == (
        (
            "Ink needs the scan from Denoise, which is further down. "
            "Move Ink below Denoise.",
            ("ink", denoise.id),
        ),
    )


def test_a_measurement_below_output_is_no_change_of_the_page():
    @_page_stage("Checker")
    def checker(page: stages.OutputPage) -> Words:
        return Words()

    assert stages.plan([*BUILT_IN, checker]).refusals == ()


def test_a_stage_does_not_satisfy_its_own_read():
    @_page_stage("Fixer")
    def fixer(words: Words) -> Words:
        return words

    assert stages.plan([*BUILT_IN, ocr, fixer]).refusals == ()
    assert _told(stages.plan([*BUILT_IN, fixer]).refusals) == (
        ("Fixer needs the words, which no stage in the list provides.", ("fixer",)),
    )


def test_a_stage_that_writes_a_subclass_satisfies_a_reader_of_the_base():
    head = (FIX_ORIENTATION, SPLIT_PAGES, DESKEW)

    assert finder.writes == (Words, TightBox)
    assert stages.plan([*head, finder, MARGINS, OUTPUT]).refusals == ()
    assert stages.plan([*head, SELECT_CONTENT, finder, MARGINS, OUTPUT]).refusals == ()
    assert _told(stages.plan([*head, MARGINS, finder, OUTPUT]).refusals) == (
        (
            "Margins needs the content box from Finder, which is further down. "
            "Move Margins below Finder.",
            (MARGINS.id, "finder"),
        ),
    )


def _untyped(skew) -> None:
    pass


def _reads_a_number(skew: int) -> None:
    pass


def _returns_nothing_declared(skew: stages.Skew):
    pass


def _writes_one_output_twice() -> tuple[stages.Skew, stages.Skew]:
    return SKEW, SKEW


def _reads_an_output_without_a_label(found: stages.Measurement) -> None:
    pass


def _returns_no_kind_of_output() -> Loose:
    return Loose()


def _takes_any_number(*skew: stages.Skew) -> None:
    pass


def _takes_it_by_position(skew: stages.Skew, /) -> None:
    pass


def _has_a_default(skew: stages.Skew | None = None) -> None:
    pass


def _reads_two_outputs_in_one(found: stages.Skew | Words) -> None:
    pass


def _may_have_no_run(run: stages.PageRun | None) -> None:
    pass


@pytest.mark.parametrize(
    ("function", "message"),
    [
        (_takes_any_number, "Ink: the parameter skew cannot be passed by name"),
        (_takes_it_by_position, "Ink: the parameter skew cannot be passed by name"),
        (_has_a_default, "Ink: the parameter skew has a default"),
        (_reads_two_outputs_in_one, "Ink: the parameter found names several types"),
        (_may_have_no_run, "Ink: the parameter run is the run"),
        (_untyped, "Ink: the parameter skew has no annotation"),
        (_reads_a_number, "Ink: the parameter skew is annotated <class 'int'>"),
        (_returns_nothing_declared, "Ink: the function has no return annotation"),
        (_writes_one_output_twice, "Ink: the return has Skew twice"),
        (_reads_an_output_without_a_label, "Measurement, which has no label"),
        (_returns_no_kind_of_output, "Loose'>, which is neither an output nor the run"),
    ],
)
def test_a_mistake_in_a_signature_fails_when_the_stage_is_declared(function, message):
    with pytest.raises(TypeError, match=message):
        _page_stage("Ink")(function)


def test_a_named_stage_may_be_marked_inside_or_around_an_optional_read():
    @_page_stage("Ink")
    def around(skew: Annotated[stages.Skew | None, stages.From(DESKEW)]) -> None:
        pass

    @_page_stage("Ink")
    def inside(skew: Annotated[stages.Skew, stages.From(DESKEW)] | None) -> None:
        pass

    expected = (stages.Read(stages.Skew, optional=True, source=DESKEW),)
    assert around.reads == inside.reads == expected


def test_parameters_are_recognised_by_type_whatever_their_name_and_order():
    @_page_stage("Ink")
    def one(
        run: stages.PageRun, skew: stages.Skew, box: stages.ContentArea | None
    ) -> None:
        pass

    @_page_stage("Ink")
    def other(
        b: stages.ContentArea | None, context: stages.PageRun, a: stages.Skew
    ) -> None:
        pass

    run, scan = object(), stages.Scan()

    assert set(other.reads) == set(one.reads)
    assert stages.arguments(other, run, scan, {"st-deskew": (SKEW,)}) == {
        "b": None,
        "context": run,
        "a": SKEW,
    }


def test_a_value_comes_from_the_nearest_stage_above_or_from_the_named_one():
    @_page_stage("Nearest")
    def nearest(skew: stages.Skew, scan: stages.Scan) -> None:
        pass

    @_page_stage("Named")
    def named(skew: Annotated[stages.Skew, stages.From(DESKEW)]) -> None:
        pass

    later = stages.Skew(rotation_deg=2.0, oblique_deg=0.0)
    scan = stages.Scan()
    above = {DESKEW.id: (SKEW,), "straightener": (later,)}

    assert stages.arguments(nearest, object(), scan, above) == {
        "skew": later,
        "scan": scan,
    }
    assert stages.arguments(named, object(), scan, above) == {"skew": SKEW}
    with pytest.raises(LookupError, match="Nearest has no value for skew"):
        stages.arguments(nearest, object(), scan, {})


def test_the_dependents_of_a_stage_use_its_output_directly_or_through_another():
    @_page_stage("Boxer")
    def boxer(words: Words) -> TightBox:
        raise NotImplementedError

    order = [FIX_ORIENTATION, ocr, denoise, boxer, OUTPUT]

    assert stages.dependents(order, {ocr.id}) == {boxer.id: ocr, OUTPUT.id: ocr}
    assert stages.dependents(order, {denoise.id}) == {OUTPUT.id: denoise}
    every_later_one = {stage.id for stage in order[1:]}
    assert set(stages.dependents(order, {FIX_ORIENTATION.id})) == every_later_one
    assert stages.dependents([ocr, finder, index], {ocr.id}) == {}


def test_a_reader_that_names_its_stage_depends_on_no_nearer_one():
    @_page_stage("Reader")
    def reader(words: Annotated[Words, stages.From(ocr)]) -> None:
        pass

    order = [ocr, finder, reader]

    assert stages.dependents(order, {ocr.id}) == {reader.id: ocr}
    assert stages.dependents(order, {finder.id}) == {}


def test_a_reader_of_a_plugin_type_may_depend_on_what_a_file_calls_a_measurement():
    stored = stages.stored_names(finder.writes)
    assert stored == ("measurement", "measurement/content_area")
    missing = replace(finder, writes=stages.outputs_named(stored))

    assert stages.dependents([missing, index, MARGINS], {finder.id}) == {
        index.id: missing,
        MARGINS.id: missing,
    }


def test_unknown_pixels_may_be_what_a_plugin_reads_but_are_not_the_scan():
    @_page_stage("Film reader")
    def film_reader(film: Film) -> None:
        pass

    missing = replace(denoise, writes=stages.outputs_named(["pixels/negative"]))
    order = [missing, film_reader, finder]

    assert stages.dependents(order, {missing.id}) == {film_reader.id: missing}


def test_output_above_a_stage_that_shapes_the_page_is_refused():
    assert _told(stages.plan([*_without(DESKEW), DESKEW]).refusals) == (
        (
            "Deskew changes the page, and Output above it has already written "
            "the page. Move Output below Deskew.",
            (OUTPUT.id, DESKEW.id),
        ),
    )


def test_a_stage_far_too_high_gets_one_refusal_that_names_the_last_stage_to_pass():
    refusals = stages.plan(_moved(OUTPUT, above=FIX_ORIENTATION)).refusals

    assert _told(refusals) == (
        (
            "Output needs the margins from Margins, which is further down. "
            "Move Output below Margins.",
            (OUTPUT.id, MARGINS.id),
        ),
    )


def test_a_pixel_stage_above_a_stage_that_places_the_page_is_refused():
    assert stages.plan(_moved(denoise, above=OUTPUT)).refusals == ()
    assert _told(stages.plan(_moved(denoise, above=DESKEW)).refusals) == (
        (
            "Denoise changes the scan, and Margins below it still sets up the "
            "page. Move Denoise below Margins.",
            ("denoise", MARGINS.id),
        ),
    )


def test_fix_orientation_cannot_be_dropped_while_a_scan_is_turned_or_trimmed():
    dropped = _without(FIX_ORIENTATION)

    assert stages.plan(dropped).refusals == ()
    assert stages.plan(BUILT_IN, turned_scans=TURNED).refusals == ()
    refusals = stages.plan(dropped, turned_scans=TURNED).refusals
    assert _told(refusals) == (
        (
            "Rotated or trimmed scans: 2. Reset the rotation and the trim of each "
            "before removing Fix Orientation.",
            (FIX_ORIENTATION.id,),
        ),
    )
    assert refusals[0].scans == TURNED


def test_another_stage_that_turns_does_not_stand_in_for_fix_orientation():
    @_page_stage("Turner")
    def turner() -> stages.Turn:
        return stages.Turn(degrees=90)

    order = [turner, DESKEW, SELECT_CONTENT, MARGINS, OUTPUT]

    assert stages.plan(order).refusals == ()
    (refusal,) = stages.plan(order, turned_scans=TURNED).refusals
    assert (refusal.rule, refusal.stages) == (
        Rule.SCANS_STAY_TURNED,
        (FIX_ORIENTATION.named,),
    )


def test_select_content_above_deskew_runs_with_a_warning():
    checked = stages.plan(_moved(SELECT_CONTENT, above=DESKEW))

    assert checked.refusals == ()
    assert _told(checked.warnings) == (
        (
            "Select Content is above Deskew. The content box comes out looser "
            "when the page is not straight yet.",
            (SELECT_CONTENT.id, DESKEW.id),
        ),
    )


def test_a_sheet_above_the_stage_that_straightens_the_page_is_said_to_run_after_it():
    order = [*BUILT_IN[:2], SELECT_CONTENT, MARGINS, DESKEW, OUTPUT]

    assert _told(stages.plan(order).notes) == (
        ("Margins runs after Deskew.", (MARGINS.id, DESKEW.id)),
    )
    assert stages.in_run_order(order) == _moved(SELECT_CONTENT, above=DESKEW)


def test_stages_that_run_after_the_same_one_keep_their_order():
    finder = stages.Stage(
        id="st-finder",
        name="Finder",
        scope=stages.Scope.PAGE,
        run=lambda run: None,
        writes=(stages.Sheet, stages.ContentArea),
    )

    order = stages.in_run_order([finder, MARGINS, DESKEW, OUTPUT])

    assert order == [DESKEW, finder, MARGINS, OUTPUT]


def test_a_dropped_deskew_is_no_warning_for_select_content():
    assert stages.plan(_without(DESKEW)).warnings == ()


def test_only_orders_that_can_run_are_accepted():
    accepted = {
        tuple(stage.name for stage in order[2:5])
        for order in permutations(BUILT_IN)
        if not stages.plan(order).refusals
    }

    assert accepted == {
        ("Deskew", "Select Content", "Margins"),
        ("Select Content", "Deskew", "Margins"),
        ("Select Content", "Margins", "Deskew"),
    }
