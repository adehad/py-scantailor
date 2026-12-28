"""A page whose manual deskew angles have detected ones kept beneath them."""

from scantailor.core.models import PageId
from scantailor.core.stage_sequence import StageSequence
from scantailor.filters.deskew.dependencies import Dependencies
from scantailor.filters.deskew.params import DetectedOblique, DetectedRotation


def keep_detections(stages: StageSequence, page: PageId) -> None:
    """Keep a detected rotation and oblique angle under the page's own angles.

    Args:
        stages (StageSequence): Stages whose Deskew settings change.
        page (PageId): The page.
    """
    found = Dependencies(page_outline=((0.0, 0.0), (9.0, 0.0), (9.0, 9.0)))
    deskew = stages.deskew_filter
    deskew.set_params(
        page,
        deskew.get_params(page).model_copy(
            update={
                "detected_rotation": DetectedRotation(
                    angle_deg=1.5, dependencies=found
                ),
                "detected_oblique": DetectedOblique(
                    angle_deg=0.5, rotation_deg=1.5, dependencies=found
                ),
            }
        ),
    )
