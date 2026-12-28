"""Stored parameters of one image in the Fix Orientation stage."""

from pydantic import BaseModel

from scantailor.core.models import OrthogonalDegrees
from scantailor.filters.fix_orientation.image_trim import ImageTrim


class Params(BaseModel):
    """What a project file holds for an image; None is left out of the file.

    Attributes:
        degrees (int | None): Clockwise rotation, when one was set.
        trim (ImageTrim | None): The trim, when one is enabled.
    """

    degrees: OrthogonalDegrees | None = None
    trim: ImageTrim | None = None
