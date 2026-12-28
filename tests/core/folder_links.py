"""Links to folders, for tests of code that must see through them."""

import sys
from pathlib import Path


def link_folder(link: Path, target: Path) -> None:
    """Make a link to a folder that needs no special rights.

    Args:
        link (pathlib.Path): Where to make it.
        target (pathlib.Path): The folder it leads to.
    """
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)
