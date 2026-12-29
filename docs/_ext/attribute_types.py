"""Sphinx extension that finishes the types autodoc writes beside attributes.

``autodoc_typehints = "description"`` puts each annotation beside its attribute, but
also adds type fields to functions, whose docstrings already name their types. The
extension drops those fields, and links the numpy types that a class reference misses.
"""

from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.environment import BuildEnvironment

_BEFORE = 400
"""Priority of a handler that runs before Sphinx's own, whose default is 500."""

_AFTER = 600
"""Priority of a handler that runs after the one in which autodoc adds its fields."""

_NDARRAY = "numpy._typing._array_like.NDArray"


def _field_lists(content: addnodes.desc_content) -> list[nodes.field_list]:
    """List the field lists that belong to an object itself, not to its members.

    Args:
        content (addnodes.desc_content): The object's description.

    Returns:
        list[nodes.field_list]: Its field lists.
    """
    return [node for node in content if isinstance(node, nodes.field_list)]


def _mark_written_fields(
    _app: Sphinx, _domain: str, _object_type: str, content: addnodes.desc_content
) -> None:
    """Mark the fields that come from the docstring.

    Args:
        _app (Sphinx): The running application.
        _domain (str): Domain of the described object.
        _object_type (str): Kind of the described object.
        content (addnodes.desc_content): Its description, changed in place.
    """
    for fields in _field_lists(content):
        for field in fields:
            field["written"] = True


def _drop_added_fields(
    _app: Sphinx, _domain: str, _object_type: str, content: addnodes.desc_content
) -> None:
    """Remove the fields without a mark, and the lists this empties.

    Args:
        _app (Sphinx): The running application.
        _domain (str): Domain of the described object.
        _object_type (str): Kind of the described object.
        content (addnodes.desc_content): Its description, changed in place.
    """
    for fields in _field_lists(content):
        for field in [field for field in fields if "written" not in field]:
            fields.remove(field)
        if not fields.children:
            content.remove(fields)


def _widen_numpy_reference(
    _app: Sphinx,
    _env: BuildEnvironment,
    node: addnodes.pending_xref,
    _text: nodes.TextElement,
) -> None:
    """Let intersphinx find a numpy type that numpy does not list as a class.

    Its inventory has the scalar types as attributes, and ``NDArray`` as data under its
    public name.

    Args:
        _app (Sphinx): The running application.
        _env (BuildEnvironment): The build environment.
        node (addnodes.pending_xref): The unresolved reference, changed in place.
        _text (nodes.TextElement): Its text.
    """
    if node.get("reftype") == "class" and node["reftarget"].startswith("numpy."):
        node["reftype"] = "obj"
        if node["reftarget"] == _NDARRAY:
            node["reftarget"] = "numpy.typing.NDArray"


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the event handlers.

    Args:
        app (Sphinx): The running application.

    Returns:
        dict[str, bool]: Extension metadata.
    """
    app.connect("object-description-transform", _mark_written_fields, _BEFORE)
    app.connect("object-description-transform", _drop_added_fields, _AFTER)
    app.connect("missing-reference", _widen_numpy_reference, _BEFORE)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
