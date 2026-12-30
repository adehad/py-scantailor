Shared data types
=================

Types that several stages and the project file share.

Page and image identifiers
--------------------------

.. automodule:: scantailor.core.models

Transformations
---------------

.. automodule:: scantailor.core.transformation

Zones
-----

.. automodule:: scantailor.core.zones

Application settings
--------------------

.. automodule:: scantailor.core.settings

Portable mode
-------------

.. automodule:: scantailor.core.portable

Filter stages
-------------

.. automodule:: scantailor.core.stage_sequence

Stage lists
-----------

A stage is a function, and its signature says what it reads and what it
writes. The example links a stage that writes an output to a stage that reads
it. Only the built-in stages can run in a project. Any stage can be declared
and checked with :func:`~scantailor.core.stages.plan`.

.. code-block:: python

    from typing import Annotated

    from scantailor.core import pipeline
    from scantailor.core.stages import (
        ContentArea, From, Measurement, PageRun, Scope, Skew, stage,
    )


    class Words(Measurement):                                  # (1)
        """The words on a page."""

        label = "the words"
        lines: tuple[str, ...]


    @stage(id="reader", name="Reader", scope=Scope.PAGE)       # (2)
    def read_words(skew: Skew) -> Words:                       # (3)
        return Words(lines=(f"turned by {skew.rotation_deg}",))


    @stage(id="index", name="Index", scope=Scope.PAGE)
    def index_words(
        area: Annotated[                                       # (4)
            ContentArea | None, From(pipeline.select_content)
        ],
        run: PageRun,                                          # (5)
        found: Words,                                          # (6)
    ) -> None:                                                 # (7)
        run.metadata["lines"] = len(found.lines)

1. An output is a class. Its base says what it is to the host, its docstring
   says what it holds, ``label`` is what a message calls it, and its fields are
   the value.
2. :func:`~scantailor.core.stages.stage` turns the function into a
   :class:`~scantailor.core.stages.Stage`.
3. ``read_words`` reads a :class:`~scantailor.core.stages.Skew`, so a stage
   above it has to write one, and it writes ``Words``.
4. ``ContentArea | None`` may be missing, and
   :class:`~scantailor.core.stages.From` takes it from Select Content alone.
5. A parameter annotated :class:`~scantailor.core.stages.PageRun` gets the run:
   the page, the settings and the options.
6. ``found`` gets the ``Words`` of the nearest stage above that writes them,
   which is what links ``index_words`` to ``read_words``. A parameter is
   recognised by its type alone, so its name and its place are free.
7. ``None`` means the stage writes no output.

``plan`` follows the links. It accepts the default list with both stages at the
end, and says what is missing without ``read_words``:

.. code-block:: python

    from scantailor.core.stage_findings import in_words
    from scantailor.core.stages import plan

    plan([*pipeline.DEFAULT_STAGES, read_words, index_words]).refusals
    # ()

    in_words(*plan([*pipeline.DEFAULT_STAGES, index_words]).refusals)
    # "Index needs the words, which no stage in the list provides."

.. automodule:: scantailor.core.stages

.. automodule:: scantailor.core.stage_findings

Dewarp specification
--------------------

.. automodule:: scantailor.core.dewarp_spec
