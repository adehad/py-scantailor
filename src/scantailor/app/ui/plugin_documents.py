"""What the user is told about the files a plugin wrote for the whole book."""

from PySide6.QtCore import QCoreApplication

from scantailor.core.plugins.document import DocumentResult


def describe_document(plugin: str, document: DocumentResult | None) -> list[str]:
    """Say which files were written, and which of the user's were kept.

    Args:
        plugin (str): The plugin's name.
        document (DocumentResult | None): What became of its files, or None when it
            had none to write.

    Returns:
        list[str]: A sentence each.
    """
    if document is None:
        return []
    if document.error:
        text = QCoreApplication.translate(
            "PluginDocuments", "{plugin}: could not write its files ({error})"
        )
        return [text.format(plugin=plugin, error=document.error)]
    texts = []
    beside = set(document.kept.values())
    if written := [str(file) for file in document.written if file not in beside]:
        text = QCoreApplication.translate("PluginDocuments", "{plugin}: wrote {files}")
        texts.append(text.format(plugin=plugin, files=", ".join(written)))
    for kept, file in document.kept.items():
        text = QCoreApplication.translate(
            "PluginDocuments",
            "{plugin}: kept your changes in {kept}, the new file is {file}",
        )
        texts.append(text.format(plugin=plugin, kept=kept, file=file))
    return texts
