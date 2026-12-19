"""JSON Patch (RFC 6902)."""


class PatchError(Exception):
    pass


def apply_patch(doc, patch):
    raise NotImplementedError
