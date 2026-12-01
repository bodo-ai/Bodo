"""Cloudpickle wrapper that preserves code object filenames for caching.

Cloudpickle >= 3.1.3 normalizes co_filename during serialization
(https://github.com/cloudpipe/cloudpickle/pull/560), which breaks function caching in
Bodo's spawn mode.
"""

import io
import types

import cloudpickle
from cloudpickle import loads as loads

_original_code_reduce = cloudpickle.CloudPickler.dispatch_table[types.CodeType]


def _restore_code(constructor, args, filename):
    """Reconstruct a code object with its original filename."""
    return constructor(*args).replace(co_filename=filename)


def _bodo_code_reduce(obj):
    """Extend cloudpickle's code reducer to preserve co_filename."""
    constructor, args = _original_code_reduce(obj)
    return _restore_code, (constructor, args, obj.co_filename)


class BodoPickler(cloudpickle.CloudPickler):
    """Pickler that preserves code object filenames."""

    dispatch_table = cloudpickle.CloudPickler.dispatch_table.copy()
    dispatch_table[types.CodeType] = _bodo_code_reduce


def dumps(obj, protocol=None, buffer_callback=None):
    """Serialize an object while preserving code object filenames.

    Copied from:
    https://github.com/tomMoral/cloudpickle/blob/66db929a4b75ec0fb712f3d0d6f1ea78fbe28307/cloudpickle/cloudpickle.py#L1536
    """
    with io.BytesIO() as file:
        BodoPickler(
            file,
            protocol=protocol,
            buffer_callback=buffer_callback,
        ).dump(obj)
        return file.getvalue()
