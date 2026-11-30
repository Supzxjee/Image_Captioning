"""Metadata-only counters and recipe checks; no neural imports."""
import math

SOURCE_SHA = '1eade1fca3b872091b2f2a345a04d8141a887d3fcd1e5772e4952a495c5f4e6b'
IMAGES, STEPS, EPOCHS = 113287, 3541, 2


def validate_resume(receipt, identity):
    if receipt['identity'] != identity or receipt['source_sha256'] != SOURCE_SHA:
        raise ValueError('Foreign baseline, recipe, software or source')
    epoch, cursor, steps = (receipt[k] for k in ('epoch', 'cursor_images', 'updates'))
    if any(type(v) is not int for v in (epoch, cursor, steps)):
        raise ValueError('Noninteger resume position')
    if not 1 <= epoch <= EPOCHS or not 0 <= cursor <= IMAGES:
        raise ValueError('Invalid epoch/cursor')
    if steps != (epoch-1)*STEPS + math.ceil(cursor/32):
        raise ValueError('Update count differs from epoch/cursor')
    if cursor != IMAGES and cursor % 32:
        raise ValueError('Resume not at optimizer boundary')
    return epoch, cursor, steps


def next_position(epoch, cursor, steps):
    if cursor == IMAGES and epoch < EPOCHS:
        return epoch+1, 0, steps
    return epoch, cursor, steps
