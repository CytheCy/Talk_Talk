"""Cooperative cancellation at safe component and polling boundaries."""
class CancelledError(Exception):
    pass


def check_cancel(event):
    if event is not None and event.is_set():
        raise CancelledError('Audio editing was cancelled; completed chunks are recoverable')
