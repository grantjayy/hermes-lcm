"""What Hermes does with the marks on a compacted list before it stores or continues with it."""


def without_marks(messages):
    """Remove the marks in place, as Hermes does, so that the messages keep their identity."""
    for message in messages:
        message.pop("_compaction_tail", None)
    return messages
