"""The memory of a core that a command lays out itself: one buffer, which every class of a
load declares the same, so that the classes share it."""

import copy

ARENA_WORDS = 180224  # 720,896 bytes: kArenaBytes of common/nn_abi.h


def apart(programs):
    """What the next class of the load is made `beside`: `programs`, whose own buffers it
    leaves, without the arena."""
    beside = []
    for program in programs:
        without = copy.copy(program)
        without.buffers = [
            b for b in program.buffers if b.page_bytes != 4 * ARENA_WORDS
        ]
        beside.append(without)
    return beside
