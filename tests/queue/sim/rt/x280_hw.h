/* The X280's fences, off the card. */
#pragma once

static inline void x280_fence_ir(void) {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

static inline void x280_fence_ow(void) {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

static inline void x280_fence_iorw(void) {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}
