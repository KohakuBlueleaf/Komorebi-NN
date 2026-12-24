/* The thread's window onto host memory, off the card: the address itself. */
#pragma once
#include <stdint.h>

typedef struct {
    uint64_t address;
} noc_tlb_2m_t;

#define NOC_ORDER_POSTED 2

static inline volatile void* noc_configure_tlb_2m_checked(
    uint32_t slot, uint32_t x, uint32_t y, uint64_t at, int order, noc_tlb_2m_t* made
) {
    (void)slot, (void)x, (void)y, (void)order;
    made->address = at;
    return (volatile void*)(uintptr_t)at;
}

static inline int noc_verify_tlb_2m(uint32_t slot, const noc_tlb_2m_t* made) {
    (void)slot, (void)made;
    return 0;
}

static inline void noc_clear_tlb_2m(uint32_t slot) {
    (void)slot;
}
