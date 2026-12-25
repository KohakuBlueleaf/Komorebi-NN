/* Stands before the store that writes a call's lines, for timeline.py: notes the call's
 * number, its lines, how many calls before it are not done, which of the 31 before it it
 * waits for, its cores, and when it was given. */
#include <stdint.h>
#include <time.h>

typedef void (*store_t)(void*, uint32_t, const uint32_t*, uint32_t);

#define MOST (1 << 17)
uint32_t given_call[MOST], given_lines[MOST], given_behind[MOST];
uint32_t given_after[MOST], given_group[MOST];
double given_at[MOST];
int given;
volatile uint32_t* done;

static store_t real;

double clock_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

static void store(void* lane, uint32_t first, const uint32_t* words, uint32_t lines) {
    const int n = given < MOST ? given++ : MOST - 1;
    given_call[n] = words[2]; /* KNQ_E_NUMBER's place in the first line */
    given_lines[n] = lines;
    given_after[n] = words[3]; /* KNQ_E_AFTER's */
    given_group[n] = words[7]; /* KNQ_E_GROUP's */
    given_behind[n] = done ? words[2] - 1u - *done : 0u;
    real(lane, first, words, lines);
    given_at[n] = clock_us();
}

uint64_t store_through(uint64_t address) {
    real = (store_t)address;
    return (uint64_t)store;
}
