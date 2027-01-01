/* The queue's thread, noting when each command began and ended, for timeline.py: the notes
 * lie before the staging, which timeline.py's copy of the package begins at 1 MiB. */
#include <stddef.h>
#include <stdint.h>

#include "kmx.h"

static int noted_submit(const km_command_t* command, uint32_t* handle);
static int noted_poll(kmx_event* event);
#define kmx_submit noted_submit
#define kmx_poll noted_poll
#include "../../src/komorebi_nn/native/queue/thread/queue.c"
#undef kmx_submit
#undef kmx_poll

#define NOTES_AT (KNQ_CHANNEL_AT + 131072u) /* in the host channel */
#define NOTES 32768u

typedef struct {
    uint32_t number, header, begun, ended;
} note_t;

static uint32_t g_begun[KNQ_WINDOW] __attribute__((section(".data"))) = {1u};
/* the thread's state, which it keeps in the card's memory: known by its first command */
static queue_t* g_queue __attribute__((section(".data"))) = (queue_t*)8;

static int noted_submit(const km_command_t* command, uint32_t* handle) {
    const uint32_t now = (uint32_t)kmx_time();
    const int status = kmx_submit(command, handle);
    const entry_t* entry = (const entry_t*)command;
    const uint32_t place = entry->number % KNQ_WINDOW;
    if (status == KMX_OK) g_begun[place] = now;
    g_queue = (queue_t*)((uintptr_t)(entry - place) - offsetof(queue_t, entry));
    return status;
}

static int noted_poll(kmx_event* event) {
    const int status = kmx_poll(event);
    if (status != KMX_OK || event->kind == KMX_EVENT_WAKE ||
        event->kind == KM_EVENT_REJECTED) {
        return status;
    }
    uint32_t place = 0;
    while (place < g_queue->running && g_queue->handle[place] != event->handle) place++;
    const uint32_t number = g_queue->number[place];
    volatile uint64_t* to = (volatile uint64_t*)(uintptr_t)(
        g_queue->records - KNQ_RECORDS_AT + NOTES_AT + number % NOTES * sizeof(note_t)
    );
    to[0] = number | (uint64_t)g_queue->entry[number % KNQ_WINDOW].command.hdr << 32;
    to[1] = g_begun[number % KNQ_WINDOW] | (uint64_t)(uint32_t)kmx_time() << 32;
    return status;
}
