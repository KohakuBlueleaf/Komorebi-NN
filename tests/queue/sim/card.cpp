// A simulated card's dispatcher and cores: commands in flight advance in random order,
// each reading first and writing in two halves, so a missing wait gives wrong values.
#include "card.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

extern "C" {
#include "kmx.h"
#include "kmx_layout.h"
}
#include "komorebi/device/core/km_command.hpp"
#include "../../../src/komorebi_nn/native/queue/abi.h"
#include "../kernels/calls/calls.h"
#include "../../../src/komorebi_nn/kernels/exchange/exchange.h"

// The moves' own reader on the host (tests/kernels/api.cpp).
extern "C" void nn_banks(uint8_t* bytes, uint32_t count, uint64_t each);
extern "C" int nn_host_run(
    uint32_t kernel, uint32_t cores, const uint8_t* block, uint32_t bytes
);
// The moves by blocks, all cores at once (tests/kernels/movers.cpp).
extern "C" void nn_blocks_banks(uint64_t each);
extern "C" void nn_blocks_close();
extern "C" const char* nn_run_blocks(
    uint8_t* bytes,
    uint32_t from,
    uint32_t bank_count,
    const int64_t* more,
    int area_count,
    uint32_t cores,
    const uint8_t* block,
    uint32_t size,
    uint64_t* totals
);
extern "C" const char* nn_run_pages(
    uint8_t* bytes,
    uint32_t from,
    uint32_t bank_count,
    const int64_t* more,
    int area_count,
    uint32_t count,
    const uint32_t* about,
    const uint8_t* blocks,
    uint64_t* totals
);

namespace {
    struct Job {
        km_command_t command;
        uint32_t handle;
        int step = 0;
        uint32_t turn = 0;    // which command it is, from 1
        uint32_t number = 0;  // the dispatcher's for it
        int slow = 0;         // turns it still sleeps
        std::vector<uint8_t> out;
        bool read = false;  // of CALL_TAKE, its operand
        std::vector<uint8_t> operand;
        uint32_t result = 0;
        bool late = false;
    };

    SimCard* sim;
    std::mt19937_64 dice;
    std::deque<Job> jobs;
    std::deque<kmx_event> events;
    uint32_t own;  // the program of a class (CALL_OWN on) on the cores; 0: the others
    uint32_t next_handle, given;
    constexpr uint32_t kDepth = 32;  // the ring's
    uint32_t number;                 // the last command's
    uint32_t others;                 // the session's commands counted in it
    uint32_t left[kDepth];           // a slot's: the last command there that all left
    alignas(64) uint8_t blocks[KNQ_REGION_BYTES];

    uint8_t* page(uint32_t card, uint32_t address, uint32_t bytes, uint64_t number) {
        return (
            sim->dram[card] + (number % sim->banks) * sim->bank_bytes + address +
            number / sim->banks * bytes
        );
    }

    std::vector<uint8_t> read(
        uint32_t card, uint32_t address, uint32_t bytes, uint64_t first, uint64_t pages
    ) {
        std::vector<uint8_t> out(pages * bytes);
        for (uint64_t p = 0; p < pages; ++p) {
            std::memcpy(&out[p * bytes], page(card, address, bytes, first + p), bytes);
        }
        return out;
    }

    // The list of a send; read only by one that has one.
    const nn::Stretch* pieces(const km_command_t& c) {
        return reinterpret_cast<const nn::Stretch*>(blocks + c.a7 % sizeof(blocks));
    }

    bool takes(const km_command_t& c) {
        return c.hdr >> 24 == 0 && (c.hdr & 0xFF) == CALL_TAKE;
    }

    const uint32_t* words_of(const km_command_t& c) {
        return reinterpret_cast<const uint32_t*>(blocks + c.a7);
    }

    // The bytes of each bank, first and end, that a command writes on this card.
    std::pair<uint64_t, uint64_t> written(const km_command_t& c) {
        const uint32_t program = c.hdr >> 24, handler = c.hdr & 0xFF;
        const auto span = [](uint64_t at, uint64_t first, uint64_t n, uint64_t bytes) {
            const uint64_t end = (first + n + sim->banks - 1) / sim->banks;
            return std::pair{at + first / sim->banks * bytes, at + end * bytes};
        };
        if (handler == KM_HANDLER_PULL) {
            return span(c.a0, c.a2, c.a3, c.a1);
        }
        if (takes(c)) {
            return span(words_of(c)[0], 0, words_of(c)[1], CALL_PAGE);
        }
        const bool fills = (
            program != 1 && program != 2 &&
            (handler == CALL_FILL || handler == CALL_ADD || handler == CALL_SUM)
        );
        return fills ? span(c.a0, 0, c.a1, CALL_PAGE) : std::pair<uint64_t, uint64_t>{};
    }

    // CALL_TAKE reads its operand, with the commands before it still under way.
    void read_operand(size_t at) {
        Job& job = jobs[at];
        const uint32_t* const words = words_of(job.command);
        const uint64_t first = words[3];
        const uint64_t end = (
            first + (words[1] + sim->banks - 1) / sim->banks * CALL_PAGE
        );
        bool unwritten = false;
        for (size_t i = 0; i < at; ++i) {
            const auto [from, to] = written(jobs[i].command);
            unwritten |= from < end && first < to;
        }
        sim->sooner = sim->sooner + (at != 0);
        sim->unwritten = sim->unwritten + unwritten;
        job.operand = read(sim->card, words[3], CALL_PAGE, 0, words[1]);
        job.read = true;
    }

    // The bytes a command writes, from memory as it is now.
    void look(Job& job) {
        const km_command_t& c = job.command;
        const uint32_t handler = c.hdr & 0xFF;
        if (c.hdr >> 24 == 2) {  // a move, whole
            uint8_t* const dram = sim->dram[sim->card];
            const uint8_t* const block = blocks + c.a7;
            const uint32_t cores = c.group >> 16;
            // plan.hpp's Kernel + 1: move_blocks and move_uneven, move_pages
            uint64_t totals[8];
            nn_blocks_banks(sim->bank_bytes);
            if (handler == 27) {
                const uint32_t about[3] = {cores, c.a0, c.a8};
                job.late = (
                    nn_run_pages(
                        dram, 0, sim->banks, nullptr, 0, 1, about, block, totals
                    ) != nullptr
                );
            } else if (handler == 2 || handler == 28) {
                job.late = (
                    nn_run_blocks(
                        dram, 0, sim->banks, nullptr, 0, cores, block, c.a8, totals
                    ) != nullptr
                );
            } else {
                nn_banks(dram, sim->banks, sim->bank_bytes);
                job.late = nn_host_run(handler - 1, cores, block, c.a8) != 0;
            }
        } else if (c.hdr >> 24 == 1) {  // the exchange
            job.out.resize(uint64_t(c.a1) * c.a4);
            for (uint32_t at = 0; at < c.a1; ++at) {
                const nn::PageAt from = nn::place_of(c, pieces(c), false, at, 1);
                std::memcpy(
                    &job.out[uint64_t(at) * c.a4],
                    page(sim->card, from.address, c.a4, from.page),
                    c.a4
                );
            }
        } else if (handler == KM_HANDLER_PULL) {
            job.out.assign(
                sim->channel + c.a4, sim->channel + c.a4 + uint64_t(c.a3) * c.a1
            );
        } else if (handler == KM_HANDLER_PUSH) {
            job.out = read(sim->card, c.a0, c.a1, c.a2, c.a3);
        } else if (handler == CALL_FILL) {
            job.out.resize(uint64_t(c.a1) * CALL_PAGE);
            auto* words = reinterpret_cast<uint32_t*>(job.out.data());
            std::fill(words, words + job.out.size() / 4, c.a2);
        } else if (handler == CALL_ADD) {
            job.out = read(sim->card, c.a2, CALL_PAGE, 0, c.a1);
            const auto other = read(sim->card, c.a3, CALL_PAGE, 0, c.a1);
            auto* to = reinterpret_cast<float*>(job.out.data());
            const auto* from = reinterpret_cast<const float*>(other.data());
            for (size_t i = 0; i < job.out.size() / 4; ++i) {
                to[i] += from[i];
            }
        } else if (handler == CALL_TAKE) {
            const uint32_t* const words = words_of(c);
            job.out = read(sim->card, words[2], CALL_PAGE, 0, words[1]);
            auto* to = reinterpret_cast<float*>(job.out.data());
            const auto* from = reinterpret_cast<const float*>(job.operand.data());
            for (size_t i = 0; i < job.out.size() / 4; ++i) {
                to[i] += from[i];
            }
        } else if (handler == CALL_ALONE) {
            job.out.resize(uint64_t(c.a1) * CALL_PAGE);
            auto* words = reinterpret_cast<float*>(job.out.data());
            std::fill(words, words + job.out.size() / 4, 1.0f);
            const bool alone = std::none_of(
                jobs.begin(), jobs.end(), [&](const Job& one) {
                    return one.turn < job.turn;
                }
            );
            job.result = alone ? 0 : 9;
        } else if (handler == CALL_FAIL) {
            job.result = c.a1;
        } else if (handler == CALL_HANG) {
            job.late = true;
        } else if (handler == CALL_SUM) {
            uint32_t sum = 0, word = 0;
            const uint8_t* block = blocks + c.a7;
            for (uint32_t at = 0; at < c.a8; at += 4) {
                std::memcpy(&word, block + at, 4);
                sum += word;
            }
            job.out.resize(uint64_t(c.a1) * CALL_PAGE);
            auto* words = reinterpret_cast<uint32_t*>(job.out.data());
            std::fill(words, words + job.out.size() / 4, sum);
        }
    }

    void write(Job& job, bool second) {
        const km_command_t& c = job.command;
        const uint32_t handler = c.hdr & 0xFF;
        if (job.out.empty()) {
            return;
        }
        if (handler == KM_HANDLER_PUSH) {
            const uint64_t half = job.out.size() / 2;
            std::memcpy(
                sim->channel + c.a4 + (second ? half : 0),
                job.out.data() + (second ? half : 0),
                second ? job.out.size() - half : half
            );
            const uint32_t count = c.group >> 16;
            for (uint32_t rank = 0; second && rank < count; ++rank) {
                const uint32_t share = c.a3 / count + (rank < c.a3 % count);
                const uint32_t words[4] = {
                    c.a7, share * c.a1, rank, c.a7 ^ KM_TRANSFER_MARK
                };
                std::memcpy(sim->channel + c.a5 + rank * 64, words, 16);
            }
            return;
        }
        const bool pull = handler == KM_HANDLER_PULL;
        const bool send = c.hdr >> 24 == 1;
        const uint32_t bytes = pull ? c.a1 : send ? c.a4 : CALL_PAGE;
        const uint64_t first = pull ? c.a2 : 0, pages = job.out.size() / bytes;
        for (
            uint64_t p = second ? pages / 2 : 0; p < (second ? pages : pages / 2); ++p
        ) {
            const nn::PageAt to = send ? nn::place_of(c, pieces(c), true, p, 1)
                                       : nn::PageAt{
                                             takes(c) ? words_of(c)[0] : c.a0,
                                             static_cast<uint32_t>(first + p),
                                             1
                                         };
            std::memcpy(
                page(send ? c.a3 : sim->card, to.address, bytes, to.page),
                &job.out[p * bytes],
                bytes
            );
        }
    }

    // As the kernels do (nn::enter): whether a command that this one names is not done.
    // early: as nn::wait_early.
    bool waits(const Job& job, bool early = false) {
        const km_command_t& c = job.command;
        const uint32_t handler = c.hdr & 0xFF, program = c.hdr >> 24;
        const bool chains = (
            program == 2 ||
            (
                program == 0 && handler >= CALL_FILL && handler <= CALL_TAKE &&
                handler != CALL_STAMP
            )
        );
        const uint32_t named = early && (c.a4 & 1) != 0 ? c.a4 & ~1u : c.a5;
        for (uint32_t bits = chains ? named : 0; bits != 0; bits &= bits - 1) {
            const uint32_t before = (
                km::sequence_before(job.number, __builtin_ctz(bits))
            );
            const uint32_t word = left[before % kDepth];
            if (word != before && word != km::sequence_in_slot(before, kDepth)) {
                return true;
            }
        }
        return false;
    }

    // An event's word of a command's number.
    uint32_t told(const Job& job) {
        return (job.number & KM_EVENT_SEQUENCE_MASK) << KM_EVENT_SEQUENCE_SHIFT;
    }

    void advance() {
        if (jobs.empty() || sim->failed || dice() % 4 == 0) {
            return;
        }
        const size_t at = dice() % jobs.size();
        Job& job = jobs[at];
        if (job.slow > 0) {
            --job.slow;
            return;
        }
        if (job.step == 0 && takes(job.command) && !job.read && !waits(job, true)) {
            const bool begins = own == 0 &&
                std::none_of(jobs.begin(), jobs.begin() + at, [](const Job& one) {
                    return (one.command.hdr & 0xFF) == KM_HANDLER_LOAD;
                });
            if (begins) {
                read_operand(at);
                return;
            }
        }
        if (job.step == 0 && waits(job)) {
            return;
        }
        const uint32_t program = job.command.hdr >> 24;
        const bool load = (job.command.hdr & 0xFF) == KM_HANDLER_LOAD;
        const bool after = (job.command.hdr >> 8 & KM_FLAG_AFTER) != 0;
        const bool in_order = after || (load && job.command.a1 == KM_LOAD_AT_ONCE);
        if (job.step == 0 && at != 0) {  // the cores take commands in order
            const Job& last = jobs[at - 1];
            const bool loading = std::any_of(
                jobs.begin(), jobs.begin() + at, [](const Job& one) {
                    return (one.command.hdr & 0xFF) == KM_HANDLER_LOAD;
                }
            );
            if (loading || (in_order && last.turn + 1 == job.turn)) {
                return;
            }
        }
        // a load beside what the cores still do; a command whose program is not there
        const uint32_t theirs = program >= CALL_OWN ? program : 0;
        if (job.step == 0 && (load ? at != 0 : theirs != own)) {
            const uint32_t why = load ? KMX_REJECT_BUSY : 13u;  // as the dispatcher's
            events.push_back({job.handle, KM_EVENT_REJECTED, why, 0});
            left[job.number % kDepth] = job.number;
            jobs.erase(jobs.begin() + at);
            return;
        }
        const bool deaf = (
            !load && (job.command.hdr & 0xFF) == CALL_HANG && program != 1 &&
            program != 2 && job.command.a1 != 0
        );
        if (job.step == 0 && (deaf || (load && program < CALL_OWN && sim->stuck))) {
            sim->failed = 1;   // no command runs any more
            if (dice() % 2) {  // its last word, which the thread may not read
                events.push_back({job.handle, KM_EVENT_TIMEOUT, told(job), 0});
            }
            return;
        }
        if (job.step == 0 && load) {
            own = theirs;
        }
        if (job.step == 0) {
            if (takes(job.command) && !job.read) {
                read_operand(at);
            }
            look(job);
        } else if (job.step < 3) {
            write(job, job.step == 2);
        }
        if (++job.step == 4) {
            const uint32_t kind = job.late ? KM_EVENT_TIMEOUT : KM_EVENT_DONE;
            const bool result = (job.command.hdr >> 8) & KM_FLAG_RESULT;
            events.push_back({job.handle, kind, told(job), result ? job.result : 77});
            left[job.number % kDepth] = job.number;
            jobs.erase(jobs.begin() + at);
        }
    }
}  // namespace

extern "C" {
const kmx_args* kmx_args_get(void) {
    return reinterpret_cast<const kmx_args*>(sim->list);
}

void* kmx_region(int, uint64_t* bytes) {
    *bytes = sizeof(blocks);
    return blocks;
}

void kmx_flush_at(int, uint64_t, uint64_t) {
}

void kmx_invalidate_at(int, uint64_t, uint64_t) {
}

int kmx_block(km_command_t* command, int, uint64_t offset, uint32_t bytes) {
    command->a7 = static_cast<uint32_t>(offset);
    command->a8 = bytes;
    return KMX_OK;
}

void kmx_command(
    km_command_t* c, uint32_t program, uint32_t handler, uint32_t first, uint32_t count
) {
    *c = {};
    c->hdr = handler | program << 24;
    c->group = first | count << 16;
}

int kmx_submit(const km_command_t* command, uint32_t* handle) {
    if (jobs.size() >= kDepth) {
        return KMX_FULL;
    }
    for (; others != sim->others; ++others) {  // the session's, done meanwhile
        number = km::sequence_after(number);
        left[number % kDepth] = number;
    }
    const uint32_t next = km::sequence_after(number);
    *handle = ++next_handle;
    for (const Job& one : jobs) {
        if (one.number % kDepth == next % kDepth) {  // its slot is not free: refused
            events.push_back({*handle, KM_EVENT_REJECTED, KMX_REJECT_BUSY, 0});
            return KMX_OK;
        }
    }
    jobs.emplace_back().command = *command;
    jobs.back().handle = *handle;
    jobs.back().turn = ++given + sim->others;
    jobs.back().number = number = next;
    // often long enough for the host to give the next ones meanwhile
    jobs.back().slow = dice() % 4 == 0 ? dice() % 100000 : 0;
    return KMX_OK;
}

int kmx_poll(kmx_event* event) {
    advance();
    if (events.empty()) {
        return KMX_NONE;
    }
    *event = events.front();
    events.pop_front();
    return KMX_OK;
}

uint64_t kmx_time(void) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count() / 20;
}

int kmx_stop_requested(void) {
    return *sim->stop != 0;
}

void kmx_progress(uint32_t) {
}

uint32_t sim_card(SimCard* card) {
    sim = card;
    dice.seed(card->seed);
    number = card->first_number;
    for (uint32_t back = 0; back < kDepth; ++back) {
        const uint32_t before = back == 0 ? number : km::sequence_before(number, back);
        left[before % kDepth] = before;
    }
    km_command_t serve = {};
    const auto status = reinterpret_cast<uint64_t>(card->status);
    serve.hdr = KNQ_HANDLER_SERVE;
    serve.a1 = static_cast<uint32_t>(status);
    serve.a2 = static_cast<uint32_t>(status >> 32);
    serve.a4 = card->card | card->most << 8;
    serve.a5 = card->first_call;
    serve.a6 = card->first_line;
    const auto records = reinterpret_cast<uint64_t>(card->records);
    serve.a7 = static_cast<uint32_t>(records);
    serve.a8 = static_cast<uint32_t>(records >> 32);
    serve.a9 = KNQ_LIST_BYTES;  // the word behind the list
    const uint32_t result = kmx_program(&serve);
    nn_blocks_close();
    return result;
}
}
