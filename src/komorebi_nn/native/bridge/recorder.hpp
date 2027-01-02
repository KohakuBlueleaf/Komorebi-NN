// What a thread's calls become, kept while a stretch of a graph runs for the first
// time: the commands of each, and of every storage which it is. A call whose commands
// are not the same at every run breaks the list: it says so, and is given as it is each
// time.
#pragma once

#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "bridge/joined.hpp"
#include "queue/recording.hpp"

namespace knn {

    class Recorder {
    public:
        // The calling thread's, or null.
        static Recorder*& current();
        // The calls being made cannot be kept, and why.
        static void breaks(const char* why);

        // `storage` holds a value that later calls may read.
        void know(const CardStorage& storage);
        // Adds a call: its storages named by `slot_of`'s numbers.
        void add(Recording::Step step);
        uint32_t slot_of(const Tensor& tensor);
        // A table of a plan, there for as long as the list is.
        uint32_t slot_of_table(const Tensor& table);
        // A value of the Bridge's own that no call writes: the list holds it.
        void constant(const Tensor& tensor);
        bool is_constant(const Tensor& tensor) const;

        // A copy kept beside what the calls are given (Bridge::kept): `base` without
        // its storage, which has the id `of`.
        struct Copy {
            uint64_t id = 0, of = 0;
            Tensor base;
            Placement at;
            Dims order;
            int bits;
            Phases by;
        };

        void copied(
            const Tensor& base,
            Placement at,
            const Dims& order,
            int bits,
            const Phases& by,
            const Tensor& copy
        );
        // Those that the steps use.
        std::vector<Copy> copies() const;

        // A lookup in `table`, one that the calls are given: whether in rows, `now` or
        // as the first one was. `share`: of a copy's cost (Bridge::looked_up).
        struct Looked {
            bool rows;
            float share;
        };

        bool looks_up(const Tensor& table, bool now, float share);
        std::map<uint64_t, Looked> looked;  // by the storage's id

        // Numbers that the calls draw, which are others at every run: the next `count`
        // of the default generator, or those that the host has in the numbers so many
        // of what the list is given.
        struct Drawn {
            Draw numbers;
            uint64_t count = 0;
            int seed = -1, offset = -1;
        };

        void draws(const Drawn& drawn);
        // Which of `drawn` they are; -1: none.
        int number_of(const Draw& draw) const;

        // A number the host has of a draw, by its place in memory: its seed or offset.
        struct Told {
            int draw;
            bool offset;
        };

        std::vector<Drawn> drawn;
        std::map<const int64_t*, Told> told;  // made by the calls
        std::map<const int64_t*, int> known;  // given to the list, by their number

        // While it lives the thread's calls are not recorded.
        struct Pause {
            explicit Pause(bool on = true) :
                before(on ? std::exchange(current(), nullptr) : current()) {
            }

            ~Pause() {
                current() = before;
            }

            Pause(const Pause&) = delete;
            Pause& operator=(const Pause&) = delete;

            Recorder* const before;
        };

        bool knows(const Tensor& tensor) const;
        // It was here before the calls, or one of them writes it.
        bool holds(const Tensor& tensor) const;
        // It was here before the calls: none may write it but an output's.
        bool is_given(const Tensor& tensor) const;

        // `storage`, which the calls are given, is their output's: they may write it.
        void writes_to(const CardStorage& storage);
        bool may_write(const Tensor& tensor) const;
        // One of them has written it.
        bool has_written(const Tensor& tensor) const;

        size_t steps() const {
            return steps_.size();
        }

        // Why a call since the last one could not be kept; empty: none.
        std::string broken() {
            return std::exchange(broken_, {});
        }

        // The steps as a list. outside: the storages it is given and those it makes for
        // others, by their ids.
        Recording list(std::span<const uint64_t> outside) const;

        // Appended to an operator's name in a message: where the script calls it.
        std::string where;

        // The node of the graph whose calls are being made.
        int node = -1;
        // It is one operator's, which runs as it is where the list breaks.
        bool eager = false;
        // What its commands were made of, of those that can be joined.
        std::vector<Piece> pieces;
        // Maps are held back and joined; CardDevice::map makes `held`.
        bool joins = false;
        std::unique_ptr<HeldMaps> held;

        // The steps [first, last) are the maps of `nodes` as one.
        struct Together {
            size_t first, last;
            std::vector<int> nodes;
        };

        std::vector<Together> together;

    private:
        bool is_written(uint32_t slot) const;

        std::vector<Recording::Step> steps_;
        std::vector<Recording::Slot> slots_;
        std::unordered_map<uint64_t, uint32_t> slot_;  // by the storage's id
        std::unordered_set<uint32_t> given_, outputs_;
        std::vector<Copy> copies_;
        std::string broken_;
    };

    // `text` for as long as the process runs: a call may fail after its list is gone.
    const char* lasting(const std::string& text);

}  // namespace knn
