// Calls kept as one list of commands, to be given again with other tensors that lie as
// the first ones did: a stretch of a graph (recorded.cpp), or one eager call
// (kept.hpp).
#pragma once

#include <algorithm>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "bridge/recorder.hpp"
#include "face/random.hpp"
#include "face/tensor.hpp"

namespace knn::face {

    // The storage of `t`, with a base from now on.
    Lies based(const at::Tensor& t);

    // A tensor as it lay, without its values: sizes over a storage, and what lay in
    // that. Its memory is not held.
    struct Note {
        std::vector<int64_t> sizes, strides;
        int64_t offset = 0;
        size_t nbytes = 0;
        at::ScalarType dtype = at::kFloat, element = at::kFloat;
        Input base;       // its storage left out
        uint64_t id = 0;  // of that; 0: there is no element and no storage
        std::vector<uint64_t> bytes;
        bool everywhere = false;
        bool plain = false;  // TtStorage::plain, and what `base` lay in was
        Storage::Role role = Storage::Role::data;

        static Note of(const at::Tensor& t);

        // Whether `t` lies the same way.
        // storage: takes what it lies in, as it was found.
        bool fits(
            const at::Tensor& t, std::shared_ptr<Storage>* storage = nullptr
        ) const;
        // Whether `t` is seen the same way, wherever it lies in whatever storage.
        bool seen(const at::Tensor& t) const;
        // A tensor lying so over `storage`.
        at::Tensor over(std::shared_ptr<Storage> storage) const;
        // Has `t`, with nothing written yet, lie so.
        void lay(const at::Tensor& t, std::shared_ptr<Storage> storage) const;
    };

    class Listed {
    public:
        using Tensors = std::vector<at::Tensor>;
        using Given = std::span<const at::Tensor* const>;
        using Storages = std::vector<std::shared_ptr<Storage>>;
        using Held = std::span<const std::shared_ptr<Storage>>;

        // told: the outputs that are the host's, which numbers were drawn.
        Listed(
            const Recorder& from,
            std::vector<Note> inputs,
            std::vector<Note> outputs,
            const Tensors& told
        );

        // Whether every input lies as it did.
        // storages: takes that of each, as it was found.
        bool fits(
            const Tensors& given,
            std::vector<std::shared_ptr<Storage>>* storages = nullptr
        ) const;
        // The inputs that are seen as they were but lie elsewhere.
        std::vector<size_t> moved(const Tensors& given) const;

        // The outputs, once the calls are given, and the numbers told; none, with
        // nothing done, where a tensor lies in another way than the one recorded or
        // there is no room. numbers: those of the host that the list is given.
        std::optional<std::pair<Tensors, Tensors>> run(
            const Tensors& given, const Tensors& numbers
        ) const;
        // The same into `outputs`, with nothing written yet, for inputs that are known
        // to lie as they did; or into new ones. False or none: there is no room.
        // held: the outputs hold something, and are among the inputs.
        // lies: the storage of each input when that was known.
        bool run_into(
            Given given,
            Held lies,
            Given outputs,
            bool held = false,
            const Tensors& numbers = {}
        ) const;
        std::optional<std::pair<Tensors, Tensors>> run_new(
            Given given, Held lies, const Tensors& numbers
        ) const;

        size_t steps() const {
            return list_.steps.size();
        }

        // ---- for a list whose results are all new (line.hpp) ----

        // The storages outside, the results' missing; none: there is no room.
        std::optional<Storages> outside_of(Held given) const;

        const Recording& list() const {
            return list_;
        }

        std::span<const Note> results() const {
            return outputs_;
        }

        // Where the storage of this id is among those outside; their count: nowhere.
        size_t place_of(uint64_t id) const {
            return std::find(ids_.begin(), ids_.end(), id) - ids_.begin();
        }

        size_t outside() const {
            return ids_.size();
        }

        // Whether it is that, each result a storage of its own, with nothing made in
        // between, no lookup and no draw.
        bool is_plain() const;

        // Of the host's memory, and in each bank of the cards what the list holds.
        size_t bytes() const;
        size_t table_bytes() const;

        std::vector<uint64_t> inside() const {
            return list_.inside;
        }

        // A call of the list as a test sees it: what it reads and writes and whose
        // addresses its blocks have, by the values' numbers, and what it waits for.
        struct Seen {
            std::string op;
            std::vector<uint32_t> reads, writes, named;
            std::vector<int> after;
        };

        // A value: whether it holds something before the list, and where its bytes are
        // in the list's storage on each card; none there: it lies elsewhere.
        struct Lying {
            bool given;
            std::vector<std::pair<uint64_t, uint64_t>> at;  // from, to
        };

        std::vector<Seen> calls() const;
        std::vector<Lying> values() const;

    private:
        static constexpr size_t kNone = SIZE_MAX;  // of a tensor with no element

        // Gives the calls; each storage outside. None: no room, nothing done.
        std::optional<Storages> give(
            Held given, const Tensors& numbers, std::vector<Draw>& draws
        ) const;
        // Sets the inputs' storages; false: one of then is two now.
        bool lay_inputs(Held given, Storages& outside) const;
        // The kept copies', made where there is none. May throw OutOfMemory.
        void lay_copies(Storages& outside) const;
        // The list's draws at this run.
        std::vector<Draw> drawn(Generator& generator, const Tensors& numbers) const;
        // The outputs over the memory they were given.
        Tensors made(const Storages& outside) const;
        // Marks which tensors hold one memory after a run.
        void share_all(Given given, Given outputs) const;

        struct Copy {
            size_t of;  // the storage's place in `ids_`
            Recorder::Copy copy;
        };

        // A tensor of the host's that says which numbers were drawn.
        struct Numbers {
            std::vector<int64_t> sizes;
            std::vector<Recorder::Told> which = {};
        };

        std::vector<Note> inputs_, outputs_;
        std::vector<Recorder::Drawn> drawn_;
        std::vector<Numbers> told_;
        // The storages outside: the inputs', the outputs' own, the kept copies'.
        std::vector<uint64_t> ids_;
        std::vector<Copy> copies_;
        // The inputs that lookups read, by their number.
        std::vector<std::pair<size_t, Recorder::Looked>> looked_;
        std::vector<size_t> place_;  // of each input and output among them
        Recording list_;
        std::weak_ptr<Bridge> owner_;
    };

}  // namespace knn::face
