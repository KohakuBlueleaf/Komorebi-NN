#include "face/listed.hpp"

#include <algorithm>

#include "bridge/card/memory.hpp"
#include "bridge/card/plans.hpp"

namespace knn::face {

    namespace {

        std::vector<const at::Tensor*> pointers(const Listed::Tensors& tensors) {
            std::vector<const at::Tensor*> found;
            for (const at::Tensor& t : tensors) {
                found.push_back(&t);
            }
            return found;
        }

    }  // namespace

    // ---- a tensor as it lay ----

    Lies based(const at::Tensor& t) {
        Lies now = closed(t).lies();
        if (!now.base) {
            elements(t);
            now = storage_of(t).lies();
        }
        return now;
    }

    Note Note::of(const at::Tensor& t) {
        const Lies st = based(t);
        Note note{
            t.sizes().vec(),
            t.strides().vec(),
            t.storage_offset(),
            t.storage().nbytes(),
            t.scalar_type(),
            st.dtype,
            st.base,
            0,
            {},
            storage_of(t).everywhere
        };
        if (!st.base) {
            return note;
        }
        const auto& held = static_cast<const CardStorage&>(*st.base.base.storage);
        note.id = held.id;
        for (const auto& part : held.parts) {
            note.bytes.push_back(part.bytes);
        }
        note.base.base.storage.reset();
        note.plain = st.plain;
        note.role = held.role;
        return note;
    }

    bool Note::fits(const at::Tensor& t, std::shared_ptr<Storage>* storage) const {
        if (!seen(t) || t.storage_offset() != offset) {
            return false;
        }
        const Lies st = based(t);
        if (storage != nullptr) {
            *storage = st.base.base.storage;
        }
        const Tensor &was = base.base, &is = st.base.base;
        if (!st.base || id == 0) {
            return !st.base && id == 0;
        }
        return (
            st.dtype == element && st.base.view == base.view && is.dtype == was.dtype &&
            is.layout == was.layout && is.placement == was.placement &&
            is.shape == was.shape && is.offset == was.offset
        );
    }

    bool Note::seen(const at::Tensor& t) const {
        return (
            t.is_privateuseone() && t.scalar_type() == dtype &&
            t.sizes() == at::IntArrayRef(sizes) &&
            t.strides() == at::IntArrayRef(strides)
        );
    }

    at::Tensor Note::over(std::shared_ptr<Storage> storage) const {
        const at::Tensor t = blank({0}, dtype);
        lay(t, std::move(storage));
        return t;
    }

    void Note::lay(const at::Tensor& t, std::shared_ptr<Storage> storage) const {
        auto* impl = t.unsafeGetTensorImpl();
        impl->unsafe_storage().unsafeGetStorageImpl()->set_nbytes(nbytes);
        if (
            t.sizes() != at::IntArrayRef(sizes) ||
            t.strides() != at::IntArrayRef(strides) || t.storage_offset() != offset
        ) {
            impl->set_sizes_and_strides(sizes, strides, offset);
        }
        TtStorage& st = storage_of(t);
        st.base = base;
        st.base.base.storage = std::move(storage);
        if (st.owner.get() != which_is_open()) {
            st.owner = bridge_if_open();
        }
        st.dtype = element;
        st.everywhere = everywhere;
    }

    // ---- the list ----

    Listed::Listed(
        const Recorder& from,
        std::vector<Note> inputs,
        std::vector<Note> outputs,
        const Tensors& told
    ) :
        inputs_(std::move(inputs)),
        outputs_(std::move(outputs)),
        drawn_(from.drawn),
        owner_(bridge_if_open()) {
        for (const at::Tensor& numbers : told) {
            Numbers& one = told_.emplace_back(numbers.sizes().vec());
            const auto* const at = numbers.data_ptr<int64_t>();
            for (int64_t k = 0; k < numbers.numel(); ++k) {
                one.which.push_back(from.told.at(at + k));
            }
        }
        for (const auto* notes : {&inputs_, &outputs_}) {
            for (const Note& note : *notes) {
                if (note.id == 0) {
                    place_.push_back(kNone);
                    continue;
                }
                const auto at = std::find(ids_.begin(), ids_.end(), note.id);
                place_.push_back(at - ids_.begin());
                if (at == ids_.end()) {
                    ids_.push_back(note.id);
                }
            }
        }
        for (Recorder::Copy& copy : from.copies()) {
            const auto of = std::find(ids_.begin(), ids_.end(), copy.of);
            if (of == ids_.end()) {
                throw Error("a list is not given what a copy it uses is of");
            }
            const auto at = static_cast<size_t>(of - ids_.begin());
            ids_.push_back(copy.id);
            copies_.push_back({at, std::move(copy)});
        }
        for (size_t k = 0; k < inputs_.size(); ++k) {
            const auto at = from.looked.find(inputs_[k].id);
            if (at != from.looked.end()) {
                looked_.emplace_back(k, at->second);
            }
        }
        list_ = from.list(ids_);
    }

    size_t Listed::bytes() const {
        size_t all = (
            sizeof(*this) + list_.bytes() + held_by(ids_) + held_by(place_) +
            held_by(copies_) + held_by(drawn_) + held_by(told_) + held_by(looked_)
        );
        for (const auto* const notes : {&inputs_, &outputs_}) {
            all += held_by(*notes);
            for (const Note& note : *notes) {
                all += (
                    held_by(note.sizes) + held_by(note.strides) + held_by(note.bytes)
                );
            }
        }
        return all;
    }

    size_t Listed::table_bytes() const {
        size_t all = 0;
        for (const Recording::Slot& slot : list_.slots) {
            for (const uint64_t bytes : slot.bytes) {
                all += slot.fixed ? bytes : 0;
            }
        }
        return all;
    }

    bool Listed::fits(const Tensors& given, Storages* storages) const {
        if (given.size() != inputs_.size() || owner_.lock() != bridge_if_open()) {
            return false;
        }
        Storages held(given.size());
        for (size_t k = 0; k < given.size(); ++k) {
            if (!inputs_[k].fits(given[k], &held[k])) {
                return false;
            }
        }
        const bool as_looked =
            std::all_of(looked_.begin(), looked_.end(), [&](const auto& one) {
                return held[one.first]->by_rows == one.second.rows;
            });
        if (storages != nullptr) {
            *storages = std::move(held);
        }
        return as_looked;
    }

    std::vector<size_t> Listed::moved(const Tensors& given) const {
        std::vector<size_t> found;
        for (size_t k = 0; k < std::min(given.size(), inputs_.size()); ++k) {
            if (inputs_[k].seen(given[k]) && !inputs_[k].fits(given[k])) {
                found.push_back(k);
            }
        }
        return found;
    }

    std::vector<Draw> Listed::drawn(
        Generator& generator, const Tensors& numbers
    ) const {
        std::vector<uint64_t> given;
        for (const at::Tensor& some : numbers) {
            const auto* const at = some.data_ptr<int64_t>();
            given.insert(given.end(), at, at + some.numel());
        }
        std::vector<Draw> draws;
        for (const Recorder::Drawn& one : drawn_) {
            draws.push_back(
                one.count != 0 ? generator.take(one.count)
                               : Draw{given.at(one.seed), given.at(one.offset)}
            );
        }
        return draws;
    }

    bool Listed::lay_inputs(Held given, Storages& outside) const {
        for (size_t k = 0; k < given.size(); ++k) {
            if (place_[k] == kNone) {
                continue;
            }
            auto& storage = outside[place_[k]];
            const auto& held = given[k];
            if (storage != nullptr && storage != held) {
                return false;
            }
            storage = held;
        }
        return true;
    }

    void Listed::lay_copies(Storages& outside) const {
        for (size_t k = 0; k < copies_.size(); ++k) {
            const Recorder::Copy& copy = copies_[k].copy;
            Tensor base = copy.base;
            base.storage = outside[copies_[k].of];
            const Tensor made = (
                bridge().kept(base, copy.at, copy.order, copy.bits, copy.by)
            );
            outside[ids_.size() - copies_.size() + k] = made.storage;
        }
    }

    bool Listed::is_plain() const {
        for (size_t k = inputs_.size(); k < place_.size(); ++k) {
            const auto before = place_.begin() + static_cast<std::ptrdiff_t>(k);
            if (
                place_[k] == kNone || std::find(place_.begin(), before, place_[k]) != before
            ) {
                return false;
            }
        }
        return (
            !outputs_.empty() && drawn_.empty() && told_.empty() && looked_.empty() &&
            std::ranges::all_of(list_.inside, [](uint64_t bytes) {
                return bytes == 0;
            })
        );
    }

    std::optional<Listed::Storages> Listed::outside_of(Held given) const {
        Storages outside(ids_.size());
        if (!lay_inputs(given, outside)) {
            return std::nullopt;
        }
        try {
            lay_copies(outside);
        } catch (const OutOfMemory&) {
            return std::nullopt;
        }
        return outside;
    }

    std::optional<Listed::Storages> Listed::give(
        Held given, const Tensors& numbers, std::vector<Draw>& draws
    ) const {
        waiting::give();
        Storages outside(ids_.size());
        if (!lay_inputs(given, outside)) {
            return std::nullopt;
        }
        auto* const generator = (
            static_cast<Generator*>(default_generator().unsafeGetGeneratorImpl())
        );
        const uint64_t used = generator->used;
        if (!drawn_.empty()) {
            draws = drawn(*generator, numbers);
        }
        std::vector<uint32_t> words;
        for (const Draw& draw : draws) {
            for (int which = 0; which < kDrawWords; ++which) {
                words.push_back(word_of(draw, which));
            }
        }
        try {
            lay_copies(outside);
            Queue& queue = static_cast<CardMemory&>(bridge().device()).queue();
            for (size_t k = 0; k < outputs_.size(); ++k) {
                if (place_[inputs_.size() + k] == kNone) {
                    continue;
                }
                auto& storage = outside[place_[inputs_.size() + k]];
                if (storage == nullptr) {
                    storage = queue.allocate(outputs_[k].bytes);
                }
            }
            queue.replay(list_, outside, words);
        } catch (const OutOfMemory&) {  // all is allocated before the first call
            if (!drawn_.empty()) {
                generator->used = used;
            }
            return std::nullopt;
        }
        for (const auto& [k, looked] : looked_) {
            bridge().looked_up(outside[place_[k]], looked.share);
        }
        return outside;
    }

    void Listed::share_all(Given given, Given outputs) const {
        std::vector<const at::Tensor*> holds(ids_.size());
        for (size_t k = 0; k < given.size(); ++k) {
            if (place_[k] != kNone) {
                holds[place_[k]] = given[k];
            }
        }
        for (size_t k = 0; k < outputs.size(); ++k) {
            const size_t at = place_[inputs_.size() + k];
            if (at == kNone) {
                continue;
            }
            if (holds[at] != nullptr && !holds[at]->is_alias_of(*outputs[k])) {
                share(storage_of(*holds[at]), storage_of(*outputs[k]));
            }
            holds[at] = outputs[k];
        }
    }

    std::optional<std::pair<Listed::Tensors, Listed::Tensors>> Listed::run(
        const Tensors& given, const Tensors& numbers
    ) const {
        Storages storages;
        if (!fits(given, &storages)) {
            return std::nullopt;
        }
        return run_new(pointers(given), storages, numbers);
    }

    std::vector<Listed::Seen> Listed::calls() const {
        std::vector<Seen> all;
        for (const Recording::Step& step : list_.steps) {
            Seen& one = all.emplace_back();
            one.op = step.op;
            for (const Recording::Named& read : step.reads) {
                one.reads.push_back(read.slot);
            }
            for (const Recording::Named& written : step.writes) {
                one.writes.push_back(written.slot);
            }
            for (const auto& part : step.parts) {
                for (size_t k = 0; part && k < part->places.size(); ++k) {
                    one.named.push_back(part->places[k].slot);
                }
            }
            one.after.assign(step.after.begin(), step.after.end());
        }
        return all;
    }

    std::vector<Listed::Lying> Listed::values() const {
        std::vector<bool> given(ids_.size(), false);
        for (size_t k = 0; k < inputs_.size(); ++k) {
            if (place_[k] != kNone) {
                given[place_[k]] = true;
            }
        }
        for (size_t k = 0; k < copies_.size(); ++k) {  // their ids are the last
            given[ids_.size() - 1 - k] = true;
        }
        std::vector<Lying> all;
        for (const Recording::Slot& slot : list_.slots) {
            Lying& one = all.emplace_back();
            one.given = slot.fixed || (slot.outside >= 0 && given[slot.outside]);
            for (size_t c = 0; slot.inside() && c < slot.bytes.size(); ++c) {
                one.at.emplace_back(slot.offset[c], slot.offset[c] + slot.bytes[c]);
            }
        }
        return all;
    }

    Listed::Tensors Listed::made(const Storages& outside) const {
        Tensors all;
        for (size_t k = 0; k < outputs_.size(); ++k) {
            const size_t at = place_[inputs_.size() + k];
            all.push_back(outputs_[k].over(at == kNone ? nullptr : outside[at]));
        }
        return all;
    }

    std::optional<std::pair<Listed::Tensors, Listed::Tensors>> Listed::run_new(
        Given given, Held lies, const Tensors& numbers
    ) const {
        std::vector<Draw> draws;
        const auto outside = give(lies, numbers, draws);
        if (!outside) {
            return std::nullopt;
        }
        Tensors tells;
        for (const Numbers& one : told_) {
            tells.push_back(at::empty(one.sizes, at::kLong));
            for (size_t k = 0; k < one.which.size(); ++k) {
                const Draw& draw = draws[one.which[k].draw];
                const uint64_t word = one.which[k].offset ? draw.offset : draw.seed;
                tells.back().data_ptr<int64_t>()[k] = static_cast<int64_t>(word);
            }
        }
        Tensors all = made(*outside);
        share_all(given, pointers(all));
        return std::pair(std::move(all), std::move(tells));
    }

    bool Listed::run_into(
        Given given, Held lies, Given outputs, bool held, const Tensors& numbers
    ) const {
        std::vector<Draw> draws;
        const auto outside = give(lies, numbers, draws);
        if (!outside) {
            return false;
        }
        for (size_t k = 0; k < outputs_.size(); ++k) {
            const size_t at = place_[inputs_.size() + k];
            const auto storage = at == kNone ? nullptr : (*outside)[at];
            if (held) {
                TtStorage& st = storage_of(*outputs[k]);
                if (st.base.base.storage == storage) {
                    bridge().written(st.base.base);
                } else {  // the list's, or another input's: share_all() marks it
                    const auto given_too = place_.begin() + inputs_.size();
                    if (std::find(place_.begin(), given_too, at) == given_too) {
                        storage->role = outputs_[k].role;
                    }
                    st.shared.reset();
                }
                st.plain = outputs_[k].plain;
            }
            outputs_[k].lay(*outputs[k], storage);
        }
        share_all(given, outputs);
        return true;
    }

}  // namespace knn::face
