#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace roots::expression {
using Slots = std::map<std::string, std::string>;
struct Candidate {
    Slots slots;
    std::string text;
    std::vector<std::string> trace;
    std::map<std::string, int> metrics;
    std::optional<int> score;
    void invalidate() { metrics.clear(); score.reset(); }
};
using Batch = std::vector<Candidate>;
struct Limits { std::size_t candidates = 128, text_bytes = 8192; };
struct State {
    Limits limits;
    bool truncated = false;
    std::size_t oversized = 0;
    bool append(Batch& out, Candidate c) {
        if (c.text.size() > limits.text_bytes) { ++oversized; return true; }
        // Bound retained semantic and provenance data as well as surface text.
        if(c.slots.size()>256||c.trace.size()>256){++oversized;return true;}
        std::size_t metadata=0;
        for(const auto& [k,v]:c.slots){
            if(k.size()>32768-metadata){++oversized;return true;}metadata+=k.size();
            if(v.size()>32768-metadata){++oversized;return true;}metadata+=v.size();
        }
        for(const auto& t:c.trace){
            if(t.size()>32768-metadata){++oversized;return true;}metadata+=t.size();
        }
        if (out.size() >= limits.candidates) { truncated = true; return false; }
        out.push_back(std::move(c)); return true;
    }
    Batch bound(Batch in) {
        Batch out;
        for (auto& c : in) if (!append(out, std::move(c))) break;
        return out;
    }
};
using Operation = std::function<Batch(Batch, State&)>;
struct Result { Batch candidates; bool truncated; std::size_t oversized; };
inline Result run(const Operation& op, Batch seeds, Limits limits = {}) {
    if (!op || limits.candidates == 0 || limits.text_bytes == 0)
        throw std::invalid_argument("invalid expression run");
    State state{limits};
    auto out = state.bound(op(state.bound(std::move(seeds)), state));
    return {std::move(out), state.truncated, state.oversized};
}
inline Operation compose(std::vector<Operation> stages) {
    return [stages=std::move(stages)](Batch in, State& s) {
        for (const auto& op : stages) in = s.bound(op(std::move(in), s));
        return in;
    };
}
inline Operation branch(std::vector<Operation> alternatives) {
    return [alternatives=std::move(alternatives)](Batch in, State& s) {
        Batch out;
        for (const auto& op : alternatives) {
            auto results = s.bound(op(in, s));
            for (auto& c : results) if (!s.append(out, std::move(c))) return out;
        }
        return out;
    };
}
inline Operation identity() { return [](Batch in, State&) { return in; }; }
inline void changed(Candidate& c, const std::string& id) {
    c.text.clear(); c.invalidate(); c.trace.push_back(id);
}
inline Operation fill(std::string slot, std::vector<std::string> values) {
    return [slot=std::move(slot),values=std::move(values)](Batch in, State& s) {
        Batch out;
        for (const auto& seed : in) for (const auto& value : values) {
            auto c = seed; c.slots[slot] = value; changed(c, "fill:"+slot+"="+value);
            if (!s.append(out, std::move(c))) return out;
        }
        return out;
    };
}
struct Rule { std::string id; Slots match, replace; };
inline Operation rewrite(std::vector<Rule> rules) {
    return [rules=std::move(rules)](Batch in, State& s) {
        Batch out;
        for (const auto& seed : in) for (const auto& rule : rules) {
            bool matches = true;
            for (const auto& [key,value] : rule.match) {
                const auto it = seed.slots.find(key);
                if (it == seed.slots.end() || it->second != value) { matches = false; break; }
            }
            if (!matches) continue;
            auto c = seed;
            for (const auto& [key,value] : rule.replace) c.slots[key] = value;
            changed(c, rule.id);
            if (!s.append(out, std::move(c))) return out;
        }
        return out;
    };
}
struct Part {
    std::string value;
    bool is_slot;
    static Part slot(std::string key) { return {std::move(key), true}; }
    static Part literal(std::string text) { return {std::move(text), false}; }
};
inline Operation realize(std::vector<Part> parts) {
    return [parts=std::move(parts)](Batch in, State& s) {
        Batch out;
        for (auto& c : in) {
            c.text.clear(); c.invalidate();
            bool valid = true;
            for (const auto& part : parts) {
                if (part.is_slot) {
                    auto it = c.slots.find(part.value);
                    if (it == c.slots.end()) { valid = false; break; }
                    c.text += it->second;
                } else c.text += part.value;
                if (c.text.size() > s.limits.text_bytes) { ++s.oversized; valid = false; break; }
            }
            if (valid) {
                c.trace.push_back("realize");
                if (!s.append(out, std::move(c))) break;
            }
        }
        return out;
    };
}
// Join fragments from the same seed; never mix different source records.
inline Operation join(Operation left, Operation right, std::string separator) {
    return [left=std::move(left),right=std::move(right),separator=std::move(separator)](Batch in, State& s) {
        Batch out;
        for (const auto& seed : in) {
            auto a = s.bound(left({seed}, s)); auto b = s.bound(right({seed}, s));
            for (const auto& x : a) for (const auto& y : b) {
                auto c = seed; c.text = x.text + separator + y.text; c.invalidate();
                for (const auto& [k,v] : x.slots) c.slots["left."+k] = v;
                for (const auto& [k,v] : y.slots) c.slots["right."+k] = v;
                c.trace.push_back("join:left"); c.trace.insert(c.trace.end(), x.trace.begin(), x.trace.end());
                c.trace.push_back("join:right"); c.trace.insert(c.trace.end(), y.trace.begin(), y.trace.end());
                if (!s.append(out, std::move(c))) return out;
            }
        }
        return out;
    };
}
inline Operation filter(std::function<bool(const Candidate&)> accept) {
    return [accept=std::move(accept)](Batch in, State&) {
        std::erase_if(in, [&](const Candidate& c) { return !accept(c); }); return in;
    };
}
// Explicit text-only deduplication. Do not apply before provenance-sensitive assessment.
inline Operation unique_text() {
    return [](Batch in, State&) {
        std::set<std::string> seen;
        std::erase_if(in, [&](const Candidate& c) { return !seen.insert(c.text).second; }); return in;
    };
}
// Scorers return integer permille [0,1000]; higher is preferred.
using Metric = std::function<int(const Candidate&)>;
struct WeightedMetric { std::string id; int weight; Metric measure; };
inline Operation assess(std::vector<WeightedMetric> profile) {
    std::set<std::string> ids;
    for (const auto& m : profile) if (m.id.empty() || !m.measure || m.weight < 0 || m.weight > 1000 || !ids.insert(m.id).second)
        throw std::invalid_argument("invalid metric profile");
    if (profile.empty() || std::none_of(profile.begin(),profile.end(),[](const auto& m){return m.weight>0;}))
        throw std::invalid_argument("empty weighted profile");
    return [profile=std::move(profile)](Batch in, State&) {
        for (auto& c : in) {
            c.invalidate(); std::int64_t sum=0, weights=0;
            for (const auto& m : profile) {
                int v=m.measure(c);
                if (v<0 || v>1000) throw std::out_of_range("metric outside permille range");
                c.metrics.emplace(m.id,v); sum += std::int64_t(m.weight)*v; weights += m.weight;
            }
            c.score=static_cast<int>(sum/weights);
        }
        return in;
    };
}
inline Operation select_best(std::size_t count) {
    return [count](Batch in, State&) {
        for (const auto& c : in) if (!c.score) throw std::logic_error("select_best requires assessment");
        std::stable_sort(in.begin(),in.end(),[](const Candidate& a,const Candidate& b){return *a.score>*b.score;});
        if (in.size()>count) in.resize(count);
        return in;
    };
}
// English/ASCII baseline. Unicode-aware tokenization can be injected as a metric.
inline std::vector<std::string> words(const std::string& text) {
    std::vector<std::string> out; std::string token;
    for (unsigned char c : text) {
        if (c>='A' && c<='Z') token+=static_cast<char>(c-'A'+'a');
        else if ((c>='a' && c<='z') || (c>='0' && c<='9')) token+=static_cast<char>(c);
        else if (!token.empty()) { out.push_back(std::move(token)); token.clear(); }
    }
    if (!token.empty()) out.push_back(std::move(token));
    return out;
}
inline int lexical_diversity(const Candidate& c) {
    auto w=words(c.text); if (w.empty()) return 0;
    std::set<std::string> distinct(w.begin(),w.end());
    return static_cast<int>(1000ULL*distinct.size()/w.size());
}
inline int adjacent_variety(const Candidate& c) {
    auto w=words(c.text); if (w.empty()) return 0; if (w.size()==1) return 1000;
    std::size_t distinct=0;
    for (std::size_t i=1;i<w.size();++i) if (w[i]!=w[i-1]) ++distinct;
    return static_cast<int>(1000ULL*distinct/(w.size()-1));
}
inline Metric target_words(std::size_t target) {
    if (!target || target > std::numeric_limits<std::uint64_t>::max()/1000)
        throw std::invalid_argument("invalid word target");
    return [target](const Candidate& c) {
        auto n=words(c.text).size();
        return static_cast<int>(1000ULL*std::min(n,target)/std::max(n,target));
    };
}
inline Metric lexical_coverage(std::set<std::string> required) {
    return [required=std::move(required)](const Candidate& c) {
        if (required.empty()) return 1000;
        const auto w=words(c.text); std::set<std::string> seen(w.begin(),w.end()); std::size_t hits=0;
        for (const auto& term : required) if (seen.contains(term)) ++hits;
        return static_cast<int>(1000ULL*hits/required.size());
    };
}
// Pronunciation-tail keys supplied by the caller, not spelling-based rhyme guesses.
inline Metric end_rhyme(std::string target_tail, Slots pronunciation_tails) {
    return [target_tail=std::move(target_tail),tails=std::move(pronunciation_tails)](const Candidate& c) {
        auto w=words(c.text); if (w.empty()) return 0;
        auto it=tails.find(w.back()); return it!=tails.end() && it->second==target_tail ? 1000 : 0;
    };
}
// Scores adjacent words sharing a caller-supplied initial phoneme key.
inline Metric alliteration(Slots initial_sounds) {
    return [sounds=std::move(initial_sounds)](const Candidate& c) {
        auto w=words(c.text); if (w.size()<2) return 0;
        std::size_t hits=0;
        for (std::size_t i=1;i<w.size();++i) {
            auto a=sounds.find(w[i-1]), b=sounds.find(w[i]);
            if (a!=sounds.end() && b!=sounds.end() && !a->second.empty() && a->second==b->second) ++hits;
        }
        return static_cast<int>(1000ULL*hits/(w.size()-1));
    };
}
// Compare dictionary-provided stress sequence with a target via edit distance.
inline Metric meter(std::string pattern, Slots stress) {
    if (pattern.empty() || pattern.size()>256) throw std::invalid_argument("invalid meter pattern");
    return [pattern=std::move(pattern),stress=std::move(stress)](const Candidate& c) {
        std::string actual;
        for (const auto& w : words(c.text)) {
            auto it=stress.find(w); if (it==stress.end() || it->second.empty()) return 0;
            if (it->second.size()>256-actual.size()) return 0;
            actual+=it->second;
        }
        std::vector<std::size_t> row(pattern.size()+1);
        for (std::size_t j=0;j<row.size();++j) row[j]=j;
        for (std::size_t i=1;i<=actual.size();++i) {
            std::size_t diagonal=row[0]; row[0]=i;
            for (std::size_t j=1;j<row.size();++j) {
                auto previous=row[j];
                row[j]=std::min({row[j]+1,row[j-1]+1,diagonal+(actual[i-1]!=pattern[j-1])});
                diagonal=previous;
            }
        }
        auto length=std::max(actual.size(),pattern.size());
        return static_cast<int>(1000ULL*(length-row.back())/length);
    };
}
} // namespace roots::expression
