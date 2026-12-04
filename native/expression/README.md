# Roots Expression

Dependency-free C++20 building blocks for deterministic composition and assessment of writing. The library is header-only, with CMake target `roots::expression`. It has no model, network, or runtime dependencies.

## Build and verify

From the repository root:

```sh
cmake -S native/expression -B build/expression
cmake --build build/expression --config Release
ctest --test-dir build/expression -C Release --output-on-failure
```

Embed with `add_subdirectory(native/expression)` and `target_link_libraries(your_target PRIVATE roots::expression)`. Set `ROOTS_EXPRESSION_TESTS=OFF` when embedding without tests. Android consumers can include the header or link the interface target; a JNI/C ABI is not yet implemented.

## Example

```cpp
#include <roots/expression.hpp>
using namespace roots::expression;

Candidate seed;
seed.slots = {{"subject", "The sun"}, {"verb", "disappeared behind"}, {"object", "the clouds"}};

auto poetic = rewrite({
    {"agency-inversion", {{"subject", "The sun"}},
        {{"subject", "The clouds"}, {"verb", "swallowed"}, {"object", "the sun"}}},
    {"personification", {{"subject", "The sun"}}, {{"verb", "retreated behind"}}}
});
auto sentence = realize({Part::slot("subject"), Part::literal(" "),
    Part::slot("verb"), Part::literal(" "), Part::slot("object"), Part::literal(".")});
auto pipeline = compose({
    branch({identity(), poetic}),
    sentence,
    assess({{"brevity", 3, target_words(5)}, {"variety", 1, lexical_diversity}}),
    select_best(3)
});
auto result = run(pipeline, {seed});
// result.candidates.front().text == "The clouds swallowed the sun."
```

## Primitives

- `compose` sequences operations; `branch` explores alternatives; `join` combines two fragments derived from the same seed. These can be nested.
- `fill` enumerates slot values; `rewrite` expands candidates using explicit match/replace rules; `realize` renders explicit literal/slot parts. A missing slot or unmatched rewrite produces no candidate; include `identity()` in a branch if retaining the original is desired.
- `filter` applies an arbitrary predicate; `unique_text` deduplicates by text only, retaining the first candidate. Avoid deduplication before provenance-sensitive assessment.
- `assess` accepts weighted metrics with integer permille scores, and `select_best` ranks them with stable ties. Built-ins include lexical variety, adjacent repetition avoidance, target word count, lexical coverage, dictionary-backed end rhyme, phonetic alliteration and stress-pattern matching (edit distance).
- Add custom operations with `Operation = std::function<Batch(Batch, State&)>` and custom scorers with `Metric = std::function<int(const Candidate&)>`. Call `State::append` while expanding candidates; invalidate scores if text or meaning changes.

## Execution semantics

Candidate order is deterministic for fixed seed data, operation order, resource versions and deterministic callbacks. Candidate count and realized text bytes are bounded; branch and expansion order determines which candidates survive truncation (not a global optimum). `Result::truncated` reports candidate-budget truncation and `oversized` counts rejected oversized text. Custom operations are trusted C++ callbacks, not sandboxed; they must bound their own internal computation and allocations. The input record and rules are not a full semantic graph. `Candidate::trace` records applied operations, and joins retain namespaced fragment slots. This is diagnostic provenance, not a cryptographic or serialized replay record.

The baseline tokenizer handles ASCII letters/digits, not Unicode or multilingual morphology. Realization uses caller-provided inflected phrases; it does not infer agreement or grammar. Rhyme, alliteration and meter require caller-supplied pronunciation/stress data (one pronunciation per word); missing dictionary entries reduce scores. Lexical coverage is not semantic fidelity, and no included metric determines factual correctness or literary merit. These are deliberately replaceable pieces.

## Integration direction

Keep this reusable library independent of Roots services. A later native host adapter can accept authorized Axon requests containing an expression graph, a versioned allowlisted operation recipe and bounded resource references. Lily can provide associations and lexicons; Astro can budget execution; Honey can supply preferences; Lotus can retain candidates and trace. Serialize the recipe and resources rather than attempting to serialize C++ callbacks. Do not execute untrusted callbacks or transmit private experience data without authorization. This change does not yet add mesh routing, learned models, resource packs, a C ABI, P/Invoke or JNI bindings.
