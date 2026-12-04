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

## Semantic recipes and linguistic resources (v1)

The new `<roots/linguistics.hpp>` and `<roots/recipe.hpp>` layers add a typed agent–predicate–patient event frame, a versioned lexical relationship graph, explicit inflection tables, associative and figurative transformations, bounded beam search, and serializable composition trees. The original general-purpose callback API remains available for arbitrary C++ operations.

### Execute a recipe

```cpp
#include <roots/recipe.hpp>
using namespace roots::expression;
Resources resources{sample_lexicon(), {}};
EventFrame frame{"cloud","hide","sun"};
Recipe recipe{"seq",{"4"},{
    {"associate",{"action","metaphor","8"},{}},
    {"realize",{},{}},
    {"assess",{"imagery=4","anchors=1"},{}},
    {"best",{"2"},{}}
}};
auto serialized = write_recipe(recipe);
auto result = execute_recipe(resources, parse_recipe(serialized), frame);
```

`sample_lexicon()` contains a deliberately tiny demonstration resource, not a pretrained language model. The example produces candidates such as "The cloud swallows the sun." A figurative substitution marks the candidate as figurative, retains source roles, and leaves a transformation trace. A synonym edge is a lexical relationship, not proof that two sentences are semantically equivalent.

The `RXR1` recipe format is a canonical LF-delimited prefix tree, with tab-separated fields. `seq N` and `branch N` have N child nodes; `join separator` has two children; `beam width N` has N child stages. A beam stage must produce assessed candidates. It expands each parent individually, sorts by score, eliminates duplicate semantic/text states and retains a bounded beam. Stable ordering breaks ties. A beam is a heuristic search, not a guarantee of globally optimal writing.

Leaves: `identity`, `associate role relation limit`, `blend relation limit`, `invert`, `det role article`, `realize`, `literal_only`, `unique`, `assess metric=weight ...`, `best N`. The allowlisted metric IDs are `anchors`, `imagery`, `emotion:TARGET` (-1000..1000), `length:N`, `variety`, `adjacent`, `rhyme:WORD`, `alliteration`, `meter:0101...`. Rhyme, alliteration, meter require a pronunciation resource. Scores are integer permille. Frame metrics aggregate over joined leaf fragments; transform frames before joining. See `examples/poetry.rxr` and `examples/frame.rxf`.

Resource packs are operator-provisioned, tab-separated `RXL1 VERSION` files. A lexeme row provides ID, lemma, POS (n/v/a/r), plural, third-person, past, domain, emotion (-1000..1000), imagery (0..1000); a link row provides from-ID, relation, to-ID. All linked IDs must exist. See `examples/lexicon.tsv`. Inflections and optional articles are explicitly supplied; this realizer supports simple English transitive declaratives in present or past tense, including subject number and irregular past forms. It does not parse arbitrary text or solve general grammar.

`import_wordnet_synsets` reads Princeton WordNet data files and preserves sense IDs and within-synset synonym links. It does not import the full WordNet pointer graph, resolve word senses, or infer inflections. `set_inflections` attaches explicit forms. `read_cmudict` parses pronunciation, rhyme tail and binary stress from CMUdict text. These are importers, not bundled datasets. Users must provision appropriately licensed resources. The sample pack includes illustrative hand-authored emotion and imagery features, not trained scores.

`PreferenceProfile::prefer` adjusts metric weights using an explicit preferred/rejected candidate pair with matching assessment features. It is an initial deterministic Honey learning primitive, not a trained literary critic. Persist the returned weights as an assessment recipe using `write_recipe(profile.assessment())`. There is not yet automatic feedback collection or a persistent Honey service.

### Native and Axon execution

CMake now builds a shared C ABI library, `roots_expression_runtime`, in addition to the header-only interface. `rx_run_v1` accepts counted UTF-8 recipe, frame and expected resource version, returns a bounded JSON result with text, slots, feature scores and traces, and must be freed with `rx_free_v1`. See `include/roots/expression_runtime.h`. The native ABI caps the input recipe at 32 KiB, the candidate batch at 32, the realized text at 2048 bytes, the abstract work budget at 20,000 units, and the output at about 64 KiB. Local operator resources may be provisioned before process startup via `ROOTS_EXPRESSION_LEXICON` and `ROOTS_EXPRESSION_CMUDICT`. The operator must version both together; the version is a declared ID, not a cryptographic hash. No network request can choose a local path.

On Windows build with:
```cmd
cmake -S native/expression -B build/expression
cmake --build build/expression --config Release
ctest --test-dir build/expression -C Release --output-on-failure
dotnet build src/Wds.Roots.Host -c Release
copy /Y build\expression\Release\roots_expression_runtime.dll src\Wds.Roots.Host\bin\Release\net9.0\
```

On Linux place the built `libroots_expression_runtime.so` beside the host assembly. Restart the host after installing or changing its locally provisioned resources. Native and managed build checks are configured in `.github/workflows/roots-expression.yml`.

The existing local host cognitive route group gains `POST /lotus/cognitive/expression` (relative to the existing route prefix) with JSON `recipe`, `frame`, `resourceVersion`, optional `target`. Example values: `frame = "RXF1\\tcloud\\thide\\tsun\\tpresent\\tsingular\\tsingular"` (actual tab characters after JSON decoding); `recipe` is the contents of poetry.rxr; `resourceVersion = "roots-demo-en/1"`. Omit target for a local execution; supply a private bound peer identity for Axon routing. The expression capability uses the existing authenticated private Axon transport and a new `lotus.expression.compose.v1` operation. Inbound remote requests require an explicit compute grant, Astro CPU admission and a final recheck before replying. Remote callers cannot forward a request to another peer. The adapter does not add a new listener, public encounter route, Android UI, automatic provider discovery or a peer marketplace. Cancelled requests are checked before and after native execution; native work is bounded but not cooperatively interrupted mid-operation.

These additions are a foundation for micro-cognition compositions rather than a claim of fully autonomous writing. Future integrations should add broad lexical/semantic resource packs, sense disambiguation and semantic graphs beyond transitive frames, cross-language grammar, version/content hashes, persistent Honey feedback, Android bindings and end-to-end peer tests.

## Android workspace and existing writing (v2)

Open **Expression** from the Roots stream. The app starts in local-only mode; choose an authenticated bound desktop Axon explicitly if you want remote execution. The workspace has a structured frame editor, an editable RXR1 recipe, compose and assess modes, preset selection, local recipe persistence, per-candidate scores, provenance and copying. In compose mode, explicitly prefer one candidate over another to adjust shared metric weights and save the updated recipe. This is local pairwise feedback, not a global Honey training service. It does not retain input writing or generated candidates in its recipe store.

Android JNI is packaged as `libroots_expression_runtime.so` and calls the same C ABI as desktop. The separate `native/android-runtime` CMake wrapper builds the expression runtime independently in both cached-brain and full-native modes. The existing brain CMake hash is unchanged. The protocol-only Gradle profile still skips all native code. The normal Windows `launch.cmd` builds and stages the optional desktop provider without requiring an extra install command.

`RXT1\nTEXT` is a new input alongside `RXF1` frames. Native text analysis accepts up to 2048 UTF-8 bytes and supports text metrics such as `variety`, `adjacent`, `bigrams`, length, and (where locally provisioned) pronunciation features. It rejects semantic frame transforms and semantic metrics on raw text; the tokenizer is still English/ASCII-oriented. The UI does not claim to understand arbitrary writing or grade artistic quality. Native candidate metadata now has explicit slot, provenance and byte bounds.

Remote Android requests use the existing private Axon and Encounter REP/2 TLS routes, including the existing reverse control transport when appropriate. Owner-paired Encounter requests use transcript-bound pairing proofs and Astro CPU admission, with authorization rechecked before returning results. Unpaired knowledge-only Encounters cannot execute expression work. This branch does not add a standalone network listener. The device must select the same declared resource version as the host; the Android local runtime starts with the built-in demonstration lexicon. General semantic analysis remains future work.

The workflow additionally compiles the Java workspace in the Android protocol profile, builds the independent ARM64 NDK library, and runs host JVM JNI contract checks on Windows/Linux. These checks are not substitutes for APK installation or a real device-to-desktop mesh integration test.

### Import local linguistic resources on Android

In Expression, choose **Import local linguistic resources**. Select one RXL1 lexicon TSV (up to 32 MiB) and optionally one CMUdict pronunciation file (up to 8 MiB) together in the system picker. The native runtime validates the pack before the app atomically stores it privately; imported resources remain cached in an immutable native handle and are not transmitted to remote Axons. The application remembers the resource version and uses it for local execution. Select **Reset local resources** to restore the demonstration lexicon. No storage permission beyond access to the selected documents is needed.

The resource version is a caller-assigned compatibility ID and must cover the lexicon and pronunciation content together. Assign a fresh ID after changes. The built-in ID `roots-demo-en/1` is reserved. Full licensed datasets are not distributed in the APK. WordNet data files need conversion into RXL1 (using the lexical importer and explicit inflection/relationship data); CMUdict text can be supplied directly. The Android C ABI pack calls are local-only, not network operations. The JNI ABI is now 2.

## Default English dictionary and variation browsing (v3)

Normal Android builds and Windows `launch.cmd` now provision the same
`roots-wordnet30-cmudict/1` resource using `scripts/Prepare-ExpressionResources.py`.
Python 3 (standard library only) is required on the build machine; set
`ROOTS_PYTHON` to an interpreter path if necessary. The first build downloads
pinned SHA-256-verified WordNet 3.0 and CMUdict sources; subsequent builds use
the verified local cache. Runtime composition is offline. Both license
notices accompany the generated assets. Android packages the resources as
assets and parses them once when Expression is used; the desktop host lazily
loads the identical staged pack. Explicit custom imports still take precedence
on Android, and reset restores the packaged English pack.

The pack contains actual WordNet noun and verb index lemmas, projected onto
bounded first-ranked-sense synonym and related-concept edges. This is not the
complete sense-level WordNet graph: adjective/adverb entries, cross-POS
relations and word-sense disambiguation are future work. Inflections use
WordNet exception information plus regular rules and a common-irregular
table; multiword expressions and less common irregular forms can still need
correction. WordNet does not supply emotional or imagery scores, so these
features are neutral in this pack rather than invented. CMUdict supplies real
phonetic features. No runtime LLM or word lookup service is required.

Enter ordinary base-form English nouns and verbs (or explicit IDs); lookup
is case-insensitive and treats spaces and underscores alike. Unknown words
now report the specific missing role. The new default recipe explores actual
synonym and associated-concept paths independently for subject, action and
object. Related-concept substitutions are exploratory/figurative, not
guaranteed paraphrases. Some verb senses may not accept a direct object.
The `explore COUNT PAGE` operation selects successive pages of the
deterministically ranked candidate pool; **Explore variations** increments
PAGE, wraps when exhausted, and keeps the recipe reproducible. If the pool
contains only one page, it will repeat rather than fabricate additional
candidates. The original demo is still available for protocol tests and
custom recipes.

The CI workflow includes a smoke test against the actual downloaded resource
and the Android asset-generation task. On Linux the resource can be generated
manually using:

```sh
python3 scripts/Prepare-ExpressionResources.py --output build/english-resources --cache build/expression-resources-cache
```

The resource identity names the pinned source versions and converter format;
changing the projection or data requires a new resource version.

## Original works from lexical roots (v4)

The original-work recipe in `examples/tweet-originals.rxr` accepts `RXT1`
text. It is deliberately not a paraphrase generator. New reusable operations:

- `roots` finds a primary noun/verb lexical hypothesis and optional object,
  using WordNet noun/verb lookup, inflections and local word-order evidence.
  It does not claim to be a full dependency parser or sense disambiguator.
- `grow ROLE RELATION COUNT VARIATION` expands a root independently with
  bounded WordNet associated/synonym links or an authored cross-domain image
  palette. The trace distinguishes actual lexical relationships from palette
  choices. COUNT is 1–6 and VARIATION is 0–1,000,000.
- `express STYLE VARIATION` realizes a new figurative work from the roots
  and grown concepts. Styles are metaphor, personification, contrast,
  aphorism and wit; each has alternative rhetorical constructions.
- `assess` can use `root_echo`, `creative_novelty`, and `creative_sound`
  (phonetic echoes from CMUdict when present) alongside existing metrics.

The five-branch composition applies different growth and assessment paths,
then selects one work per branch. Its input, resource pack and variation
produce deterministic replay. These are creative candidates, not assertions
about the post's author or verified measurements of artistic quality. Inputs
without identifiable noun/verb roots return no candidates instead of invented
roots. The first version is English-only and uses limited rhetorical forms.

In Android, long-press a structurally recognized X post body when X emits
its accessibility long-click event, or tap/hold the small ✦ beside the post
when the available margin permits. The feature can be disabled in X overlay
settings. The panel presents five original works, their roots and grown
concepts, individual copy actions and a new variation action. It dismisses
on scroll, loss of the foreground X window or consent, and screen lock/off.
It uses only local Expression execution; non-English posts need an already
prepared English translation. No new remote request or automatic publication
is performed. The Expression workspace also has a text-to-original-works
mode for inspecting or editing the same recipes.

### X post operations independent of translation presentation

Expression now consumes its own foreground post-body snapshot, including
already-localized, quoted, short, and structurally recognized longer posts.
It does not use the translation compositor's eight-body limit, translation
language ranking, emotion eligibility, or knowledge retention setting.
Every recognized visible text body gets a conspicuous ✦ action: a gutter or
free card strip when possible, otherwise a small corner action at the body.
Only the action consumes touches; the rest of the post remains interactive.
The same original-work recipes execute only after a user selects a post.
For a non-English body the operation reuses cached English text or requests
local PLaMo translation of a bounded excerpt if the local model is installed.
No remote translation is initiated by Expression. The X settings diagnostics
report expression action and recognized-body counts and window errors.

### X scene stability and post boundaries

Idle recovery checks foreground/window identity and settings rather than
periodically invalidating a healthy accessibility cache or rebuilding its
rendered scene. Actual content changes, motion and application navigation
still trigger measured scans. A failed stationary scan may retain the last
verified positions briefly (under 800 ms), never across known invalidation,
motion, lock or a different foreground application. Expression controls now
require explicit tweet text, structural post/quote/reply evidence, or a
verified opened-post detail context. Generic recycler rows, author matches,
and ambiguous conversation titles are not post evidence. Recognized private
message screens/roles and selected Messages navigation override any positive
post evidence. The rule is conservative on X versions with incomplete
accessibility semantics. 


### Generated experimental word lists

In Android Expression, **Generate word list & run** indexes the installed RXL1 dictionary (normally WordNet 3.0), selects up to 12 distinct single-word noun lemmas and up to 12 verb lemmas with Java SecureRandom, shuffles them, displays the raw input, and passes it to the existing original-works recipe. There are no authored experiment vocabulary lists, themes or fixed word pairings. Imported dictionaries are supported; the index is invalidated when the pack changes. The demo-only build requires a real dictionary import for this feature. Remote execution uses the locally installed dictionary of the selected version. The native root extraction and expression operations remain unchanged. Explore variations reuses the displayed input; custom original-works recipes are preserved.
