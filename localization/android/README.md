# Android localization round trip

The permanent ID of every displayed catalog item is its Android resource name
(e.g. `roots_ui_model_unloaded`). Never assign identity using a line number.
The canonical English source remains native Android XML:

`android/contextual-overlay/src/main/res/values/roots_ui_catalog.xml`

The checked-in `localization/android/catalog.json` mirrors the master with 665
IDs, 13 editable sections and all 43 locale-folder mappings. Run
`translate-android-ui.cmd sync` after changing English or adding resources.
A changed English string retains its ID and marks existing translations stale
until the reviewed replacement is imported. New IDs are discovered from the
master; section assignments can be edited in the JSON catalog. Do not reuse an
ID for a different semantic element.

## Generate the file

Start the existing pinned desktop PLaMo service on 127.0.0.1:8081 as usual.
No model upgrade, model download or runtime modification is performed.

```cmd
translate-android-ui.cmd
```

This creates and incrementally fills
`localization/android/translations.jsonl`. All 42 non-English locales are
considered in catalog-row order, skipping existing structurally valid current
translations. English is the source. Each cell is a separate PLaMo target
request, submitted concurrently up to the running llama-server's slot count.
Slots are continuously refilled; one slow language does not block other slots.
The native /completion endpoint uses n_predict=-1 (EOS or stop delimiters,
no fixed output cap) and prompt caching. Context remains finite.
The result is one portable file. Ctrl+C and rerun to resume.

### Faster batch server (optional)

The runner detects slots through /props or /slots. It never restarts or
upgrades your server. To increase actual GPU parallelism, stop your existing
Roots host normally, then in its launch terminal:

```cmd
set ROOTS_PLAMO_PARALLEL=8
set ROOTS_PLAMO_CONTEXT_PER_SLOT=8192
launch.cmd
```

Run `translate-android-ui.cmd` in another terminal. This starts the same
pinned model with 8 continuous-batching slots and 65,536 total context tokens,
targeting 8,192 per slot. KV-cache memory grows with context and slots.
If VRAM is tight, start with 4 slots. No environment variables are required
for ordinary launch. Externally managed servers must be configured separately.
Use `--workers 4` to reserve some slots for other users, or `--timeout 1800`
for slow responses. The old JSONL file is compatible and is not regenerated;
already accepted cells are skipped and failed cells are retried.

For a quick trial or replacement of only one section:

```cmd
translate-android-ui.cmd run --locale ja --section settings --limit 20 --output localization/android/japanese-settings.jsonl
translate-android-ui.cmd run --locale ja --section settings --replace-existing --output localization/android/japanese-settings-revision.jsonl
```

Run `export` instead of `run` to prepare a job without contacting PLaMo.
Use a new output name for a new job; `export --overwrite` explicitly
replaces a previous job. A run skips completed results and retries failed
cells. The JSONL records carry stable ID, section, English source, source
SHA-256, positional placeholders, Java/XML references, language, exact
destination Android XML file, original destination value, and draft result.
Existing English values and translations are never changed by a run.

## Return the result

Send the single JSONL file for review. A dry-run import checks source hash,
destination and previous value before any resource update:

```cmd
translate-android-ui.cmd import
```

After review, `import --apply` installs eligible drafts. Add
`--accept-review` only after reviewing the sensitive or unchanged-text
results. Use `--replace-existing` to explicitly approve overwriting existing
non-stale values. For existing translations the importer changes the
matching string in its current resource file; missing strings go into
`roots_ui_batch_<section>.xml` in their native locale folder. It does not
touch other keys, captured text, identifiers, protocol messages, or model
prompts. Changed English or concurrently edited destinations are rejected.
For source changes, regenerate a new job with the same IDs.

```cmd
python scripts/check-android-locales.py --csv localization-review.csv --report-only
```

Structural checks do not establish translation accuracy or on-device layout
quality. Privacy disclosures and sharing/security text are marked for human
review; untranslated or failed cells are not silently populated with English.
