# Android interface localization

## One English source of truth

`android/contextual-overlay/src/main/res/values/roots_ui_catalog.xml` is the
canonical catalog for application-owned interface text. It includes labels,
section descriptions, detailed instructions, dialog text, accessibility
strings, and parameterized status messages. Use `getString(R.string.KEY)` or
a resource ID for Android dialog buttons. Use positional format parameters
(`%1$s`, `%2$s`, etc.) in complete sentences. Keep code, protocol names,
identifiers, source text, user inputs, and model prompts out of UI translation.

Android's standard `res/values-*` directories remain the runtime
translations. These have no inference or network dependency. Device/app
locale chooses the resources; untranslated keys fall back to English.
Android 13+ exposes all 43 configured variants in app language settings.
The overlay content translation target remains independently selectable.

## Review all translations together

From the repository root:

```cmd
python scripts/check-android-locales.py --csv localization-review.csv --report-only
python scripts/check-android-locales.py --locale ja --missing --source-audit
```

The CSV is a single editable review matrix: one key per row, source locations,
English text, each locale's actual resource value and its status. Missing cells
are blank, never populated with an English fallback. The checker also detects
duplicate or obsolete keys, blank text, undefined references, and changed
printf placeholders. Identical text is flagged for review, not necessarily an
error (for example, model names). The default strict check exits nonzero
until all locale resources are present and their format contracts match.
`--source-audit` reports potential residual raw display literals; it is a
heuristic and does not prove dynamic diagnostics or provider messages are
fully localized.

Current coverage: 85 common labels, section subtitles, and detailed help
strings in every locale, including scheduling, overlay behavior, model
acceleration, phone/desktop intelligence, FunctionGemma, element-flow,
and Mesh receiving/listening. The master has more strings than each locale:
advanced controls, consent and sharing dialogs, errors, status reports, and
record actions still need translation/review. No English fallback is counted
as completed translation. Drafts are not native-speaker certified.

## Optional local batch translation

Use the existing desktop PLaMo 3 server, already running on loopback port
8081, without changing the pinned model or native runtime:

```cmd
python scripts/fill-android-locales.py --locale ja --dry-run
python scripts/fill-android-locales.py --locale all
```

This generates resumable review XML under `localization/android-drafts/`;
it does not modify the APK resources by default. It rejects empty results,
English echoes of longer sentences, altered positional placeholders and
changed command names/URLs. It skips sensitive privacy/sharing/consent/terms
strings by default. Use `--include-sensitive` only to create drafts for human
review. After reviewing and editing draft XML, explicitly apply:

```cmd
python scripts/fill-android-locales.py --locale all --apply-reviewed
python scripts/check-android-locales.py --csv localization-review.csv
```

Use `--include-sensitive` with the apply command only after reviewing those
strings. Existing translated resources are never overwritten. The model is
not needed for Android startup or normal UI usage. Full Android resource
compilation, layout/RTL testing, and native-speaker review remain required.

## Stable-ID batch workflow

The maintained 43-locale round-trip workflow is documented in [localization/android/README.md](../localization/android/README.md). The master catalog now has 665 IDs. The eight expanded locales have 394 resource entries each; French has 665. Remaining cells can be drafted through the existing local PLaMo service with `translate-android-ui.cmd`. The default run does not apply translations. Return the single JSONL result for review.
