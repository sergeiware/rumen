# Chrome Reading List offline fallback gate

**Status:** feasibility evidence passes for the source-pinned synthetic fixtures below. This is
not a decoder, source adapter, or activation decision: the offline fallback remains disabled.

## Scope and evidence

The gate reads only
[`inventory.json`](../../tests/fixtures/chrome_reading_list_offline/inventory.json), whose values
are manually constructed `ReadingListLocal` protobuf wire records. It never locates a Chrome
profile or opens LevelDB. It rejects a fixture that declares a live database requirement or an
unknown storage variant.

Chromium confirms that Reading List writes `ReadingListLocal` with the full URL as its storage ID
([storage implementation](https://github.com/chromium/chromium/blob/main/components/reading_list/core/reading_list_model_storage_impl.cc))
and that the default data key is `reading_list-dt-<id>`
([DataTypeStore implementation](https://github.com/chromium/chromium/blob/main/components/sync/model/blocking_data_type_store_impl.cc)).
The identical local protobuf schema was fetched at these source-pinned release refs:

| Milestone | Chromium ref | Fixture coverage |
| --- | --- | --- |
| 120 | [`120.0.6099.109`](https://raw.githubusercontent.com/chromium/chromium/120.0.6099.109/components/reading_list/core/proto/reading_list.proto) | live `-dt-` key, URL/entry-ID identity, percent-encoded Unicode URL and fragment, `UNREAD`, microsecond timestamps, deletion, and unknown field bytes |
| 130 | [`130.0.6723.91`](https://raw.githubusercontent.com/chromium/chromium/130.0.6723.91/components/reading_list/core/proto/reading_list.proto) | `READ`, title Unicode, an updated timestamp for the same URL, ignored `-md-` metadata, deletion, and unknown field bytes |
| 140 | [`140.0.7339.80`](https://raw.githubusercontent.com/chromium/chromium/140.0.7339.80/components/reading_list/core/proto/reading_list.proto) | `UNSEEN`, Unicode title/URL fragment, deletion, unknown field bytes, and a deliberately truncated protobuf rejection |

`run_offline_fallback_gate()` checks the `reading_list-dt-` key namespace, exact key/entry-ID/proto
URL agreement, title, `UNREAD`/`READ`/`UNSEEN`, nondecreasing microsecond timestamps, updates,
absent deleted keys, percent-decoded Unicode fragments, raw unknown-field retention, and visible
rejection of a truncated protobuf. It reports feasible only for a source-pinned default-storage
fixture; it reports infeasible for a live-LevelDB requirement, an unknown variant, or any mapping
failure. It has no path that can set `fallback_enabled` true.

The current primary connector has no offline source configuration or adapter. Its extension failure
path records a diagnostic and retains its prior acknowledgement, as covered by
`test_worker_when_api_or_native_delivery_fails_then_records_diagnostic_and_preserves_acknowledgement`.

## Admission boundary

A follow-on decoder must preserve unknown protobuf fields and visibly reject corruption, as these
fixtures require. It must not be proposed or enabled until the plan's **Fallback admission** human
gate separately approves it. In particular, these synthetic fixtures do not establish whether a
desktop Reading List uses the account-scoped `A-` store variant or prove safe acquisition of a
closed profile copy; either finding makes this gate infeasible until a new, sanitized fixture and
evidence are reviewed.
