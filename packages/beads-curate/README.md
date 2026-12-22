# beads-curate

A deterministic curation check for [Beads](https://github.com/steveyegge/beads) issue stores. It
finds duplicates, related issues and likely parent epics before an issue is filed, and sweeps a
whole store for the same problems. It makes no LLM call and has no runtime dependencies beyond
the Python standard library and the `bd` CLI.

## Check one proposed item

```sh
beads-curate check --json --item item.json --beads-dir path/to/repo
```

`item.json` holds the proposed issue:

```json
{"title": "Fix login redirect loop", "body": "...", "urls": ["https://example.com/a"],
 "labels": [], "type": "task"}
```

The inventory comes from the store's `bd list --json` output (open and closed issues), or from a
snapshot file passed with `--inventory` in the form `{"store", "checked_at", "complete", "issues"}`.

The command prints one `curation-check/1` object (schema in
`src/beads_curate/schemas/curation-check-1.schema.json`) and exits with the verdict:

| Exit | Verdict | Meaning |
|---|---|---|
| 0 | `create` | Nothing matches; file the item |
| 3 | `append_to_existing` | An issue with the same canonical source URL, or the same title and body, exists; `duplicate_of` names it |
| 4 | `review` | Near duplicates, or two or more epics tie as the likely parent |
| 5 | `unavailable` | The inventory is missing, incomplete or stale, or the identity adapter failed. Never file on this verdict |
| 2 | | Usage error |

Findings are `exact_url_duplicate`, `exact_content_duplicate`, `near_duplicate` (Jaccard token
similarity, with its score), `suggested_relates_to`, `suggested_parent` and `missing_sections`.
`missing_sections` never changes the verdict. A `suggested_parent` finding is a suggestion only:
no caller sets a parent from it without a confirmed proposal.

## Sweep a store

```sh
beads-curate sweep --beads-dir path/to/repo          # dry run
beads-curate sweep --beads-dir path/to/repo --apply  # write
```

The sweep composes `bd duplicates --json`, `bd find-duplicates --method mechanical --json` and
`bd lint --json` with the same URL identity and parent rules. With `--apply` it sets the
`findings` of each open issue's `curation` metadata block (schema `curation/1`, JSON Schema in
`src/beads_curate/schemas/curation-1.schema.json`) to the findings that hold now, so a finding
whose cause is gone is removed. A finding whose kind and target are listed in the block's
`dismissed` array is never added again. The sweep leaves `proposals`, `history` and `dismissed`
as they are, adds or removes the `curation:review` label to match, and changes no other field.
A second run over unchanged inputs writes nothing. If any `bd` command fails or prints
unparsable JSON, the sweep exits 1 and writes nothing.

The block is public wherever the store is published, so every string in it is checked before a
write: no host names, filesystem paths or `@`-qualified names, and every actor is one of the
fixed principals `ai:curation-pass`, `ai:curation-evaluator`, `check:beads-curate` and
`human:owner`.

## URL identity

`beads_curate.identity.IdentityPort` turns a URL into an identity key. The default folds the
scheme, a leading `www.`, a trailing slash and common tracking parameters, and keeps every other
path and query difference. A caller with its own canonicalization passes its own port to
`beads_curate.check(...)`; a port that raises makes the verdict `unavailable`.

## Configuration

Copy `config.example.toml` and pass it with `--config`. It sets the thresholds, the candidate
cap, the anchor-term count for parent suggestions, the inventory age limit, the metadata keys
that hold an issue's source URL, the tracking parameters, the sections `missing_sections`
requires per issue type, and extra terms the privacy check refuses.
