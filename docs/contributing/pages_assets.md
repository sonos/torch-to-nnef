# Versioned documentation assets

GitHub Pages hosts all documentation versions from `gh-pages`. Demo WASM
binaries are shared by content, while HTML pages and JavaScript loaders keep
their existing versioned paths. A loader always refers to the SHA-256 hash of
the exact binary shipped with that documentation version. Identical binaries
share a URL; changed binaries get a new URL. JavaScript and WASM are never
mixed across versions.

The publishing workflow builds with `mike` locally, then runs
`.github/scripts/deduplicate_pages.py` against the complete publishing tree
before pushing. Shared binaries remain committed to `gh-pages` under
`shared-assets/<sha256>.wasm`; no external hosting is involved. The accompanying
`wasm-manifest.json` records each original path, hash, and byte size. Existing
shared binaries are retained on subsequent releases.
If a later build removes or renames a loader, its old manifest mapping is
marked retired and its payload remains available and hash-checked. A returning
loader must pin the original payload or ship a new binary to migrate.

The migration only rewrites recognized wasm-bindgen `new URL(...,
import.meta.url)` expressions. It rejects unfamiliar loaders or additional
references, including references inside the loader itself, before removing
the original binaries. It checks payload hashes,
verifies unrelated files remain unchanged, and counts version aliases as
copies when enforcing a 900 MB publication budget. Each documentation PR runs
the migration against the existing published versions as well as unit tests.

Historical page URLs, demo HTML, JavaScript module paths, and the `latest`
alias remain unchanged. The raw `.wasm` download URLs change; GitHub Pages
cannot provide HTTP redirects for these binary paths. A browser holding an
old cached loader may need a reload when the migration first goes live.
Images, source downloads, source maps, and other assets are retained at their
original paths. They are much smaller and may have references outside the
demo loaders; this migration does not remove them to gain marginal savings.

## Compact an existing site

After merging the workflow change, run **Deploy T2N docs** on `main` with
`compact_only` enabled. This skips rebuilding release documentation, compacts
the existing `gh-pages` tree, validates it, and pushes the result. The subsequent
GitHub Pages build publishes that tree. Verify the Pages deployment finishes,
the support table is current, and the historical demos still load.

For an offline rehearsal, extract a `git archive origin/gh-pages` into an empty
directory and run:

```sh
python .github/scripts/deduplicate_pages.py /path/to/site --site-prefix /torch-to-nnef/
```

The script prints the before/after byte totals and verification counts. Run it
only on a disposable directory or worktree: validation failures prevent the
workflow from pushing, but a size-budget failure can leave local changes.
