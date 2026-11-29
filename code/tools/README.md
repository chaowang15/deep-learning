# Site tools

Run from the repo root. `<site>` is a local build: `jekyll build -d /tmp/site`.

| Script | What it does |
|---|---|
| `resolve_section_links.py <site> */index.md` | Turns `#sec-N` placeholders in links into the real heading anchors. |
| `build_glossary.py <site> [--check]` | Regenerates the table body of `glossary/index.md` from `_data/glossary.yml`, with section-level links. `--check` prints term → heading for review. |
| `check_first_mentions.py [--fix] [post ...]` | Lists first mentions of glossary terms that are neither explained in the post nor linked to their explanation. `--fix` inserts `（见[… 第 N 节](…#sec-N)）`; then build and run `resolve_section_links.py`. |

New post: add its terms to `_data/glossary.yml` (home = the section that explains it), run `check_first_mentions.py`, fix what it reports, then rebuild the glossary.
