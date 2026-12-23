(building-the-docs)=
# Building the documentation

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
open docs/_build/html/index.html
```

## The two executed notebooks

`docs/tutorials/` symlinks two notebooks from `notebooks/`, and they are
**executed at build time** so that the rendered output cannot go stale. That
needs the generated tables, so set `$CALIMA_MODEL_DATA` (or run
`calima-export`) before building. Execution results are cached by notebook
content in `docs/_build/.jupyter_cache`, so an unchanged notebook is not
re-run.

The two RAMSES post-processing notebooks are *not* executed: they need
multi-GB simulation snapshots that only you have. They live under
`docs/tutorials/rendered/` with their outputs committed, and
`nb_execution_excludepatterns` covers that whole directory rather than naming
files, so a typo cannot fall through to trying to execute them.

:::{warning}
Do not set `MPLBACKEND=Agg` in the environment or in `conf.py`. myst-nb
executes notebooks in a subprocess kernel that inherits the environment, and
with that variable set the inline backend's automatic figure display never
runs — every figure silently disappears, with no warning and no error.
`conf.py` calls `matplotlib.use("Agg")` instead, which affects only the Sphinx
process.
:::

## The warning budget

The build is not run with `-W`. Around sixty docstring warnings remain, from
reStructuredText that predates there being any documentation build: literal
blocks missing their `::`, unpaired `*` from ASCII multiplication, and block
quotes without a trailing blank line. Fixing them all is a separate job.

Instead, `docs/warning-budget.txt` holds a single number and CI fails if the
count exceeds it. The budget can only ratchet down: when you fix a batch, lower
the file. It currently sits a couple above the measured count (65), because
intersphinx fetches ten inventories over the network and a failure adds a
warning that has nothing to do with the change under test. Measure with a *clean* build, because Sphinx does not re-emit
warnings for pages it takes from the doctree cache:

```bash
sphinx-build -b html -E --keep-going -w /tmp/w.txt docs docs/_build/html
grep -cE 'WARNING|ERROR' /tmp/w.txt
```

`-n` (nitpicky) is deliberately not used. It adds several hundred
"reference target not found" warnings for numpydoc *prose* types — `ndarray`,
`shape`, `array_like` — which are English, not importable objects. Broken
`{doc}` and `{ref}` links are reported without it.

## Regenerating the napoleon section list

`napoleon_custom_sections` in `conf.py` lists every non-standard dashed heading
that occurs in a docstring, so that autodoc renders it instead of raising
"Unexpected section title". To regenerate after adding docstrings:

```bash
python - <<'PY'
import pathlib, re, collections
STD = {"Parameters","Returns","Yields","Receives","Other Parameters","Raises",
       "Warns","Warnings","See Also","Notes","References","Examples","Example",
       "Attributes","Methods"}
c = collections.Counter()
for p in pathlib.Path("src/pycalima").rglob("*.py"):
    L = p.read_text(errors="ignore").splitlines()
    for i in range(len(L) - 1):
        a, b = L[i].strip(), L[i + 1].strip()
        if b and set(b) == {"-"} and abs(len(b) - len(a)) <= 2 and a not in STD \
           and re.fullmatch(r"[A-Za-z][A-Za-z0-9 _()/,.:%-]*", a):
            c[a] += 1
for k, v in c.most_common():
    print(f'    "{k}",' + (f'  # x{v}' if v > 1 else ''))
PY
```

## Why the API reference is hand-listed

`sphinx-apidoc` and `autosummary --recursive` are both wrong here. Thirteen of
eighteen `__init__.py` files are empty, so package-level introspection yields
nothing; and discovery pulls in the 29 figure scripts and 12 exporters, one of
which prints to stdout at import. Each `docs/api/*.md` therefore names its
modules explicitly. Adding a physics module is a one-line edit; adding a script
needs no edit, because {doc}`/reference/scripts` picks it up automatically.

## Physics documentation conventions

The narrative physics pages (`docs/physics/`) follow eight conventions
(`docs/conf.py` and `docs/_static/custom.css` support #2, #3, #6, and #7):

1. **Name the code CALIMA:** Refer to the model and code in prose as **CALIMA**
   (keeping `pycalima.pahchem` or `pycalima.gsd` only for Python module paths).
2. **Numbered, hyperlinkable equations:** Give every substantive display equation
   an explicit MyST label `(eq-<topic>-<name>)` on the closing `$$` line — e.g.
   `$$ E = h\nu $$ (eq-pah-photon)` — and cite it via `` {eq}`eq-...` ``
   (rendered as `Eq. (N)` via `math_eqref_format`; note that `amsmath`
   `\begin{equation}` environments do not take MyST trailing labels).
3. **Clickable per-page BibTeX references:** Cite literature using
   `` {cite:t}`<prefix>-<Key>` `` and `` {cite:p}`<prefix>-<Key>` `` (where
   `<prefix>` matches the page's `<slug>`) backed by a per-page `## References`
   directive at the bottom of the page:

   ````markdown
   ## References

   ```{bibliography}
   :filter: docname in docnames
   :keyprefix: <slug>-
   :labelprefix: <slug>-
   ```
   ````

   Citation links render in steel/sky blue (`--calima-cite`) to distinguish them
   from amber/gold internal CALIMA cross-references, while `:keyprefix:` avoids
   duplicate-citation conflicts with the global `:all:` bibliography and
   `:labelprefix:` keeps page-local `[<slug>-1]` labels distinct from `[1]` in
   `bibliography.md` (an unprefixed cite silently links to the global page).
4. **Define every equation term:** Define all symbols immediately where they
   first appear, or cross-reference `{ref}` / `{eq}` where they were defined on
   an earlier page and briefly remind the reader.
5. **No symbol overloading:** Do not reuse the same symbol for distinct quantities
   within a topic (e.g., keep statistical degeneracy distinct from cross section
   $\sigma$).
6. **Three semantic callout boxes** (using ```` ```{admonition} Title ````):
   - `:class: calima-choice` (amber accent): non-standard choices, calibrated
     parameters, and ad-hoc shifts, contrasted explicitly against the literature;
   - `:class: calima-open` (crimson accent): open questions and missing lab or
     observational data (`U#`) surfaced inline where they affect the model;
   - `:class: calima-extra` (teal accent): self-contained background theory
     (e.g., RRKM theory, TD-DFT setups) that enriches understanding without
     breaking the main derivation.
7. **Numbered figures and tables (`numfig`):** Give tables `:name: tbl-...`
   inside `:::{table} Caption` (use colon fences `:::` rather than backtick
   fences whenever the caption contains inline code backticks, because
   CommonMark forbids backticks in backtick-fence info strings) and give figures
   both a caption and `:name: fig-...`, then cite them via `{numref}`. Captions
   render automatically in a smaller, italic style with bold numbering.
8. **Per-topic validation section:** Close each topic page with a `## Validation`
   section anchoring model choices against experiments, quantum chemistry, or
   astronomical observations.
