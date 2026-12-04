---
title: Contributing & Editing Documentation
description: Maintainer guide for adding guides, updating Mojo API docstrings, customizing the homepage, and previewing the Starlight site locally.
sidebar:
  order: 5
---

Strata's website ([strata-ml.dev](https://strata-ml.dev)) is built with **Astro Starlight** in `website/`, fed by handwritten Markdown guides and auto-generated API reference pages extracted from Mojo docstrings by `scripts/generate_docs.py`.

---

## 1. Repository Layout: Hand-Edited vs. Auto-Generated

| Path | Maintained By | Purpose |
| :--- | :--- | :--- |
| `website/src/content/docs/tutorials/` | **Hand-edited** | Step-by-step lessons (auto-added to sidebar) |
| `website/src/content/docs/how-to/` | **Hand-edited** | Task-oriented recipes & guides (auto-added to sidebar) |
| `website/src/content/docs/explanation/` | **Hand-edited** | Architecture & algorithm deep dives (shown under **Concepts** in sidebar) |
| `website/src/content/docs/index.mdx` | **Hand-edited** | Landing page wrapper |
| `website/src/components/HomePage.astro` | **Hand-edited** | Homepage sections, benchmarks, & module grid |
| `website/src/styles/custom.css` | **Hand-edited** | Obsidian / Flame-Orange theme & homepage CSS |
| `website/src/content/docs/reference/` | **Auto-generated (gitignored)** | Per-module & per-symbol API docs from Mojo source |
| `website/src/data/site-meta.json` | **Auto-generated (gitignored)** | Version, symbol counts, & module cards for the homepage |
| `website/dist/` | **Build output (gitignored)** | Final static HTML, Pagefind search index, & sitemap |

:::caution
Never hand-edit files inside `website/src/content/docs/reference/` or `website/src/data/site-meta.json`. They are overwritten on every docs build and ignored by Git so pull request diffs stay clean.
:::

---

## 2. Adding or Editing Handwritten Guides

Tutorials, How-To guides, and Concepts require **no Python script changes**:

1. Create or edit a `.md` (or `.mdx`) file inside `website/src/content/docs/tutorials/`, `how-to/`, or `explanation/`.
2. Add Starlight YAML frontmatter at the top of the file:

```yaml
---
title: Your Page Title
description: Concise one-sentence summary for search & SEO.
sidebar:
  order: 6
---
```

3. Start the body directly with `## 1. Section` (avoid repeating the top `# Title`, since Starlight renders `title` as the page heading).
4. Use **root-relative links** when cross-referencing other pages (e.g., `/reference/core/`, `/how-to/model_persistence/`, `/explanation/benchmarks/`).
5. Use standard LaTeX math (`$...$` inline and `$$...$$` display) and `:::note` / `:::tip` / `:::caution` callout blocks.

Starlight automatically updates the sidebar navigation, Pagefind full-text search index, and `sitemap-index.xml`.

---

## 3. Documenting New Mojo Estimators & Modules

API reference pages are generated directly from docstrings in `strata/`:

1. Write Google-style docstrings in your `.mojo` file (`Parameters:`, `Args:`, `Attributes:`, `Returns:`, `Raises:`, `Examples:`). Put private helper structs in `_`-prefixed files so the doc generator only emits public APIs.
2. Escape LaTeX backslashes inside Mojo strings (`\\sum`, `\\|w\\|_2`) and avoid raw `||` bars inside descriptions (they break Markdown tables).
3. Register the public `.mojo` file in `MODULE_METADATA` inside [`scripts/generate_docs.py`](https://github.com/ethqnol/strata-mojo/blob/main/scripts/generate_docs.py).
4. Regenerate the API reference Markdown:

```bash
pixi run generate-docs
```

---

## 4. Editing the Homepage & Theme

- **Content & layout**: Edit [`website/src/components/HomePage.astro`](https://github.com/ethqnol/strata-mojo/blob/main/website/src/components/HomePage.astro). The version pill, total API count, and module grid update automatically from `site-meta.json` whenever `generate_docs.py` runs.
- **Colors & styling**: Edit [`website/src/styles/custom.css`](https://github.com/ethqnol/strata-mojo/blob/main/website/src/styles/custom.css).
- **Navigation, custom domain, or head tags**: Edit [`website/astro.config.mjs`](https://github.com/ethqnol/strata-mojo/blob/main/website/astro.config.mjs).

---

## 5. Local Preview & CI Deployment

Starlight uses a dedicated Pixi `docs` environment (`nodejs 22.x LTS`) so default Mojo development environments stay fast and lightweight.

```bash
# First-time setup: install npm dependencies in website/
pixi run -e docs website-install

# Generate API reference Markdown and start hot-reloading dev server
pixi run -e docs serve-docs

# Run full production build (outputs website/dist/)
pixi run -e docs build-docs
```

On every pull request, GitHub Actions runs `pixi run generate-docs` and `astro build` to verify zero broken Markdown, KaTeX, or internal links. Merges to `main` automatically deploy to **`https://strata-ml.dev`** via GitHub Pages (with legacy `#hash` URLs automatically redirected to their new routes).
