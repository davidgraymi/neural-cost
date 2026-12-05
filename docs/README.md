# neural-cost website

Astro site published to GitHub Pages at <https://davidmgray.com/neural-cost/> by
`.github/workflows/pages.yml`. It deploys with each release, from the release tag,
once the package is on PyPI, so the site always matches the released version. Pull
requests that touch `docs/` build it without deploying. To deploy a docs fix between
releases, run the *Pages* workflow by hand from `main` (Actions > Pages > Run workflow).

```bash
cd docs
npm ci
npm run dev      # http://localhost:4321/neural-cost/
npm run build    # writes docs/dist/
```

## Adding a page

Create a Markdown file in `src/content/docs/`. Its file name becomes the URL
(`src/content/docs/foo.md` is served at `/neural-cost/docs/foo/`) and the
frontmatter places it in the sidebar:

```yaml
---
title: "Page title"
description: "One sentence shown under the title and in search results."
section: "How-to guides"   # Tutorials | How-to guides | Reference | Explanation
order: 7            # position within the section
---
```

The sections follow [Diátaxis](https://diataxis.fr/). Give each page one job:

| Section | The reader wants to | Write |
|---|---|---|
| Tutorials | learn by doing | one guided path with output at each step |
| How-to guides | finish a task | the steps, assuming they know the basics |
| Reference | look something up | complete, neutral facts |
| Explanation | understand why | background, trade-offs and limits |

Search is built by [Pagefind](https://pagefind.app/) after `astro build`, so it works in
`npm run build && npm run preview` but not in `npm run dev`.

Use `##` and `###` headings; they feed the "On this page" table of contents.
Link between pages with relative URLs such as `../attribution/`. Other pages
(not docs) go in `src/pages/` as `.astro` files.
