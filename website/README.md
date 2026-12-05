# neural-cost landing page

Astro site for the landing page at <https://davidmgray.com/neural-cost/>. The
documentation is a separate [Zensical](https://zensical.org/) site, built from `docs/`
and `zensical.toml` at the repository root (see the *Documentation* section of
`docs/contributing.md`).

`.github/workflows/pages.yml` builds both and publishes them as one GitHub Pages site,
with the docs under `/neural-cost/docs/`. It deploys with each release, from the release
tag, once the package is on PyPI, so the site always matches the released version. Pull
requests that touch `website/`, `docs/` or `zensical.toml` build it without deploying.
To deploy a fix between releases, run the *Pages* workflow by hand from `main`
(Actions > Pages > Run workflow).

```bash
cd website
npm ci
npm run dev      # http://localhost:4321/neural-cost/
npm run build    # writes website/dist/
```

Link to docs pages with `url("docs/<section>/<page>/")`, for example
`url("docs/how-to/hardware/")`. Pages live only in `src/pages/` as `.astro` files.
