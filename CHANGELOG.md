# Changelog

All notable changes to this project are documented here. The file is maintained by
[release-please](https://github.com/googleapis/release-please) from
[Conventional Commits](https://www.conventionalcommits.org/); do not edit it by hand.

## [0.24.0](https://github.com/davidgraymi/neural-cost/compare/v0.23.0...v0.24.0) (2026-12-09)


### Features

* add neural-cost doctor to catch setup problems ([#202](https://github.com/davidgraymi/neural-cost/issues/202)) ([600ae54](https://github.com/davidgraymi/neural-cost/commit/600ae54871178e33b90df4a22387a5eaa2c0b5d6))
* export reports to Perfetto, TensorBoard, Weights & Biases and MLflow ([#201](https://github.com/davidgraymi/neural-cost/issues/201)) ([1862dce](https://github.com/davidgraymi/neural-cost/commit/1862dce5151defa407171e11960e4c5ddc42e937))
* make every warning and error name its fix ([#203](https://github.com/davidgraymi/neural-cost/issues/203)) ([062378c](https://github.com/davidgraymi/neural-cost/commit/062378cb879cb108fc9484d18892d9e991c09c87))
* project the roofline bound across hardware and batch sizes with what_if ([#206](https://github.com/davidgraymi/neural-cost/issues/206)) ([e3e1dec](https://github.com/davidgraymi/neural-cost/commit/e3e1dece0289e269e82a9ea6b78ff50991db658a))
* pytest plugin for performance budgets ([#207](https://github.com/davidgraymi/neural-cost/issues/207)) ([8086d86](https://github.com/davidgraymi/neural-cost/commit/8086d8655a52562fcc3961f6fe827b8b17084d5e))

## [0.23.0](https://github.com/davidgraymi/neural-cost/compare/v0.22.2...v0.23.0) (2026-12-07)


### Features

* profile a model in one call with nc.profile(model, x) ([#197](https://github.com/davidgraymi/neural-cost/issues/197)) ([f434465](https://github.com/davidgraymi/neural-cost/commit/f434465e2531c973df9be74d8085b91288af90f4)), closes [#180](https://github.com/davidgraymi/neural-cost/issues/180)
* save reports and compare two runs with neural-cost diff ([#199](https://github.com/davidgraymi/neural-cost/issues/199)) ([81d96bc](https://github.com/davidgraymi/neural-cost/commit/81d96bc2b3c01a0f27175455a5532f75ba0f2c4d)), closes [#182](https://github.com/davidgraymi/neural-cost/issues/182)
* show reports as rich HTML in Jupyter and Colab ([#198](https://github.com/davidgraymi/neural-cost/issues/198)) ([7e7c373](https://github.com/davidgraymi/neural-cost/commit/7e7c3733f8830a5370645a4e24144c11d68a607a))


### Bug Fixes

* record a weighted custom Keras layer once when the model is not built yet ([#194](https://github.com/davidgraymi/neural-cost/issues/194)) ([beb4ffd](https://github.com/davidgraymi/neural-cost/commit/beb4ffdc42353f5fe82ef82f4902b3809764bdb0)), closes [#192](https://github.com/davidgraymi/neural-cost/issues/192)
* write null instead of NaN for non-finite numbers in ValidationReport.to_json ([#193](https://github.com/davidgraymi/neural-cost/issues/193)) ([8ad2e84](https://github.com/davidgraymi/neural-cost/commit/8ad2e849cbc699e415e8e09c0d89789ae60955f6)), closes [#191](https://github.com/davidgraymi/neural-cost/issues/191)

## [0.22.2](https://github.com/davidgraymi/neural-cost/compare/v0.22.1...v0.22.2) (2026-12-06)


### Bug Fixes

* count parameters used outside known layers in the PyTorch FX and TensorFlow adapters ([#176](https://github.com/davidgraymi/neural-cost/issues/176)) ([0f67605](https://github.com/davidgraymi/neural-cost/commit/0f67605e07e00ed823d9ad0612d30c9419de7c3f)), closes [#153](https://github.com/davidgraymi/neural-cost/issues/153)
* count the model weights in PyTorch CPU peak memory when the benchmarked function is a closure ([#175](https://github.com/davidgraymi/neural-cost/issues/175)) ([01f9fa9](https://github.com/davidgraymi/neural-cost/commit/01f9fa9ab88266894e365ceff0c733d7351d2ac3)), closes [#150](https://github.com/davidgraymi/neural-cost/issues/150)
* report MPS GPU time instead of profiler host time as device time ([#174](https://github.com/davidgraymi/neural-cost/issues/174)) ([b6dddcb](https://github.com/davidgraymi/neural-cost/commit/b6dddcb0645509fbaa43fda1fc0fad967ee459e9)), closes [#151](https://github.com/davidgraymi/neural-cost/issues/151)

## [0.22.1](https://github.com/davidgraymi/neural-cost/compare/v0.22.0...v0.22.1) (2026-12-06)


### Bug Fixes

* count JAX memory traffic at the same granularity as PyTorch and TensorFlow ([#158](https://github.com/davidgraymi/neural-cost/issues/158)) ([4efa324](https://github.com/davidgraymi/neural-cost/commit/4efa3241fb5bf8d92bc71b508a583649d7ad3254)), closes [#148](https://github.com/davidgraymi/neural-cost/issues/148)


### Documentation

* add tutorials for LLM decode speed and gap attribution, with Colab notebooks ([#172](https://github.com/davidgraymi/neural-cost/issues/172)) ([25c0ab6](https://github.com/davidgraymi/neural-cost/commit/25c0ab691db7edd478926f5573b09449c86e27bc))
* move the docs to Zensical and organize the pages by Diátaxis ([#168](https://github.com/davidgraymi/neural-cost/issues/168)) ([1bda527](https://github.com/davidgraymi/neural-cost/commit/1bda527032f563044092d44e494f3a0de5fa13ff)), closes [#162](https://github.com/davidgraymi/neural-cost/issues/162)
* shorten the README to a 30-second quickstart and organise the docs with Diátaxis ([#161](https://github.com/davidgraymi/neural-cost/issues/161)) ([311e9c0](https://github.com/davidgraymi/neural-cost/commit/311e9c01540ff8c1746e6bfaadeb5a3750ddf4db))
* split pages that mix tutorial, how-to, reference and explanation ([#169](https://github.com/davidgraymi/neural-cost/issues/169)) ([579f884](https://github.com/davidgraymi/neural-cost/commit/579f8843c377a5c5b207d8f1425fd79992bb45f8)), closes [#163](https://github.com/davidgraymi/neural-cost/issues/163)
* standardize docstrings and generate the API reference ([#171](https://github.com/davidgraymi/neural-cost/issues/171)) ([a8bec20](https://github.com/davidgraymi/neural-cost/commit/a8bec20f7c0159b9a2259086a3810ddfbc0d17de)), closes [#164](https://github.com/davidgraymi/neural-cost/issues/164)

## [0.22.0](https://github.com/davidgraymi/neural-cost/compare/v0.21.1...v0.22.0) (2026-12-03)


### Features

* measure memory bandwidth and FLOP/s on each device ([#144](https://github.com/davidgraymi/neural-cost/issues/144)) ([98e1dd9](https://github.com/davidgraymi/neural-cost/commit/98e1dd9390521a15db53af7534342d9b986b410c)), closes [#123](https://github.com/davidgraymi/neural-cost/issues/123)


### Bug Fixes

* measure peak memory on MPS and mark unmeasured cases in the report ([#141](https://github.com/davidgraymi/neural-cost/issues/141)) ([b905730](https://github.com/davidgraymi/neural-cost/commit/b905730433b54d7c02bdf2cf5b1456854fff923b)), closes [#122](https://github.com/davidgraymi/neural-cost/issues/122)
* measure TensorFlow CPU peak memory with the BFC allocator ([#147](https://github.com/davidgraymi/neural-cost/issues/147)) ([e210740](https://github.com/davidgraymi/neural-cost/commit/e210740569fdf0674e4e231098d3eeac858516e1)), closes [#143](https://github.com/davidgraymi/neural-cost/issues/143)

## [0.21.1](https://github.com/davidgraymi/neural-cost/compare/v0.21.0...v0.21.1) (2026-12-01)


### Documentation

* cite the unified-runner Apple M3 results ([#129](https://github.com/davidgraymi/neural-cost/issues/129)) ([4dfeb59](https://github.com/davidgraymi/neural-cost/commit/4dfeb59a0e505685a8a89b0d44ea68989a96c3d1))
* point the Documentation links at the docs website ([#125](https://github.com/davidgraymi/neural-cost/issues/125)) ([6c085bd](https://github.com/davidgraymi/neural-cost/commit/6c085bdd79531cee30a5fab6d0e08aca0a6da78d))

## [0.21.0](https://github.com/davidgraymi/neural-cost/compare/v0.20.0...v0.21.0) (2026-11-30)


### Features

* **benchmarks:** run every benchmark through one harness and one command ([#106](https://github.com/davidgraymi/neural-cost/issues/106)) ([a1d38a2](https://github.com/davidgraymi/neural-cost/commit/a1d38a25451ad7d5f6271baccd7f8c7dd3be8497))


### Documentation

* anchor the changelog intro above release entries ([853e7c1](https://github.com/davidgraymi/neural-cost/commit/853e7c1a424c7119c30875b61f8aa5a14e4ce10f))

## [0.20.0](https://github.com/davidgraymi/neural-cost/releases/tag/v0.20.0) and earlier

These releases predate this changelog; their notes are on the
[GitHub releases page](https://github.com/davidgraymi/neural-cost/releases).
