# Contributing

Contributions of new platforms, detectors, policies, tasks and datasets are welcome — see [`docs/EXTENDING.md`](docs/EXTENDING.md).

* Install with `pip install -e ".[all]"` and run `pytest` and `make verify` before opening a pull request.
* Changes to the event, verdict, timing or replay rules change the protocol version; describe them in the pull request and update `docs/PROTOCOL.md`.
* New results must include their raw logs and a `platform.yaml` card and must pass `jade validate`.
