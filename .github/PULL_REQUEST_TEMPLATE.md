## Summary

- What changed and why.

## Checks

- [ ] Every commit includes a `Signed-off-by` line matching its author (`git commit -s`, DCO 1.1).
- [ ] `make lint` and `make test` pass.
- [ ] `make build` and `make smoke` pass (never `swift build` alone).
- [ ] `make docs` run if CLI flags, help text or settings changed.
- [ ] Correctness checks in `docs/technical/correctness.md` pass if model output could change.
- [ ] No prompt, image or answer content is logged or written outside the cache directory.
- [ ] Documentation updated (`docs/` for user behaviour, `docs/reference/` for contracts, `docs/technical/` for internals).
