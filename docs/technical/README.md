# Technical documentation

Start with [architecture](architecture.md) to follow a request through the daemon. For everyday use, see the [user index](../README.md). Exact public contracts live in the [reference](../reference/README.md).

- [Architecture](architecture.md): the parts of the daemon, the source files, and the design decisions behind them.
- [mlx-swift-lm](mlx-swift-lm.md): why the daemon uses it, and which of its building blocks matter.
- [Models and memory](models-and-memory.md): the machines, the development models, and how attention and recurrent layers shape the cache.
- [Correctness checks](correctness.md): how to show that a change does not change the model's output.
- [Development](development.md): building, testing, linting, and the comparison tools.
- [Performance](performance.md): measurements of speed, memory and start-up, and the engine decision they support.

[Plans](../plans/README.md) track unfinished work separately from available behaviour.
