# Contributing

Thanks for your interest in this research project.

## Workflow

This project uses [uv](https://docs.astral.sh/uv/) exclusively — no `pip`, no
manual `venv` activation.

```sh
uv sync          # create the environment from the locked dependencies
```

## Before opening a pull request

Run all checks locally:

```sh
uv run ruff check .      # lint
uv run ruff format .     # format
uv run mypy src          # type-check
uv run pytest            # tests
```

## Guidelines

- **Reproducibility is the priority.** Any change to the data pipeline must keep
  both reproduction paths in the README working.
- **Commit `uv.lock`** whenever dependencies change (`uv add` / `uv remove`).
- **Never commit secrets.** `.env` is git-ignored; document new variables in
  `.env.example`.
- New data-processing logic should come with a test in `tests/`.
