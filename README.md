# silentcv

A benchmark of computer vision pipelines that fail silently: the code runs without errors, but
accuracy is quietly wrong. Work in progress. There are no benchmark tasks or results yet.

## Check the setup

Needs Docker and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

## Licence

[MIT](LICENSE)
