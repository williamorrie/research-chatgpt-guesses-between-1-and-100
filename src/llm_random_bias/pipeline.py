"""Convenience entry point — run the full post-collection pipeline.

Runs clean -> transform -> stats in sequence on the committed raw dataset. If a
stage's input file is missing, that stage raises SystemExit, which halts the
pipeline cleanly.

Run with:  uv run python -m llm_random_bias.pipeline
"""

from llm_random_bias import clean, stats, transform


def main() -> None:
    stages = (
        ("clean", clean.main),
        ("transform", transform.main),
        ("stats", stats.main),
    )
    for name, stage_main in stages:
        print(f"\n{'=' * 48}\n=== {name}\n{'=' * 48}")
        stage_main()


if __name__ == "__main__":
    main()
