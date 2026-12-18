# HeraldPica Benchmark

Compare recognition errors, rejection thresholds and coverage. The book isolation check flags overlap between evaluation and training records.

Run the metrics on predictions and references with the same sample identifiers. Report the denominator, skipped labels and character matching policy alongside the score.

## Local checks

Use Python 3.11 in a virtual environment. Install NumPy before running the standard library test suite.

```sh
python -m pip install numpy
python -m unittest discover -s tests
```

These checks exercise software behavior. They do not establish production performance.

## License

[Apache License 2.0](LICENSE) applies to the code. External resources are subject to their own terms.

[Explore HeraldPica](https://github.com/HeraldPica/heraldpica)
