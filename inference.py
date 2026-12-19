"""Apply fixed overlap or frozen judge to an unlabeled template without reading gold."""

import argparse

from grader import build, predict, read, render, write

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("template")
    p.add_argument("output")
    p.add_argument("--judge")
    a = p.parse_args()
    rows = read(a.template)
    X = build(rows, a.judge)
    values = predict({}, {}, X, "judge" if a.judge else "overlap", 40, 0, 0)
    write(a.output, render(rows, values))
