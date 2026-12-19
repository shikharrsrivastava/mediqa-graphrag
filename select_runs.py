"""Select a complete prediction per language, with template alignment checks."""

import argparse

from grader import axes, digest, group, index, read, render, write


def select(template, english, chinese):
    target = index(template)
    result = {}
    for lang, rows in [("en", english), ("zh", chinese)]:
        ratings = index(rows)
        if ratings.keys() != target.keys():
            raise ValueError("Prediction keys differ from template")
        for k, r in ratings.items():
            if k[1] != lang:
                continue
            v = r["value"]
            if type(v) not in [int, float] or not 0 <= v <= 1:
                raise ValueError("Invalid rating")
            if result.setdefault(k[:-1], v) != v:
                raise ValueError("Inconsistent rater copies")
        for m in axes(lang):
            values = [v for k, v in result.items() if k[1] == lang and k[4] == m]
            if len(set(values)) < 2:
                raise ValueError(f"Empty or constant axis: {lang} {m}")
            groups = group([k for k in result if k[1] == lang and k[4] == m])
            if all(len({result[k] for k in g}) == 1 for g in groups.values()):
                raise ValueError(f"No relative ranking: {lang} {m}")
    return render(template, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("template", "english", "chinese", "out"):
        p.add_argument(name)
    args = p.parse_args()
    result = select(*[read(f) for f in (args.template, args.english, args.chinese)])
    write(args.out, result)
    print("Rows", len(result), "SHA256", digest(args.out))
