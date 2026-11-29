# Paper

[Read the paper](paper.pdf) · [Title page](titlepage.pdf) · [LaTeX source](source/manuscript.tex)

**Crowded Execution under Singular Price Impact**  
Letao (Theodore) Ouyang · Author manuscript, working draft · November 2026

The paper is formatted as a manuscript for *Mathematical Finance*: double-spaced with one-inch margins, a separate
title page, author–date citations with an APA-style reference list, and the appendices after the references. It has
eight sections and three appendices: the game and its equilibrium (Section 2), the family of equilibrium measures and
the cost of trading (Section 3), the power kernel (Section 4), the price path (Section 5), coordination (Section 6),
the singular game as a limit of regularized games (Section 7), a conclusion, and the proofs not given in the text
(Appendices A to C).

## Build

Install [Tectonic](https://tectonic-typesetting.github.io/), then run from the repository root:

```bash
tectonic -X compile paper/source/manuscript.tex --outdir paper/source/build
tectonic -X compile paper/source/titlepage.tex --outdir paper/source/build
```

The rebuilt files are written to `paper/source/build/`. Tectonic downloads its TeX dependencies on the first build.
A Tectonic build was checked on Windows.

## Source files

| File | Contents |
| --- | --- |
| `manuscript.tex` | The main text file: title, abstract, keywords, practitioner points, Sections 1 to 8, acknowledgments and statements, references, Appendices A to C |
| `titlepage.tex` | The title page: title, running title, author, affiliation, correspondence, acknowledgments |
| `figures/` | The four figures, as PDF |

## Cite

```bibtex
@unpublished{ouyang2026crowded,
  author = {Ouyang, Letao (Theodore)},
  title = {Crowded Execution under Singular Price Impact},
  year = {2026},
  note = {Author manuscript, working draft}
}
```
