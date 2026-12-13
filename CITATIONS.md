# References

The [Lean model](Lean/README.md) and [Go reaction enumerator](semantics/v1/reconciled.go)
use the four models in [Eshuis (2009)](https://doi.org/10.1016/j.scico.2008.09.001).
The [results table](Lean/README.md#results) distinguishes the statements
formalized from Sect. 5 from variants with revised assumptions.

```bibtex
@article{eshuis2009reconciling,
  author  = {Rik Eshuis},
  title   = {Reconciling statechart semantics},
  journal = {Science of Computer Programming},
  year    = {2009},
  volume  = {74},
  number  = {3},
  pages   = {65--99},
  doi     = {10.1016/j.scico.2008.09.001}
}
```

## Background

[Harel (1987)](https://doi.org/10.1016/0167-6423%2887%2990035-9)
introduces hierarchy, orthogonal regions and broadcast communication.
[Harel and Naamad (1996)](https://doi.org/10.1145/235321.235322)
describe the STATEMATE tool's execution rules.
[Von der Beeck (1994)](https://doi.org/10.1007/3-540-58468-4_163)
compares variants of the formalism.

```bibtex
@article{harel1987statecharts,
  author  = {David Harel},
  title   = {Statecharts: A visual formalism for complex systems},
  journal = {Science of Computer Programming},
  year    = {1987},
  volume  = {8},
  number  = {3},
  pages   = {231--274},
  doi     = {10.1016/0167-6423(87)90035-9}
}

@article{harel1996statemate,
  author  = {David Harel and Amnon Naamad},
  title   = {The {STATEMATE} semantics of statecharts},
  journal = {ACM Transactions on Software Engineering and Methodology},
  year    = {1996},
  volume  = {5},
  number  = {4},
  pages   = {293--333},
  doi     = {10.1145/235321.235322}
}

@inproceedings{von1994comparison,
  author    = {von der Beeck, Michael},
  title     = {A comparison of {Statecharts} variants},
  booktitle = {Formal Techniques in Real-Time and Fault-Tolerant Systems},
  year      = {1994},
  series    = {Lecture Notes in Computer Science},
  volume    = {863},
  pages     = {128--148},
  doi       = {10.1007/3-540-58468-4_163}
}
```

The [Go runtime](FORMAL_SEMANTICS.md) borrows transition selection and
run-to-completion rules from [W3C SCXML 1.0](https://www.w3.org/TR/scxml/).
The runtime also supports joins and explicit numeric priorities.

## Citing this repository

[CITATION.cff](CITATION.cff) gives the software citation. Include the
commit from `git rev-parse HEAD` so readers can recover the definitions
and proofs you used. Record the toolchains from [lean-toolchain](lean-toolchain)
and [go.mod](go.mod) as applicable.
