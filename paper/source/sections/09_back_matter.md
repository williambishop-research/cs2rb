## Data and code availability

The archive at [https://doi.org/10.5281/zenodo.22970588](https://doi.org/10.5281/zenodo.22970588), which always leads to its newest version, holds the state tables of the corpus and the holdout, and the predictions of the models in the tables of this paper for the periods on which they were scored, under CC BY 4.0. These include the runs of version 1.0, with validation predictions for its main fits only, and the additional fits of version 1.2. This paper is under CC BY 4.0 as well. The repository [https://github.com/williambishop-research/cs2rb](https://github.com/williambishop-research/cs2rb) contains the code of all versions under the MIT licence, the match and round metadata, the partitions, the bombsite geometry, the protocol note (`benchmark/v1_1/PROTOCOL_v1.1.md`), the marked data faults (`evidence/`), the search logs and the result files (`results/`). The raw recordings, the position files made from them, the match list behind Table E2 and the predictions of the fits made in the review of version 1.0 (Sections 4.5 and 5.4) are not released.

The main result can be recomputed from the archived predictions without fitting a model. A new fit on another system does not reproduce the reported one exactly (Appendix D), and Section 5.7 shows what this means for the main result. A build script writes the results in this paper from the result files, while constants of the design and numbers from other studies are entered by hand (`paper/source/`).

## Acknowledgements

Generative AI tools assisted with software development, analysis and editing, including the review of version 1.0, the reanalysis and the version 1.2 audit. The author reviewed the work and is responsible for all analyses, results, references and text.

## References

{{t:references}}
