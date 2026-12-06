# Release notes and provenance

- Final MIC performance: recomputed from the archived final frozen test and validation prediction files after verifying the test archive integrity record. The archived evaluation uses combined binary labels. Duplicate shared positives were checked for label and decision agreement, then counted once using the archived reporting rule. The final architecture and epoch records were extracted from the final locked archive and the selected configuration grid. The MIC training adapter is newly written from the archived training routines. The source-only toxicity method files are copied from the finalized toxicity archive.
- Toxicity OOF performance: recomputed from archived outer prediction scores for the selected fixed structures and the full inner selection procedure. Historical test performance was recomputed from the separate historical ROC archive. Differences at the last reported digits relative to the archived summaries reflect use of the serialized scores rather than substitution of the older summary values.
- No private data file is copied. No new score, synthetic data, target-matching adjustment, or test-based threshold optimization is introduced. The aggregate test and validation values may be independently verified from the released counts and curve coordinates, but underlying individual predictions are not available publicly.
- The archived test used MIC4 cutoff 0.5. An earlier reference to 0.86 was not the cutoff in the executed frozen evaluation. Do not change the released test values or threshold to match an earlier target.
- The original generator implementation and MD simulation input data remain unavailable. Version 2 adds a new LSTM reconstruction based on Supporting Information Section 1.5, not the recovered historical training code. The historical library count is documented as a reported reference only. See `generator/README.md` for implementation choices and limitations. The final source-only toxicity workflow needs separately authorized descriptor and training inputs. No claim of exact numerical reproduction from retraining is made.
- A static check for private sequence literals and direct local paths is a disclosure-minimization step, not a guarantee against all membership inference or other indirect disclosure. If exact aggregate curves are themselves restricted, remove the curve files and retain approved summary metrics only.

## Version 2.1

- Public dataset statistics use only aggregate binary classes. Source-specific breakdowns and dataset assembly parameters are not included. The local refit adapter accepts prepared partitions and, where required, the original checkpoint-selection subset. No model was retrained and no historical evaluation value was changed. Detailed provenance must remain accurately documented in the research methods and available for authorized review; binary negative labels do not necessarily establish experimentally verified inactivity.

## Version 2.2

- Adds `docs/DATASET_CONSTRUCTION.md` and a README link to document the preparation protocol, aggregate counts and limitations. Updates the file allowlist and integrity manifest. All model source files, configurations, and seven evaluation CSV files are byte-identical to version 2.1. No training, prediction or dataset reconstruction was performed. No sequence-level records, model checkpoints or source-specific negative-class details were added.

## Publication checklist

1. Obtain coauthor and institutional approval for public release and select an approved license.
2. Confirm that the manuscript uses the same evaluation protocol and the executed cutoff for each model.
3. Run `python audit_release.py` in the clean release directory before publishing. Run the figure workflow in a separate output directory if you want the clean audit to remain valid.
4. Initialize a new repository using only this directory. Never initialize Git in the original research workspace. The allowlist in `.gitignore` prevents accidental staging of unlisted files in a fresh repository; it does not remove files already tracked or previously committed.
5. Do not upload the original data archives, weight files, private logs, generated library, or the candidate identity mapping. Do not add these files using forced staging. Review `git diff --cached --stat` and `git ls-files` before pushing.
6. Before submission, reconcile the manuscript classifier metrics with the frozen results in this release and confirm the Prior/Agent description against the actual historical generator procedure. Earlier manuscript versions contain different classifier metrics and earlier discussions described a non-RL generator. Do not silently substitute either evaluation protocol or implementation.
7. If you edit the release, review the changes and regenerate the public manifest intentionally. Do not claim that the original trained weights, full training data, or original generator code are open when they are not.
