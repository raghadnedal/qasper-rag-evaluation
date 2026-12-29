# Security and data handling

The two publication checks in README.md run offline. They require no API keys,
datasets or model weights. The supplementary scripts and original experiment
code have different requirements. Review each entry point before using it.

## Historical dependencies

The experiment used Transformers 5.15.0. PyPI lists
[GHSA-p9cj-vqc4-6qf6](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6)
against that version. The advisory concerns the Transformers serving feature.
The evaluation loads models locally and does not launch this server. Do not use
the historical environment to serve models. The advisory lists 5.25.0 as the
patched version. Check current advisories before any new environment and
revalidate compatibility separately. No patched model run has been evaluated.

The optional requirements.txt covers data analysis and figures only. Historical
versions in the reproduction guide document the study and are not an installation
recommendation. Advisory checks of direct packages do not establish the safety of
transitive dependencies. Use isolated environments and trusted model sources.

## Research entry points

- Keep credentials outside Git. Use short-lived, spending-limited credentials
  only for deliberately authorized online work. Never upload a working research
  folder wholesale. Ignore rules do not protect files forcibly added to Git.
- Generation commands with online or execution flags can send questions and
  passages to OpenRouter and model providers and charge the account. The prompt
  text is untrusted input. Do not include confidential documents or credentials.
- Data preparation and indexing may download large files or overwrite derived
  files. Operate in a separate checkout and preserve original results.
- SHA256SUMS checks tracked content other than the manifest itself. It catches
  drift but is not a signature. Review the source of each checkout independently.

## Release checks and reporting

The initial snapshot was assembled from selected committed research paths.
No application configuration, experiment logs or private author email are
required. A default Gitleaks scan identified the public BGE tokenizer revision
in research/qasper/preparation.json. It matches the recorded checkpoint hash
identifier in the freeze file. No blanket pattern exclusions are configured.

For a suspected exposure, avoid posting sensitive material in issues. Use a
private reporting channel if available. Revoke or rotate exposed credentials
before addressing repository history.

The Gitleaks configuration permits only the exact public revision value at its
specific report path. Other lines in that report are still scanned. The
publication check also verifies local Markdown targets, tracked file sizes,
Python syntax and JSON parsing. It does not scan custom scripts for all possible
vulnerabilities or certify third-party services. Review security updates before
reusing the historical research environment.
