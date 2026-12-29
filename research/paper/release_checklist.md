# Remaining limitations and approval checklist

This is a local review candidate. No remote push, release, upload or DOI deposit
is part of the revision.

* **Scope.** Restricted within-paper evaluation, complete body-text annotation
  requirement, one tokenizer, one prompt and one generation run. No claims about
  unanswerable questions, full benchmark standing or other model families.
* **Interpretation.** Token overlap and parsed polarity are incomplete measures
  of semantic correctness. Missing-judgment bounds address unresolved outputs
  only. Neither accepted judge decisions nor post hoc error categories received
  human validation. Paper bootstrap intervals omit model and provider variation.
* **Reproducibility.** Public aggregate tables permit consistency checks. The
  raw evidence-bearing rankings, model outputs and journals are local only.
  Review licensing, request metadata, redaction and redistribution permissions
  before deciding whether to share any per-question artifact. A separate
  de-identified score file could enable future independent resampling.
* **Deferred work.** Assess tokenizer variants on new validation data, compare
  passage selection policies, collect blinded human support judgments and
  replicate the exploratory contrasts on independent data.
* **Before making the repository public.** Confirm the author-approved draft,
  repository license, third-party attribution and any institutional disclosure
  requirements. Review repository history and Git author metadata separately
  for private contact details or credentials. Omitting contact information from
  the manuscript does not redact Git history. No history rewrite was attempted.
