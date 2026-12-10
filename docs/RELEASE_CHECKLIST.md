# Code preparation and release status

Completed in this preparation:

- Corrected repository URL and added software/article citation metadata.
- Preserved the root GPLv3 text; documented the conflicting upstream MIT
  metadata without asserting a definitive GPL version grant.
- Added third-party notices, file comparison and modification notices; collected
  direct and nested component license texts with paths, sources and hashes.
- Declared missing runtime dependencies and recorded reference-environment
  constraints without modifying the installed research environment.
- Added portable H/SE benchmark templates and explicit structure-level split
  generation; historical configuration differences are documented.
- Added continuation/spectrum CLI, selected paper plotting sources and small
  C60 plotting tables; the synthetic NNLS/QP check verifies objective agreement.
- Added Git-aware export review with size/data/credential checks.

Publication inputs still required:

- Confirm the intended HamGNN grant with the upstream rights holder (GPL text
  versus MIT metadata, and version scope).
- Verify historical vendored revisions, nested source terms and any applicable
  historical NOTICE obligations; see THIRD_PARTY_NOTICES.md.
- Validate a clean environment installation; the existing-environment runtime
  smoke check does not establish that independently.
- Publish the separate checkpoint/reference-data record and insert its DOI.
- Review the final GitHub commit, choose the release tag, deposit that exact
  version in Zenodo, then insert the software DOI. No DOI is fabricated here.

Use `python scripts/export_release.py --report PATH --output NEW_DIRECTORY`
to create an audited source snapshot without initializing or changing Git in
the working research directory. The export review does not replace a human
review of files and attribution before publication.
