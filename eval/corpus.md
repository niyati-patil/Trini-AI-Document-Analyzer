# Evaluation corpus

Licenses checked 2026-11-15 against each publisher's own page. This is a careful
practical check, not legal advice. PDFs live in `.tmp_uploads/` (gitignored) and are
never committed.

**Pinecone `source` string:** the legacy app stores `str(Path(".tmp_uploads") / <file>)`.
On Windows this is `.tmp_uploads\<file>`. The legacy eval adapter rebuilds this string
from the file name below, and validates that vectors exist for it before any run.

## Summary

| Key | File | Pages | Domain | License | Category |
|---|---|---|---|---|---|
| `medpalm` | `medpalm.pdf` | 28 | Healthcare | CC BY 4.0 | 1 |
| `fed-fsr-2025-11` | `fed-fsr-2025-11.pdf` | 75 | Finance | Public domain (US Federal Reserve Board) | 1 |
| `finllm-overview` | `finllm-overview.pdf` | 37 | Finance | CC BY 4.0 | 1 |
| `cdc-mmwr-glp1` | `cdc-mmwr-glp1.pdf` | pending download | Healthcare | Public domain (CDC MMWR) | 1 |

Category 1 means the document is redistributable: it may be preloaded into the public
demo, with the required attribution.

## Details

### `medpalm`
- **Title:** Large language models encode clinical knowledge
- **Authors / publisher:** Singhal K., Azizi S., Tu T., et al. (Google Research, DeepMind, NLM); *Nature* 620, 172–180 (2023)
- **Source URL:** https://www.nature.com/articles/s41586-023-06291-2 (PDF: https://www.nature.com/articles/s41586-023-06291-2.pdf)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **License stated at:** https://pmc.ncbi.nlm.nih.gov/articles/PMC10396962/ and in the PDF itself ("© The Author(s) 2023, corrected publication 2023")
- **License text:** http://creativecommons.org/licenses/by/4.0/
- **Conditions:** credit the authors and source, link the license, indicate changes ("text extracted, chunked and indexed"). The license excludes third-party material "indicated otherwise in a credit line". Only extracted text is used, never figures.
- **Notes:** 5 of 28 pages have little extractable text (figure pages). The legacy loader OCRs these.

### `fed-fsr-2025-11`
- **Title:** Financial Stability Report, November 2025
- **Publisher:** Board of Governors of the Federal Reserve System
- **Source URL:** https://www.federalreserve.gov/publications/files/financial-stability-report-20251107.pdf
- **License:** Public domain. The Board states that information on its website "is in the public domain and may be copied and distributed without permission" unless otherwise indicated, and asks users to cite the Board as the source.
- **License stated at:** https://federalreserve.gov/disclaimer.htm
- **Conditions:** cite "Board of Governors of the Federal Reserve System" as the source. The PDF was scanned for "otherwise indicated" notices; the only matches ("unless otherwise noted") describe data units, not usage terms. Chart source lines name third-party data vendors. Only the report's text is used; no vendor datasets are copied.
- **Notes:** 10 of 75 pages have little extractable text (charts / section dividers).

### `finllm-overview`
- **Title:** Revolutionizing Finance with LLMs: An Overview of Applications and Insights
- **Authors:** Zhao H., Liu Z., Wu Z., Li Y., et al.; arXiv:2401.11641
- **Source URL:** https://arxiv.org/abs/2401.11641 (PDF: https://arxiv.org/pdf/2401.11641)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **License stated at:** https://arxiv.org/abs/2401.11641 ("view license" → http://creativecommons.org/licenses/by/4.0/)
- **Conditions:** same as `medpalm`.
- **Notes:** 37 pages, all text-extractable. The downloaded file is the latest arXiv version as of 2026-11-15.

### `cdc-mmwr-glp1`
- **Title:** Use of Glucagon-Like Peptide-1 Medications and Modified Medication Use Among Adults — United States, 2025
- **Authors:** Pierce S.L., Balasuriya L., Kompaniyets L., Goodman A.B.; *MMWR Morb Mortal Wkly Rep* 2026;75:645–651. DOI: 10.15585/mmwr.mm7544a1
- **Source URL:** https://www.cdc.gov/mmwr/volumes/75/wr/mm7544a1.htm (PDF: https://www.cdc.gov/mmwr/volumes/75/wr/pdfs/mm7544a1-H.pdf)
- **License:** Public domain. CDC: "All material in the MMWR Series is in the public domain and may be used and reprinted without special permission; citation as to source, however, is appreciated."
- **License stated at:** https://www.cdc.gov/mmwr/about.html, and https://www.cdc.gov/other/agencymaterials.html for agency-material rules
- **Conditions:** cite CDC / MMWR. Do not use CDC or HHS logos, and do not use the MMWR service mark in a way that implies CDC endorses Trini.
- **Notes:** CDC's server refused an automated download (HTTP 403), so this was not bypassed. The owner downloads it manually in a browser and saves it as `.tmp_uploads/cdc-mmwr-glp1.pdf`.

## Data-use note

The free tier of the Gemini API may use inputs to improve Google's models. All four
documents are public domain or CC BY 4.0, which permit any reuse with attribution, so
sending their text to Gemini is consistent with their licenses. No confidential,
personal or patient data is in this corpus.
