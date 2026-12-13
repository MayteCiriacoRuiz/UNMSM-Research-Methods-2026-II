# Datasheet (draft) — Public-document replies corpus

Format follows "Datasheets for Datasets" (Gebru et al.). Fields marked TODO must be completed by the author.

## Motivation
Evaluate multi-agent LLM systems that extract, classify and verify information in low-structure public documents (court letters, rulings, scanned PDFs, spreadsheets) used in transparency and oversight work in Peru.

## Composition
- Source: replies received by the author to her own Ley 27806 requests; mostly Poder Judicial and Ministerio Público, also MINSA, MINEDU, MTC, Contraloría, EsSalud, SUNEDU.
- Request tracking: 89 requests in Facilita, 2023–2026 (verified).
- Reply emails reviewed: 63 (Jul–Dec 2024 and Jul 2025–2026), classified by subject, size and opening text; about 78% carry substantive documents.
- Documents: estimated at 150 or more from a sample (median 3 files per substantive email, 13 emails opened). Estimate, not a count.
- Formats in the opened sample: PDF about 86%, Excel about 14%. Some files are very large, likely scanned (to verify).
- Not covered yet: 2017–2023, Jan–Jun 2024, Jan–Jun 2025.
- Not substantive: deadline extensions, receipts, automatic acknowledgements.

## Collection process
Requests filed through Facilita and entity channels; replies received by email. See `corpus_counts.md`.

## Personal data and de-identification
Court rulings and case lists contain names of people, including victims. Documents must be de-identified before any model or annotator use (Ley 29733). TODO: describe the de-identification method and who checked it.

## Labelling
Gold standard: 30–50 documents labelled by people, never by the LLM; second annotator on about 20 for Cohen's kappa. See `ANNOTATION_GUIDE.md`. TODO: annotators (to be confirmed).

## Uses and limits
Research only. Generalization is limited to Peruvian public documents received by one requester. Selection bias: only documents obtained through the author's requests.

## Legal basis
TODO (author): confirm the legal basis for processing and for sharing de-identified excerpts.
