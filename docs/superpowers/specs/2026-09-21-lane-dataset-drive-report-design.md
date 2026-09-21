# Vietnam Lane Legal Drive Report Design

## Goal

Publish a teacher-friendly, read-only Google Drive package for the Vietnam Lane Legal machine-provisional dataset without presenting machine output as human approval.

## Deliverables

- A new private Drive folder named `Vietnam_Lane_Legal_Dataset`.
- An XLSX workbook suitable for conversion to Google Sheets.
- A PDF gallery and individual raw-versus-labeled preview images.
- Dataset manifests, validation receipts, provenance reports, and CVAT packages.
- A clear banner stating `machine-reviewed/provisional` and `human_verified=false`.

## Workbook

The workbook contains `Overview`, `Sample Gallery`, `Dataset Index`, `Quality Report`, `Model Provenance`, `Validation`, and `Data Dictionary` sheets. The index has one row per image and links each record to its raw and labeled previews when available.

## Preview Policy

Select representative examples across splits, quality tiers, and geometry sources. Draw machine lane polylines over the source image, show raw and labeled versions side by side, and include a legend. Low and unresolved examples remain visible so the report does not hide model failure modes.

## Access Policy

Create the Drive folder as restricted/private by default. The owner can later grant viewer access to teacher email addresses. Sealed-test packages must not be exposed through an unrestricted public link.

## Truthfulness Rules

- Never populate `human_decision`, `reviewer_id`, or human approval fields.
- Only high/medium rows are described as training-eligible by default.
- Low/unresolved rows are reported as requiring human review.
- Drive and Sheet output must preserve manifest hashes and model provenance.
