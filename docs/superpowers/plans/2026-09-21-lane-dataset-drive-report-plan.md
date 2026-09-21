# Vietnam Lane Legal Drive Report Implementation Plan

1. Add regression tests for representative sample selection, workbook schema, truthfulness banners, and raw-versus-labeled preview generation.
2. Implement `scripts/generate_lane_dataset_report.py` using the existing provisional manifest, reports, receipts, and source images.
3. Generate the XLSX workbook, PDF dataset card/gallery, preview images, checksum inventory, and upload-ready folder structure.
4. Validate workbook sheet names, row counts, formulas/links, PDF readability, preview coverage, and file hashes.
5. Install and configure an OAuth-based Google Drive client without requesting or storing the user's password.
6. Create a private `Vietnam_Lane_Legal_Dataset` Drive folder, upload the package, and convert or import the XLSX workbook to Google Sheets when supported by the authenticated client.
7. Verify remote file counts, sizes, checksums where available, sharing posture, and provide the Drive and Sheet links.
