# Update every field (TOC, lists, SEQ, REF, PAGEREF) in a docx with Word, save it, export a PDF with heading bookmarks,
# and print page count. Usage: powershell -File scripts/report/word_update_fields.ps1 -Docx <abs path> [-Pdf <abs path>]
param([Parameter(Mandatory = $true)][string]$Docx, [string]$Pdf = "")
$ErrorActionPreference = "Stop"
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
    $d = $w.Documents.Open($Docx, $false, $false)
    # SEQ/REF first, then the TOC and lists (page numbers), twice so REF results settle.
    for ($i = 0; $i -lt 2; $i++) {
        [void]$d.Fields.Update()
        foreach ($t in $d.TablesOfContents) { [void]$t.Update() }
    }
    $d.Save()
    "pages=" + $d.ComputeStatistics(2)
    "fields=" + $d.Fields.Count
    if ($Pdf -ne "") {
        # ExportAsFixedFormat(OutputFileName, ExportFormat=17 pdf, OpenAfterExport, OptimizeFor, Range, From, To, Item,
        #   IncludeDocProps, KeepIRM, CreateBookmarks=1 headings, DocStructureTags, BitmapMissingFonts, UseISO19005_1)
        $d.ExportAsFixedFormat($Pdf, 17, $false, 0, 0, 1, 1, 0, $true, $true, 1, $true, $true, $false)
        "pdf=" + $Pdf
    }
    $d.Close($false)
}
finally {
    $w.Quit()
}
