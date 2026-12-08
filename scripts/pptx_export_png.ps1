# Export every slide of a pptx to PNG with PowerPoint (COM): .\pptx_export_png.ps1 -Pptx <file> -OutDir <dir> [-Width 1280]
param([Parameter(Mandatory = $true)][string]$Pptx, [Parameter(Mandatory = $true)][string]$OutDir, [int]$Width = 1280)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$app = New-Object -ComObject PowerPoint.Application
try {
    $pres = $app.Presentations.Open((Resolve-Path $Pptx).Path, $true, $false, $false)
    $h = [int]($Width * 9 / 16)
    $i = 0
    foreach ($s in $pres.Slides) {
        $i++
        $s.Export((Join-Path (Resolve-Path $OutDir).Path ("s{0:D2}.png" -f $i)), "PNG", $Width, $h)
    }
    $pres.Close()
    Write-Output "exported $i slides to $OutDir"
}
finally {
    $app.Quit()
}
