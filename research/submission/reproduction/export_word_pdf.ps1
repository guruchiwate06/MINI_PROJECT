param([string]$PackageRoot = (Split-Path -Parent $PSScriptRoot))

$ErrorActionPreference = 'Stop'
$resolved = (Resolve-Path -LiteralPath $PackageRoot).Path
$wordInstance = New-Object -ComObject Word.Application
$wordInstance.Visible = $false
$wordInstance.DisplayAlerts = 0
try {
    foreach ($entry in @('manuscript/BEYOND_AVERAGE_PRECISION','supplement/TECHNICAL_SUPPLEMENT')) {
        $inputPath = Join-Path $resolved ($entry + '.docx')
        $outputPath = Join-Path $resolved ($entry + '.pdf')
        $document = $wordInstance.Documents.Open($inputPath, $false, $true)
        try {
            $document.Repaginate()
            $document.ExportAsFixedFormat($outputPath, 17)
            Write-Output $outputPath
        } finally {
            $document.Close(0)
            [void][Runtime.InteropServices.Marshal]::ReleaseComObject($document)
        }
    }
} finally {
    $wordInstance.Quit(0)
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($wordInstance)
}
