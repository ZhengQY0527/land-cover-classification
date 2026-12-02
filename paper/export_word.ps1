param([Parameter(Mandatory=$true)][string]$Document)
$ErrorActionPreference = 'Stop'
$sourceFile = (Resolve-Path -LiteralPath $Document).Path
$pdfFile = [System.IO.Path]::ChangeExtension($sourceFile, '.pdf')
$officeApp = New-Object -ComObject Word.Application
try {
    $officeApp.Visible = $false
    $officeApp.DisplayAlerts = 0
    $officeApp.AutomationSecurity = 3
    $manuscript = $officeApp.Documents.Open($sourceFile, $false, $true, $false)
    try {
        $manuscript.Repaginate()
        $manuscript.ExportAsFixedFormat($pdfFile, 17)
        Write-Output "$($manuscript.ComputeStatistics(2)) pages"
    } finally { $manuscript.Close(0) }
} finally { $officeApp.Quit(0) }
