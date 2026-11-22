# Ve trang van ban tieng Viet (PNG) tu file JSON [{file, lines}] cho soak_vi_ocr.py.
# Dung System.Drawing co san trong Windows, khong can cai them goi nao.
param([Parameter(Mandatory = $true)][string]$Spec)

Add-Type -AssemblyName System.Drawing
$pages = Get-Content -Raw -Encoding UTF8 $Spec | ConvertFrom-Json
foreach ($p in $pages) {
    $bmp = New-Object System.Drawing.Bitmap 1240, 1754
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.Clear([System.Drawing.Color]::White)
    $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    $font = New-Object System.Drawing.Font('Arial', 20)
    $y = 120
    foreach ($line in $p.lines) {
        $g.DrawString($line, $font, [System.Drawing.Brushes]::Black, 100, $y)
        $y += 70
    }
    $bmp.Save($p.file, [System.Drawing.Imaging.ImageFormat]::Png)
    $font.Dispose(); $g.Dispose(); $bmp.Dispose()
}
