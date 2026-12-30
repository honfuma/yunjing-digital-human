param(
    [Parameter(Mandatory=$true)][string]$TextFile,
    [Parameter(Mandatory=$true)][string]$OutFile,
    [string]$Voice = "female",
    [int]$Rate = 0
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech

$text = Get-Content -LiteralPath $TextFile -Raw -Encoding UTF8
if ([string]::IsNullOrWhiteSpace($text)) { throw "empty text" }

$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$wantMale = ($Voice -eq "male")
$candidates = @()
foreach ($v in $synth.GetInstalledVoices()) {
    if ($v.Enabled -and $v.VoiceInfo.Culture.Name -like "zh-CN*") {
        $n = $v.VoiceInfo.Name
        $isMale = ($n -match "Kangkang") -or ($v.VoiceInfo.Gender -eq [System.Speech.Synthesis.VoiceGender]::Male)
        if (($wantMale -and $isMale) -or ((-not $wantMale) -and (-not $isMale))) {
            $candidates += $n
        }
    }
}
if ($candidates.Count -eq 0) {
    foreach ($v in $synth.GetInstalledVoices()) {
        if ($v.Enabled -and $v.VoiceInfo.Culture.Name -like "zh-CN*") { $candidates += $v.VoiceInfo.Name }
    }
}
if ($candidates.Count -gt 0) { $synth.SelectVoice($candidates[0]) }
$synth.Rate = $Rate
$synth.Volume = 100
$synth.SetOutputToWaveFile($OutFile)
$synth.Speak($text)
$synth.SetOutputToNull()
$synth.Dispose()
Write-Output "OK"