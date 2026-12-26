# Nastavak svih preostalih racunanja nakon prekida (npr. gasenja racunala).
# Pokretanje iz korijena projekta:  powershell -NoProfile -File skripte\nastavi.ps1
# Gotovi modeli i vektori se preskacu; ponavlja se samo model koji je bio prekinut.
$ErrorActionPreference = "Continue"
# Zastita: ne pokretati dok racunanje vec radi (npr. redovi cekanja iz sesije s Claudeom).
$radi = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
    $_.CommandLine -match "eksperiment\.py|embeddinzi\.py|ucinkovitost\.py" }
if ($radi) {
    Write-Host "Racunanje vec radi (procesi: $($radi.ProcessId -join ', ')). Nastavak nije potreban; napredak: python skripte/napredak.py"
    exit 1
}
# Racunalo ne ide u stanje mirovanja dok skripta radi (vrijedi samo za trajanje skripte).
Add-Type -Namespace Win -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win.Power]::SetThreadExecutionState([uint32]"0x80000001")
$py = "$env:USERPROFILE\miniconda3\envs\diplomski\python.exe"
$k = Split-Path -Parent $PSScriptRoot
$r = "$k\rezultati"
Set-Location $k
function Zapisi($p) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm') [nastavak] $p" | Out-File -Append -Encoding utf8 "$r\red_cekanja.txt" }
function Pokreni($skup, $modeli, $pokusaji, $dnevnik) {
    & $py -W ignore skripte/eksperiment.py --skup $skup --modeli $modeli --pokusaji $pokusaji --preskoci-gotove *>> "$r\$dnevnik"
    Zapisi "$skup $($modeli -join ' '): $LASTEXITCODE"
}

Pokreni retailrocket @("popularnost","ponovljene","puresvd","als","ease","lightgcn") 20 "retailrocket_dnevnik.txt"
& $py skripte/tablice_rezultata.py --skup retailrocket *> "$r\tablice_retailrocket.txt"
if (-not (Test-Path "$k\podaci\obradjeno\hm_slika.npy")) {
    & $py -W ignore skripte/embeddinzi.py --skup hm --vrsta slika --uredjaj cuda *> "$r\embeddinzi_hm_slika.txt"
    Zapisi "slikovni vektori H&M: $LASTEXITCODE"
}
Pokreni amazon @("sadrzajni") 20 "amazon_sadrzajni_dnevnik.txt"
Pokreni hm @("popularnost","ponovljene","puresvd","als","ease") 20 "hm_dnevnik.txt"
Pokreni hm @("sadrzajni") 20 "hm_sadrzajni_dnevnik.txt"
Pokreni hm @("lightgcn") 20 "hm_lightgcn_dnevnik.txt"
& $py skripte/tablice_rezultata.py --skup hm *> "$r\tablice_hm.txt"
foreach ($s in "amazon", "retailrocket", "hm") {
    Pokreni $s @("lightfm","twotower") 20 "${s}_lightfm_twotower_dnevnik.txt"
    & $py skripte/tablice_rezultata.py --skup $s *> "$r\tablice_$s.txt"
}
Pokreni hm @("twotower_A0","twotower_A1","twotower_A2","twotower_A3","twotower_A4") 10 "hm_ablacija_dnevnik.txt"
& $py skripte/tablice_rezultata.py --skup hm *> "$r\tablice_hm.txt"
$ucinkovitost_modeli = "popularnost", "puresvd", "als", "ease", "lightgcn", "sadrzajni", "lightfm", "twotower"
foreach ($s in "hm", "amazon", "retailrocket") {
    # mjere se samo modeli koji imaju rezultate, a jos nisu izmjereni (npr. LightGCN dovrsen naknadno)
    $f = "$r\$s\ucinkovitost.json"
    $izmjereni = if (Test-Path $f) { (Get-Content $f -Raw | ConvertFrom-Json).PSObject.Properties.Name } else { @() }
    $nedostaju = @($ucinkovitost_modeli | Where-Object { (Test-Path "$r\$s\$_.json") -and ($izmjereni -notcontains $_) })
    if (-not $nedostaju) { continue }
    & $py -W ignore skripte/ucinkovitost.py --skup $s --modeli $nedostaju *>> "$r\ucinkovitost_$s.txt"
    Zapisi "ucinkovitost ${s} ($($nedostaju -join ' ')): $LASTEXITCODE"
}
Zapisi "red 4 gotov (nastavak)"
