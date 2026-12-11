$ErrorActionPreference = "Stop"
$Bin = ".\analisadorPericial.exe"
$Dataset = ".\Evidencias"
$ResultsDir = "resultados_testes"

if (-not (Test-Path $Bin)) {
    Write-Error "Binario $Bin nao encontrado. Compile antes com 'make'."
}

if (Test-Path $ResultsDir) { Remove-Item -Recurse -Force $ResultsDir }
New-Item -ItemType Directory -Path $ResultsDir | Out-Null

$Casos = @(
    @{ Nome = "01_camera1_cego";       FonteEsp = "Camera Digital";          Min = 65; Max = 100; Args = @("--image", "$Dataset\FotoArvore.jpg", "--mode", "blind") },
    @{ Nome = "02_camera1_declarada_Nbin";  FonteEsp = "Camera Digital";          Min = 70; Max = 100; Args = @("--image", "$Dataset\FotoArvore.jpg", "--mode", "declared", "--source", "camera") },
    @{ Nome = "03_camera1_declarada_bin";  FonteEsp = "Camera Digital";          Min = 70; Max = 100; Args = @("--image", "$Dataset\FotoArvore.jpg", "--mode", "declared", "--source", "camera", "--fingerprint", ".\prnu_db\Amostras1.bin") },
    @{ Nome = "04_camera2_declarada_bin";  FonteEsp = "Camera Digital";          Min = 70; Max = 100; Args = @("--image", "$Dataset\FotoFlor.jpg", "--mode", "declared", "--source", "camera", "--fingerprint", ".\prnu_db\Amostras2.bin") },
    @{ Nome = "05_camera2_declarada_binErrado";  FonteEsp = "Camera Digital";          Min = 0; Max = 45; Args = @("--image", "$Dataset\FotoFlor.jpg", "--mode", "declared", "--source", "camera", "--fingerprint", ".\prnu_db\Amostras1.bin") },
    @{ Nome = "06_camera1_fotoMeioEscura";  FonteEsp = "Camera Digital";          Min = 50; Max = 70; Args = @("--image", "$Dataset\FotoMeioEscura.jpg", "--mode", "declared", "--source", "camera", "--fingerprint", ".\prnu_db\Amostras1.bin") },
    @{ Nome = "07_camera1_fotoEscura";  FonteEsp = "Camera Digital";          Min = 70; Max = 100; Args = @("--image", "$Dataset\FotoEscura.jpg", "--mode", "declared", "--source", "camera", "--fingerprint", ".\prnu_db\Amostras1.bin") },
    @{ Nome = "08_camera1_comparacao1";  FonteEsp = "Camera Digital";          Min = 70; Max = 100; Args = @("--image", "$Dataset\FotoArvore.jpg", "--mode", "declared", "--ref-image", "$Dataset\FotoMeioEscura.jpg", "--source", "camera") },
    @{ Nome = "09_camera1_comparacao2";  FonteEsp = "Camera Digital";          Min = 15; Max = 60; Args = @("--image", "$Dataset\FotoArvore.jpg", "--mode", "declared", "--ref-image", "$Dataset\FotoEscura.jpg", "--source", "camera") },
    @{ Nome = "10_camera1_splicing_jpg";  FonteEsp = "Camera Digital";          Min = 0; Max = 45; Args = @("--image", "$Dataset\FotoArvoreSplicing.jpg", "--mode", "declared", "--source", "camera", "--fingerprint", ".\prnu_db\Amostras1.bin") },
    @{ Nome = "11_camera1_splicing_png";  FonteEsp = "Camera Digital";          Min = 0; Max = 45; Args = @("--image", "$Dataset\FotoArvoreSplicing.png", "--mode", "declared", "--source", "camera", "--fingerprint", ".\prnu_db\Amostras1.bin") },
    @{ Nome = "12_camera1_splicing_IA";  FonteEsp = "Camera Digital";          Min = 0; Max = 45; Args = @("--image", "$Dataset\FotoArvoreSplicingIA.jpeg", "--mode", "declared", "--source", "camera", "--fingerprint", ".\prnu_db\Amostras1.bin") },
    @{ Nome = "13_camera2_splicing_IA";  FonteEsp = "Camera Digital";          Min = 0; Max = 45; Args = @("--image", "$Dataset\FotoFlorSplicingIA.jpeg", "--mode", "declared", "--source", "camera", "--fingerprint", ".\prnu_db\Amostras1.bin") },
    @{ Nome = "14_camera1_gerado_IA";  FonteEsp = "Camera Digital";          Min = 0; Max = 45; Args = @("--image", "$Dataset\FotoArvoreGeradaIA.jpeg", "--mode", "declared", "--source", "camera", "--fingerprint", ".\prnu_db\Amostras1.bin") },
    @{ Nome = "15_camera1_print";  FonteEsp = "Captura de Tela (Print)";          Min = 0; Max = 45; Args = @("--image", "$Dataset\FotoArvorePrint.png", "--mode", "declared", "--source", "camera", "--fingerprint", ".\prnu_db\Amostras1.bin") },
    @{ Nome = "16_print_cego";        FonteEsp = "Captura de Tela (Print)"; Min = 45; Max = 70; Args = @("--image", "$Dataset\printArtigo.png", "--mode", "blind") },
    @{ Nome = "17_print_esperado";        FonteEsp = "Captura de Tela (Print)"; Min = 45; Max = 70; Args = @("--image", "$Dataset\printArtigo.png", "--mode", "declared", "--source", "print") },
    @{ Nome = "18_contradicao_fonte"; FonteEsp = "Captura de Tela (Print)"; Min = 0;  Max = 45;  Args = @("--image", "$Dataset\printArtigo.png", "--mode", "declared", "--source", "camera") }
)

$Resumo = @()
$Falhas = 0

foreach ($c in $Casos) {
    $OutDir = Join-Path $ResultsDir $c.Nome
    New-Item -ItemType Directory -Path $OutDir | Out-Null

    $Sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $Bin @($c.Args + @("--out-dir", $OutDir)) | Out-Null
    $ExitCode = $LASTEXITCODE
    $Sw.Stop()

    $JsonPath = Join-Path $OutDir "laudo_pericial.json"
    if ($ExitCode -ne 0 -or -not (Test-Path $JsonPath)) {
        $Falhas++
        $Resumo += [PSCustomObject]@{ Caso = $c.Nome; Status = "FAIL"; Score = "ERRO"; Fonte = "-"; Tempo = "$($Sw.Elapsed.TotalSeconds.ToString('F2'))s" }
        continue
    }

    $Laudo = Get-Content $JsonPath -Raw | ConvertFrom-Json
    $Score = [double]$Laudo.verdict.reliability_percentage
    $Fonte = $Laudo.configuration.inferred_source

    $ScoreOk = ($Score -ge $c.Min -and $Score -le $c.Max)
    $FonteOk = ($c.FonteEsp -eq "*" -or $Fonte -eq $c.FonteEsp)
    $Passou  = ($ScoreOk -and $FonteOk)
    if (-not $Passou) { $Falhas++ }

    $Resumo += [PSCustomObject]@{
        Caso   = $c.Nome
        Status = if ($Passou) { "PASS" } else { "FAIL" }
        Score  = "$Score%"
        Fonte  = $Fonte
        Tempo  = "$($Sw.Elapsed.TotalSeconds.ToString('F2'))s"
    }
}

$Resumo | Format-Table -AutoSize
if ($Falhas -gt 0) { exit 1 }
