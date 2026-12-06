# 🔍 AnalisadorPericial — Sistema Forense Multicamadas para Integridade de Imagens Digitais

![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?style=for-the-badge&logo=c%2B%2B&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20MSYS2-0078D6?style=for-the-badge&logo=windows&logoColor=white)
![Forensics](https://img.shields.io/badge/Standard-ISO%2FIEC%2027037%20%7C%20ENFSI-2E7D32?style=for-the-badge)

Ferramenta de linha de comando (CLI) desenvolvida em **C++17** para perícia digital, detecção de adulterações (*splicing*, *inpainting* e síntese por Inteligência Artificial) e identificação física de origem (**Câmera Digital**, **Scanner Óptico** ou **Captura de Tela / Print**).

Em conformidade com as diretrizes da **ABNT NBR ISO/IEC 27037** e da **ENFSI**, o sistema calcula um **Índice Global de Confiabilidade ($0\%$ a $100\%$)** por meio de fusão probabilística multicamadas e exporta laudos auditáveis em **HTML** e **JSON** acompanhados de mapas de calor (*heatmaps*) diagnósticos.

---

## 🧠 Arquitetura e Camadas de Análise

| Camada / Módulo | Técnicas Implementadas | Finalidade Pericial |
| :--- | :--- | :--- |
| **Cadeia de Custódia** | Hash criptográfico `SHA-256` bit a bit | Garante integridade, autenticidade e rastreabilidade da evidência original. |
| **`MetadataAuditor`** | `libjpeg` (DQT), `Exiv2` (EXIF/XMP), parser nativo de chunks PNG (`IHDR`, `pHYs`, `iCCP`, `tEXt`, `iTXt`, `caBX`) e C2PA | Detecta contradições entre câmera declarada e tabelas de quantização, DPI de scanner/print e *prompts* de IA embutidos. |
| **`DctForensics`** | Leitura direta de coeficientes AC quantizados, DFT 1D (efeito pente), Lei de Benford e Mapa Bayesiano (BPPM $8\times 8$) | Identifica dupla compressão JPEG e localiza regiões recortadas/coladas (*splicing*). |
| **`SpatialForensics`** | *Error Level Analysis* (ELA) robusto (Mediana/MAD) e correlação de Pearson de resíduos SRM no espaço $YCbCr$ | Detecta inserções sem perdas e o acoplamento cromático típico de decodificadores neurais (VAE/GAN). |
| **`SourceClassifier`** | Algoritmo *Expectation-Maximization* (EM) para filtro Bayer (CFA), piso de ruído plano ($\sigma_{\text{flat}}$) e anisotropia 1D | Classifica probabilisticamente se a mídia veio de **Câmera**, **Scanner** ou **Print**. |
| **`PrnuExtractor`** | Transformada Wavelet 2D (`db4`), filtro adaptativo de Mihcak, FFT 2D residual e correlação **PCE** com alinhamento de *crops* e rotações | Vincula a prova a um sensor físico específico (PRNU Nível 2) e detecta picos espectrais de *upsampling* de IA. |
| **`FusionEngine`** | Atenuação dinâmica por compressão $\gamma(Q)$, multiplicadores de veto $\Phi_{\text{veto}}$ e ancoragem epistêmica $\kappa$ | Pondera as evidências conforme o nível de degradação JPEG e evita falsos positivos. |

---

## ⚙️ Instalação e Compilação (Windows + MSYS2 UCRT64)

### 1. Instalar Dependências
1. Instale o [MSYS2](https://www.msys2.org/) no caminho padrão (`C:\msys64`).
2. Abra o terminal **MSYS2 UCRT64** no Menu Iniciar e instale o compilador e as bibliotecas:
   ```bash
   pacman -Syu
   pacman -S --needed make mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-pkgconf mingw-w64-ucrt-x86_64-opencv mingw-w64-ucrt-x86_64-exiv2 mingw-w64-ucrt-x86_64-libjpeg-turbo
   ```
3. Adicione `C:\msys64\ucrt64\bin` à variável de ambiente **`Path`** do Windows para permitir a execução direta no PowerShell/CMD ou no terminal integrado do VS Code.

### 2. Compilar o Executável
No terminal **MSYS2 UCRT64** (ou no terminal do VS Code), acesse a pasta raiz do projeto e execute:
```bash
make clean && make -j4
```
O binário **`AnalisadorPericial.exe`** será gerado na raiz do diretório.

---

## 🚀 Maneiras de Execução

O programa aceita imagens nos formatos **`.jpg`**, **`.jpeg`** e **`.png`** e opera em dois regimes principais:
* **Modo Declarado (`--mode declared`):** Confronta as evidências físicas da imagem contra a origem alegada (`camera`, `scanner` ou `print`).
* **Modo Cego (`--mode blind`):** Infere automaticamente a classe de origem da imagem sem suposições prévias.

### 1️⃣ Cadastrar Sensor de Câmera (PRNU Nível 2 — `--enroll`)
Gera a impressão digital mestra ($\hat{K}$) de um dispositivo físico a partir de **20 a 50 fotos originais** (preferencialmente de superfícies claras e uniformes, como céu ou parede branca):
```powershell
.\AnalisadorPericial.exe --enroll --dir .\fotos_calibracao_s23 --name "Samsung_Galaxy_S23" --out .\prnu_db\s23.bin
```

### 2️⃣ Perícia de Câmera com Sensor Cadastrado (Modo Declarado + Nível 2)
Verifica se a prova é autêntica **e** se foi capturada pelo sensor registrado no `.bin` (suporta imagens inteiras, recortadas ou rotacionadas em $90^\circ, 180^\circ, 270^\circ$):
```powershell
.\AnalisadorPericial.exe --image .\evidencias\foto_prova.jpg --mode declared --source camera --fingerprint .\prnu_db\s23.bin --out-dir .\laudo_caso_01
```
> **Dica:** Para comparar diretamente contra uma única foto original de referência sem criar um arquivo `.bin`, substitua `--fingerprint .\prnu_db\s23.bin` por `--ref-image .\evidencias\foto_referencia.jpg`.

### 3️⃣ Perícia de Câmera sem Aparelho de Referência (Modo Declarado + Nível 1)
Avalia a presença de interpolação Bayer (CFA), ruído multiplicativo de sensor, tabelas DQT e metadados EXIF/XMP sem exigir o aparelho físico:
```powershell
.\AnalisadorPericial.exe --image .\evidencias\foto_sem_ref.jpg --mode declared --source camera --out-dir .\laudo_caso_02
```

### 4️⃣ Perícia de Documento Digitalizado (Modo Declarado — Scanner)
Verifica a assinatura de varredura linear unidimensional (anisotropia 1D), ausência de filtro Bayer e densidade óptica de scanner (300/600/1200 DPI):
```powershell
.\AnalisadorPericial.exe --image .\evidencias\contrato_digitalizado.png --mode declared --source scanner --out-dir .\laudo_caso_03
```

### 5️⃣ Perícia de Captura de Tela (Modo Declarado — Print)
Confirma a ausência de ruído térmico/óptico de sensor em regiões planas ($\sigma_{\text{flat}} < 0.18$) e audita possíveis edições locais (ELA/IA):
```powershell
.\AnalisadorPericial.exe --image .\evidencias\captura_tela.png --mode declared --source print --out-dir .\laudo_caso_04
```

### 6️⃣ Triagem Automática sem Fonte Declarada (Modo Cego — `blind`)
Analisa uma imagem anônima (`.jpg` ou `.png`), infere sua origem física e calcula o índice de integridade geral:
```powershell
.\AnalisadorPericial.exe --image .\evidencias\imagem_suspeita.png --mode blind --out-dir .\laudo_caso_05
```

---

## 📋 Referência de Parâmetros CLI

| Parâmetro | Obrigatório | Descrição |
| :--- | :---: | :--- |
| `--image <arquivo>` | Sim *(análise)* | Caminho da imagem sob perícia (`.jpg`, `.jpeg` ou `.png`). |
| `--mode <declared\|blind>` | Não | Regime de análise (padrão: `blind`). |
| `--source <camera\|scanner\|print>` | Se `declared` | Fonte física alegada pela parte para confronto pericial. |
| `--fingerprint <sensor.bin>` | Não | Arquivo binário de impressão digital PRNU gerado via `--enroll`. |
| `--ref-image <foto.jpg>` | Não | Imagem de referência alternativa para comparação direta PRNU par-a-par. |
| `--out-dir <pasta>` | Não | Diretório de saída para o laudo e mapas de calor (padrão: `laudo_pericial`). |
| `--enroll` | Sim *(cadastro)* | Ativa o modo de calibração de sensor PRNU. |
| `--dir <pasta>` | Se `--enroll` | Pasta contendo de 20 a 50 fotos de calibração da mesma resolução. |
| `--name <identificador>` | Não | Nome/modelo da câmera gravado no cabeçalho do perfil `.bin`. |
| `--out <saida.bin>` | Se `--enroll` | Caminho do arquivo `.bin` de saída da impressão digital mestra. |

---

## 📊 Saídas Geradas no Laudo Pericial

Ao concluir a execução, o diretório definido em `--out-dir` conterá os seguintes arquivos:

```text
laudo_caso_01/
├── laudo_pericial.html      # Relatório pericial visual completo (abra no navegador)
├── laudo_pericial.json      # Métricas brutas, hashes, probabilidades e pesos efetivos
├── imagem_original.png      # Cópia de referência do quadro analisado
├── dct_heatmap.png          # Mapa bayesiano de blocos 8x8 adulterados (apenas JPEG)
├── ela_amplificada.png      # Diferença de compressão ELA amplificada (15x)
├── ela_heatmap.png          # Mapa Z-score de anomalias espaciais locais
├── ycbcr_heatmap.png        # Mapa de correlação cromática YCbCr (detecção de IA)
├── cfa_spectrum.png         # Espectro FFT 2D do mapa EM (periodicidade Bayer)
└── fft_residual.png         # Espectro FFT 2D do ruído residual Wavelet (upsampling IA)
```

---

## 📂 Estrutura do Repositório

```text
forensic_analyzer/
├── Makefile
├── README.md
├── include/
│   ├── DctForensics.hpp
│   ├── FusionEngine.hpp
│   ├── MetadataAuditor.hpp
│   ├── PrnuExtractor.hpp
│   ├── SourceClassifier.hpp
│   └── SpatialForensics.hpp
├── src/
│   ├── DctForensics.cpp
│   ├── FusionEngine.cpp
│   ├── MetadataAuditor.cpp
│   ├── PrnuExtractor.cpp
│   ├── SourceClassifier.cpp
│   ├── SpatialForensics.cpp
│   └── main.cpp
└── prnu_db/                 # Banco local de impressões digitais de sensores (.bin)
```