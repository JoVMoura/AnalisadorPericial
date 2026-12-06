#include "DctForensics.hpp"

#include <cstdio>
#include <csetjmp>
#include <cmath>
#include <algorithm>
#include <numeric>

// <cstdio> deve preceder <jpeglib.h>
#include <jpeglib.h>

namespace {

struct JpegErrorMgr {
    jpeg_error_mgr pub;
    jmp_buf setjmp_buffer;
};

void jpegErrorExit(j_common_ptr cinfo) {
    auto* err = reinterpret_cast<JpegErrorMgr*>(cinfo->err);
    longjmp(err->setjmp_buffer, 1);
}

// Índices em ordem natural 8x8 dos 5 coeficientes AC de mais baixa frequência:
// (0,1)=1, (1,0)=8, (1,1)=9, (0,2)=2, (2,0)=16
constexpr std::array<int, 5> LOW_FREQ_AC_INDICES = {1, 8, 9, 2, 16};

int extractFirstDigit(int val) {
    val = std::abs(val);
    if (val == 0) return 0;
    while (val >= 10) val /= 10;
    return val;
}

} // namespace

DctForensicResult DctForensics::analyze(const std::string& filepath) {
    DctForensicResult result;
    QuantizedDctGrid grid;

    // 1. Extrai coeficientes DCT quantizados diretamente do bitstream JPEG
    if (!extractQuantizedDct(filepath, grid, result.findings)) {
        return result;
    }

    result.success = true;
    result.blocks_h = grid.blocks_h;
    result.blocks_w = grid.blocks_w;

    // 2. Detecta dupla compressão global via espectro do histograma AC e Lei de Benford
    analyzeGlobalHistograms(grid, result);
    result.benford_divergence = computeBenfordDivergence(grid);

    if (result.benford_divergence > 0.035) {
        result.findings.push_back(
            "Distorção na distribuição de primeiro dígito AC (Lei de Benford = " +
            std::to_string(result.benford_divergence) + "), compatível com re-quantização."
        );
    }

    // 3. Mapeia blocos 8x8 com inconsistência local (splicing / preenchimento por IA)
    localizeTamperedRegions(grid, result);

    // 4. Consolida o score probabilístico do módulo DCT
    computeFinalScore(result);

    return result;
}

bool DctForensics::extractQuantizedDct(const std::string& filepath, QuantizedDctGrid& grid,
                                       std::vector<std::string>& findings) {
    FILE* infile = std::fopen(filepath.c_str(), "rb");
    if (!infile) {
        findings.push_back("Erro: Não foi possível abrir o arquivo JPEG para leitura DCT.");
        return false;
    }

    jpeg_decompress_struct cinfo{};
    JpegErrorMgr jerr{};

    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpegErrorExit;

    if (setjmp(jerr.setjmp_buffer)) {
        jpeg_destroy_decompress(&cinfo);
        std::fclose(infile);
        findings.push_back("Erro ao ler coeficientes DCT: arquivo inválido ou não é JPEG.");
        return false;
    }

    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, infile);
    jpeg_read_header(&cinfo, TRUE);

    if (cinfo.quant_tbl_ptrs[0]) {
        for (int k = 0; k < DCTSIZE2; ++k) {
            grid.luma_qtable[k] = cinfo.quant_tbl_ptrs[0]->quantval[k];
        }
    }

    // Lê a matriz virtual de coeficientes DCT quantizados sem executar IDCT
    jvirt_barray_ptr* coef_arrays = jpeg_read_coefficients(&cinfo);
    if (!coef_arrays || cinfo.num_components < 1) {
        jpeg_destroy_decompress(&cinfo);
        std::fclose(infile);
        findings.push_back("Bitstream JPEG sem componentes de luminância válidos.");
        return false;
    }

    // Componente 0 = Canal de Luminância (Y)
    jpeg_component_info* y_comp = &cinfo.comp_info[0];
    grid.blocks_h = static_cast<int>(y_comp->height_in_blocks);
    grid.blocks_w = static_cast<int>(y_comp->width_in_blocks);
    grid.luma_blocks.resize(static_cast<size_t>(grid.blocks_h) * grid.blocks_w);

    for (int by = 0; by < grid.blocks_h; ++by) {
        JBLOCKARRAY row_ptrs = (cinfo.mem->access_virt_barray)(
            reinterpret_cast<j_common_ptr>(&cinfo),
            coef_arrays[0],
            static_cast<JDIMENSION>(by),
            static_cast<JDIMENSION>(1),
            FALSE
        );

        for (int bx = 0; bx < grid.blocks_w; ++bx) {
            JCOEFPTR block_ptr = row_ptrs[0][bx];
            auto& dst_block = grid.luma_blocks[static_cast<size_t>(by) * grid.blocks_w + bx];
            for (int k = 0; k < DCTSIZE2; ++k) {
                dst_block[k] = static_cast<int16_t>(block_ptr[k]);
            }
        }
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    std::fclose(infile);
    return true;
}

void DctForensics::analyzeGlobalHistograms(const QuantizedDctGrid& grid, DctForensicResult& result) {
    constexpr int MAX_BIN = 64;
    double max_spectral_ratio = 0.0;
    int best_period = 1;
    double best_period_contrast = 0.0;

    for (int ac_idx : LOW_FREQ_AC_INDICES) {
        // Histograma apenas das magnitudes não nulas |c| in [1, 64]
        std::vector<double> hist(MAX_BIN + 1, 0.0);
        double total_nonzero = 0.0;

        for (const auto& blk : grid.luma_blocks) {
            int mag = std::abs(static_cast<int>(blk[ac_idx]));
            if (mag >= 1 && mag <= MAX_BIN) {
                hist[mag] += 1.0;
                total_nonzero += 1.0;
            }
        }

        if (total_nonzero < 200.0) continue;

        // 1. Remove a envoltória suave (decaimento Laplaciano) via média móvel de 3 pontos
        cv::Mat detrended = cv::Mat::zeros(1, 128, CV_64F);
        for (int v = 2; v <= MAX_BIN - 1; ++v) {
            double smooth = (hist[v - 1] + hist[v] + hist[v + 1]) / 3.0;
            detrended.at<double>(0, v) = (hist[v] - smooth) / total_nonzero;
        }

        // 2. DFT 1D sobre o histograma sem tendência para detectar picos periódicos (efeito pente)
        cv::Mat spec_complex;
        cv::dft(detrended, spec_complex, cv::DFT_COMPLEX_OUTPUT);

        cv::Mat planes[2];
        cv::split(spec_complex, planes);
        cv::Mat mag_spec;
        cv::magnitude(planes[0], planes[1], mag_spec);

        // Avalia frequências correspondentes a períodos p in [2, 16] (bins k in [8, 64])
        double peak_val = 0.0;
        double sum_val = 0.0;
        int count = 0;
        for (int k = 8; k <= 64; ++k) {
            double m = mag_spec.at<double>(0, k);
            if (m > peak_val) peak_val = m;
            sum_val += m;
            count++;
        }

        double ratio = peak_val / ((sum_val / std::max(1, count)) + 1e-12);
        if (ratio > max_spectral_ratio) {
            max_spectral_ratio = ratio;
        }

        // 3. Estima o período inteiro p in [2, 15] que maximiza o contraste entre bins cheios e vazios
        for (int p = 2; p <= 15; ++p) {
            std::vector<double> residue_counts(p, 0.0);
            for (int v = 1; v <= 48; ++v) {
                residue_counts[v % p] += hist[v];
            }
            double mean_r = std::accumulate(residue_counts.begin(), residue_counts.end(), 0.0) / p;
            if (mean_r < 10.0) continue;

            double min_r = *std::min_element(residue_counts.begin(), residue_counts.end());
            double max_r = *std::max_element(residue_counts.begin(), residue_counts.end());
            double contrast = (max_r - min_r) / (max_r + 1e-9);

            if (contrast > best_period_contrast && ratio > 3.2) {
                best_period_contrast = contrast;
                best_period = p;
            }
        }
    }

    result.comb_periodicity_score = max_spectral_ratio;
    result.estimated_primary_period = best_period;

    // Em compressão JPEG única, a razão espectral permanece abaixo de ~3.2
    if (max_spectral_ratio > 3.6 || best_period > 1) {
        result.double_compression_detected = true;
        result.findings.push_back(
            "Dupla compressão JPEG detectada (Razão espectral DCT = " +
            std::to_string(max_spectral_ratio) +
            (best_period > 1 ? ", período de re-quantização p = " + std::to_string(best_period) : "") + ")."
        );
    }
}

double DctForensics::computeBenfordDivergence(const QuantizedDctGrid& grid) {
    // Probabilidades teóricas de primeiro dígito (Lei de Benford: log10(1 + 1/d))
    constexpr std::array<double, 10> BENFORD_REF = {
        0.0, 0.30103, 0.17609, 0.12494, 0.09691,
        0.07918, 0.06695, 0.05799, 0.05115, 0.04576
    };

    std::array<double, 10> counts{};
    double total = 0.0;

    for (const auto& blk : grid.luma_blocks) {
        // Analisa os primeiros 15 coeficientes AC de baixa/média frequência
        for (int k = 1; k < 24; ++k) {
            int d = extractFirstDigit(blk[k]);
            if (d >= 1 && d <= 9) {
                counts[d] += 1.0;
                total += 1.0;
            }
        }
    }

    if (total < 500.0) return 0.0;

    // Divergência Qui-Quadrado normalizada
    double divergence = 0.0;
    for (int d = 1; d <= 9; ++d) {
        double obs = counts[d] / total;
        double diff = obs - BENFORD_REF[d];
        divergence += (diff * diff) / BENFORD_REF[d];
    }
    return divergence;
}

void DctForensics::localizeTamperedRegions(const QuantizedDctGrid& grid, DctForensicResult& result) {
    const int bh = grid.blocks_h;
    const int bw = grid.blocks_w;
    cv::Mat prob_map = cv::Mat::zeros(bh, bw, CV_64F);

    if (result.double_compression_detected && result.estimated_primary_period > 1) {
        // MODO A (Lin et al., 2009): Mapa Posterior Bayesiano (BPPM) para regiões
        // coladas/geradas por IA dentro de uma imagem duplamente comprimida
        const int p = result.estimated_primary_period;
        const double uniform_tampered_prob = 1.0 / static_cast<double>(p);

        // Pré-calcula a distribuição global de resíduos P_bg(r) por coeficiente AC
        std::array<std::vector<double>, 5> bg_residue_prob;
        for (size_t m = 0; m < LOW_FREQ_AC_INDICES.size(); ++m) {
            int ac_idx = LOW_FREQ_AC_INDICES[m];
            bg_residue_prob[m].assign(p, 1e-6);
            double sum = p * 1e-6;

            for (const auto& blk : grid.luma_blocks) {
                int mag = std::abs(static_cast<int>(blk[ac_idx]));
                if (mag >= 1 && mag <= 48) {
                    bg_residue_prob[m][mag % p] += 1.0;
                    sum += 1.0;
                }
            }
            for (int r = 0; r < p; ++r) bg_residue_prob[m][r] /= sum;
        }

        // Avalia a probabilidade posterior de cada bloco 8x8
        for (int y = 0; y < bh; ++y) {
            for (int x = 0; x < bw; ++x) {
                const auto& blk = grid.luma_blocks[static_cast<size_t>(y) * bw + x];
                double log_likelihood_ratio = 0.0;
                int active_coeffs = 0;

                for (size_t m = 0; m < LOW_FREQ_AC_INDICES.size(); ++m) {
                    int mag = std::abs(static_cast<int>(blk[LOW_FREQ_AC_INDICES[m]]));
                    if (mag >= 1 && mag <= 48) {
                        double p_bg = bg_residue_prob[m][mag % p];
                        // Se p_bg é próximo de zero (vale vazio do efeito pente), L > 1
                        log_likelihood_ratio += std::log((uniform_tampered_prob + 1e-6) / (p_bg + 1e-6));
                        active_coeffs++;
                    }
                }

                if (active_coeffs > 0) {
                    double lr = std::exp(std::clamp(log_likelihood_ratio, -10.0, 10.0));
                    prob_map.at<double>(y, x) = lr / (1.0 + lr);
                } else {
                    prob_map.at<double>(y, x) = 0.5; // Bloco plano (sem textura AC)
                }
            }
        }
    } else {
        // MODO B: Imagem de compressão única — busca anomalias locais de esparsidade DCT
        // (ex.: inserção de recorte PNG/IA sem perda sobre fundo JPEG ou vice-versa)
        cv::Mat ac_energy(bh, bw, CV_64F);
        for (int y = 0; y < bh; ++y) {
            for (int x = 0; x < bw; ++x) {
                const auto& blk = grid.luma_blocks[static_cast<size_t>(y) * bw + x];
                double hf_sum = 0.0;
                for (int k = 10; k < 64; ++k) {
                    hf_sum += std::abs(static_cast<double>(blk[k]));
                }
                ac_energy.at<double>(y, x) = std::log1p(hf_sum);
            }
        }

        // Compara cada bloco com a mediana da vizinhança 5x5 de blocos
        cv::Mat energy_32f, median_32f, median_64f;
        ac_energy.convertTo(energy_32f, CV_32F);
        cv::medianBlur(energy_32f, median_32f, 5);
        median_32f.convertTo(median_64f, CV_64F);

        cv::Mat diff = cv::abs(ac_energy - median_64f);
        cv::Scalar mean_d, std_d;
        cv::meanStdDev(diff, mean_d, std_d);

        for (int y = 0; y < bh; ++y) {
            for (int x = 0; x < bw; ++x) {
                double z = (diff.at<double>(y, x) - mean_d[0]) / (std_d[0] + 1e-9);
                // Mapeia Z-score > 2.5 para probabilidade elevada
                double p_anom = 1.0 / (1.0 + std::exp(-(z - 2.8)));
                prob_map.at<double>(y, x) = p_anom;
            }
        }
    }

    // Suavização espacial 3x3 para eliminar ruído isolado de bloco único
    cv::GaussianBlur(prob_map, result.block_probability_map, cv::Size(3, 3), 0.8);

    // Calcula estatísticas de blocos suspeitos (probabilidade > 0.72)
    int suspicious_blocks = 0;
    double max_p = 0.0;
    for (int y = 0; y < bh; ++y) {
        const double* row = result.block_probability_map.ptr<double>(y);
        for (int x = 0; x < bw; ++x) {
            if (row[x] > max_p) max_p = row[x];
            if (row[x] > 0.72) suspicious_blocks++;
        }
    }

    result.max_block_anomaly = max_p;
    result.local_tampering_ratio = static_cast<double>(suspicious_blocks) / std::max(1, bh * bw);

    if (result.local_tampering_ratio > 0.025 && result.local_tampering_ratio < 0.85) {
        result.findings.push_back(
            "Anomalia DCT localizada detectada em " +
            std::to_string(static_cast<int>(result.local_tampering_ratio * 100.0)) +
            "% dos blocos 8x8 (indício de inserção/remoção local de conteúdo)."
        );
    }

    // Gera o mapa de calor visual na escala original da imagem (blocks * 8)
    cv::Mat prob_8u, upscaled;
    result.block_probability_map.convertTo(prob_8u, CV_8U, 255.0);
    cv::resize(prob_8u, upscaled, cv::Size(bw * 8, bh * 8), 0, 0, cv::INTER_CUBIC);
    cv::applyColorMap(upscaled, result.tampering_heatmap_bgr, cv::COLORMAP_JET);
}

void DctForensics::computeFinalScore(DctForensicResult& result) {
    double score = 0.95;

    if (result.double_compression_detected) {
        score -= 0.35;
    }
    if (result.benford_divergence > 0.035) {
        score -= std::min(0.20, result.benford_divergence * 2.5);
    }
    // Região localizada adulterada (entre 2.5% e 85% da área total da imagem)
    if (result.local_tampering_ratio > 0.025 && result.local_tampering_ratio < 0.85) {
        score -= 0.40;
    }

    result.integrity_score = std::clamp(score, 0.0, 1.0);
    result.confidence_weight = 0.90;
}