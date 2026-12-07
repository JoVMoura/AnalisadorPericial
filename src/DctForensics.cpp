#include "DctForensics.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csetjmp>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <vector>

// <cstdio> deve ser incluído antes de <jpeglib.h>
#include <jpeglib.h>

namespace {

struct JpegDctErrorMgr {
    jpeg_error_mgr pub;
    jmp_buf setjmp_buffer;
};

void jpegDctErrorExit(j_common_ptr cinfo) {
    auto* err = reinterpret_cast<JpegDctErrorMgr*>(cinfo->err);
    longjmp(err->setjmp_buffer, 1);
}

// Índices AC de baixa frequência em ordem natural 8x8 (row-major) mais sensíveis à re-quantização
constexpr std::array<int, 7> LOW_FREQ_AC_INDICES = {1, 2, 8, 9, 10, 16, 17};

int leadingDigit(int val) {
    int v = std::abs(val);
    if (v == 0) return 0;
    while (v >= 10) {
        v /= 10;
    }
    return v;
}

} // namespace

DctForensicResult DctForensics::analyze(const std::string& filepath) {
    DctForensicResult result;
    QuantizedDctGrid grid;

    // 1. Extrai a grade de blocos 8x8 e coeficientes DCT quantizados direto do bitstream JPEG
    if (!extractQuantizedDct(filepath, grid, result.findings)) {
        result.success = false;
        result.confidence_weight = 0.0;
        result.integrity_score = 0.5;
        return result;
    }

    result.success = true;
    result.blocks_h = grid.blocks_h;
    result.blocks_w = grid.blocks_w;

    // 2. Calcula o passo médio de quantização da luminância (usado para calibrar a Lei de Benford em Q >= 95%)
    double q_sum = 0.0;
    for (uint16_t q_val : grid.luma_qtable) {
        q_sum += static_cast<double>(q_val);
    }
    result.luma_mean_quant_step = q_sum / 64.0;

    // 3. Detecta periodicidade ("efeito pente") nos histogramas globais de coeficientes AC
    analyzeGlobalHistograms(grid, result);

    // 4. Mede divergência da Lei de Benford no primeiro dígito significativo dos coeficientes AC
    result.benford_divergence = computeBenfordDivergence(grid);

    // 5. Localiza regiões adulteradas (splicing / inpainting) bloco a bloco (8x8)
    localizeTamperedRegions(grid, result);

    // 6. Consolida métricas e calcula o score de integridade do módulo
    computeFinalScore(result);

    return result;
}

bool DctForensics::extractQuantizedDct(const std::string& filepath,
                                       QuantizedDctGrid& grid,
                                       std::vector<std::string>& findings) {
    FILE* infile = std::fopen(filepath.c_str(), "rb");
    if (!infile) {
        findings.push_back("DctForensics: Não foi possível abrir o arquivo.");
        return false;
    }

    jpeg_decompress_struct cinfo{};
    JpegDctErrorMgr jerr{};

    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpegDctErrorExit;

    if (setjmp(jerr.setjmp_buffer)) {
        jpeg_destroy_decompress(&cinfo);
        std::fclose(infile);
        findings.push_back("Arquivo não é um bitstream JPEG válido; análise DCT desativada.");
        return false;
    }

    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, infile);
    jpeg_read_header(&cinfo, TRUE);

    if (cinfo.num_components < 1 || cinfo.comp_info == nullptr) {
        jpeg_destroy_decompress(&cinfo);
        std::fclose(infile);
        return false;
    }

    // Copia a tabela DQT de luminância (q2)
    if (cinfo.quant_tbl_ptrs[0] != nullptr) {
        for (int k = 0; k < DCTSIZE2; ++k) {
            grid.luma_qtable[k] = cinfo.quant_tbl_ptrs[0]->quantval[k];
        }
    } else {
        grid.luma_qtable.fill(1);
    }

    // Lê os coeficientes DCT quantizados sem aplicar IDCT nem conversão para pixels
    jvirt_barray_ptr* coef_arrays = jpeg_read_coefficients(&cinfo);
    if (coef_arrays == nullptr) {
        jpeg_destroy_decompress(&cinfo);
        std::fclose(infile);
        return false;
    }

    const jpeg_component_info* luma_comp = &cinfo.comp_info[0];
    grid.blocks_h = static_cast<int>(luma_comp->height_in_blocks);
    grid.blocks_w = static_cast<int>(luma_comp->width_in_blocks);

    if (grid.blocks_h <= 0 || grid.blocks_w <= 0) {
        jpeg_finish_decompress(&cinfo);
        jpeg_destroy_decompress(&cinfo);
        std::fclose(infile);
        return false;
    }

    grid.luma_blocks.resize(static_cast<size_t>(grid.blocks_h) * static_cast<size_t>(grid.blocks_w));

    for (int by = 0; by < grid.blocks_h; ++by) {
        JBLOCKARRAY row_ptrs = (cinfo.mem->access_virt_barray)(
            reinterpret_cast<j_common_ptr>(&cinfo),
            coef_arrays[0],
            static_cast<JDIMENSION>(by),
            static_cast<JDIMENSION>(1),
            FALSE
        );

        for (int bx = 0; bx < grid.blocks_w; ++bx) {
            auto& dst_block = grid.luma_blocks[static_cast<size_t>(by) * grid.blocks_w + bx];
            const JCOEFPTR src_block = row_ptrs[0][bx];
            for (int k = 0; k < 64; ++k) {
                dst_block[k] = static_cast<int16_t>(src_block[k]);
            }
        }
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    std::fclose(infile);
    return true;
}

void DctForensics::analyzeGlobalHistograms(const QuantizedDctGrid& grid, DctForensicResult& result) {
    constexpr int HIST_RADIUS = 64;
    constexpr int HIST_SIZE = 2 * HIST_RADIUS + 1; // [-64 .. +64]

    double best_snr = 0.0;
    int best_period = 1;

    for (int ac_idx : LOW_FREQ_AC_INDICES) {
        std::vector<double> hist(HIST_SIZE, 0.0);
        double total_nonzero = 0.0;

        for (const auto& blk : grid.luma_blocks) {
            int val = blk[ac_idx];
            if (val != 0 && val >= -HIST_RADIUS && val <= HIST_RADIUS) {
                hist[val + HIST_RADIUS] += 1.0;
                total_nonzero += 1.0;
            }
        }

        if (total_nonzero < 200.0) continue;

        // Remove a tendência exponencial (Laplaciana) suavizando com janela de 5 bins
        std::vector<double> detrended(HIST_SIZE, 0.0);
        for (int i = 0; i < HIST_SIZE; ++i) {
            if (i == HIST_RADIUS) continue; // Ignora o pico em zero
            double sum = 0.0;
            int cnt = 0;
            for (int d = -2; d <= 2; ++d) {
                int j = i + d;
                if (j >= 0 && j < HIST_SIZE && j != HIST_RADIUS) {
                    sum += hist[j];
                    cnt++;
                }
            }
            double trend = (cnt > 0) ? (sum / cnt) : 0.0;
            detrended[i] = hist[i] - trend;
        }

        // DFT 1D sobre o resíduo do histograma para detectar o "efeito pente" periódico
        cv::Mat signal(1, HIST_SIZE, CV_64F, detrended.data());
        cv::Mat complex_dft;
        cv::dft(signal, complex_dft, cv::DFT_COMPLEX_OUTPUT);

        cv::Mat planes[2];
        cv::split(complex_dft, planes);
        cv::Mat mag;
        cv::magnitude(planes[0], planes[1], mag);

        // Avalia períodos p entre 2 e 16 (frequência k = round(HIST_SIZE / p))
        int half_n = HIST_SIZE / 2;
        double mean_mag = 0.0;
        for (int k = 4; k < half_n; ++k) {
            mean_mag += mag.at<double>(0, k);
        }
        mean_mag /= std::max(1, half_n - 4);

        for (int p = 2; p <= 16; ++p) {
            int k = static_cast<int>(std::round(static_cast<double>(HIST_SIZE) / p));
            if (k >= 4 && k < half_n) {
                double peak = mag.at<double>(0, k);
                double snr = peak / (mean_mag + 1e-9);
                if (snr > best_snr) {
                    best_snr = snr;
                    best_period = p;
                }
            }
        }
    }

    result.comb_periodicity_score = best_snr;
    result.estimated_primary_period = best_period;

    if (best_snr > 4.2 && best_period >= 2) {
        result.double_compression_detected = true;
        result.findings.push_back(
            "Dupla compressão JPEG detectada via espectro DCT (Efeito Pente SNR = " +
            std::to_string(best_snr) + ", período estimado p = " +
            std::to_string(best_period) + ")."
        );
    }
}

double DctForensics::computeBenfordDivergence(const QuantizedDctGrid& grid) {
    std::array<double, 10> digit_counts{};
    double total_digits = 0.0;

    for (const auto& blk : grid.luma_blocks) {
        for (int k = 1; k < 64; ++k) {
            int d = leadingDigit(blk[k]);
            if (d >= 1 && d <= 9) {
                digit_counts[d] += 1.0;
                total_digits += 1.0;
            }
        }
    }

    if (total_digits < 500.0) return 0.0;

    double chi_sq = 0.0;
    for (int d = 1; d <= 9; ++d) {
        double p_obs = digit_counts[d] / total_digits;
        double p_exp = std::log10(1.0 + 1.0 / static_cast<double>(d));
        double diff = p_obs - p_exp;
        chi_sq += (diff * diff) / p_exp;
    }

    return std::sqrt(chi_sq / 9.0);
}

void DctForensics::localizeTamperedRegions(const QuantizedDctGrid& grid, DctForensicResult& result) {
    const int bh = grid.blocks_h;
    const int bw = grid.blocks_w;
    cv::Mat prob_map = cv::Mat::zeros(bh, bw, CV_64F);

    if (result.double_compression_detected && result.estimated_primary_period >= 2) {
        // Modo A (Lin et al., 2009): Mapa Bayesiano (BPPM) explorando os bins periódicos
        const int p = result.estimated_primary_period;
        const int ac_idx = LOW_FREQ_AC_INDICES[0];

        std::vector<double> mod_hist(p, 1.0);
        for (const auto& blk : grid.luma_blocks) {
            int val = blk[ac_idx];
            if (val != 0) {
                int bin = ((val % p) + p) % p;
                mod_hist[bin] += 1.0;
            }
        }

        double max_bin = *std::max_element(mod_hist.begin(), mod_hist.end());
        for (int r = 0; r < bh; ++r) {
            for (int c = 0; c < bw; ++c) {
                const auto& blk = grid.luma_blocks[static_cast<size_t>(r) * bw + c];
                double posterior_sum = 0.0;
                int active_coeffs = 0;

                for (int idx : LOW_FREQ_AC_INDICES) {
                    int val = blk[idx];
                    if (val != 0) {
                        int bin = ((val % p) + p) % p;
                        double p_double = mod_hist[bin] / max_bin;
                        double p_single = 1.0 / static_cast<double>(p);
                        double post = p_single / (p_single + p_double + 1e-9);
                        posterior_sum += post;
                        active_coeffs++;
                    }
                }

                if (active_coeffs > 0) {
                    prob_map.at<double>(r, c) = std::clamp(posterior_sum / active_coeffs, 0.0, 1.0);
                }
            }
        }
    } else {
        // Modo B (Compressão única): Inconsistência local de energia AC de alta frequência (5x5 blocos)
        cv::Mat hf_energy(bh, bw, CV_64F, cv::Scalar(0.0));
        for (int r = 0; r < bh; ++r) {
            for (int c = 0; c < bw; ++c) {
                const auto& blk = grid.luma_blocks[static_cast<size_t>(r) * bw + c];
                double e = 0.0;
                for (int k = 10; k < 64; ++k) {
                    e += std::abs(static_cast<double>(blk[k]));
                }
                hf_energy.at<double>(r, c) = std::log1p(e);
            }
        }

        cv::Mat local_mean, local_sq_mean;
        cv::blur(hf_energy, local_mean, cv::Size(5, 5));
        cv::blur(hf_energy.mul(hf_energy), local_sq_mean, cv::Size(5, 5));

        for (int r = 0; r < bh; ++r) {
            for (int c = 0; c < bw; ++c) {
                double m = local_mean.at<double>(r, c);
                double var = std::max(0.0, local_sq_mean.at<double>(r, c) - m * m);
                double sd = std::sqrt(var) + 0.35;
                double z = std::abs(hf_energy.at<double>(r, c) - m) / sd;
                prob_map.at<double>(r, c) = std::clamp((z - 2.8) / 3.5, 0.0, 1.0);
            }
        }
    }

    // Suaviza ruído de bloco isolado mantendo regiões contínuas adulteradas
    cv::Mat smooth_prob;
    cv::blur(prob_map, smooth_prob, cv::Size(3, 3));
    result.block_probability_map = smooth_prob;

    int tampered_blocks = 0;
    double max_p = 0.0;
    for (int r = 0; r < bh; ++r) {
        for (int c = 0; c < bw; ++c) {
            double p = smooth_prob.at<double>(r, c);
            if (p > max_p) max_p = p;
            if (p > 0.65) tampered_blocks++;
        }
    }

    result.max_block_anomaly = max_p;
    result.local_tampering_ratio = static_cast<double>(tampered_blocks) / std::max(1, bh * bw);

    if (result.local_tampering_ratio > 0.02) {
        result.findings.push_back(
            "Anomalia localizada nos blocos DCT 8x8 em " +
            std::to_string(result.local_tampering_ratio * 100.0) +
            "% da área (possível splicing ou edição local)."
        );
    }

    // Gera mapa de calor visual na resolução original (8x por bloco)
    cv::Mat prob_8u, upscaled;
    smooth_prob.convertTo(prob_8u, CV_8U, 255.0);
    cv::resize(prob_8u, upscaled, cv::Size(bw * 8, bh * 8), 0, 0, cv::INTER_CUBIC);
    cv::applyColorMap(upscaled, result.tampering_heatmap_bgr, cv::COLORMAP_JET);
}

void DctForensics::computeFinalScore(DctForensicResult& result) {
    double score = 0.95;

    if (result.double_compression_detected) {
        score -= 0.35;
    }

    // Em qualidades muito altas (Q >= 95%, passo médio < 2.0), o ruído do sensor eleva naturalmente o desvio de Benford
    double benford_thresh = (result.luma_mean_quant_step > 0.0 && result.luma_mean_quant_step < 2.0)
                            ? 0.22 : 0.15;

    if (result.benford_divergence > benford_thresh) {
        double benford_pen = std::min(0.20, (result.benford_divergence - benford_thresh) * 0.9);
        if (!result.double_compression_detected && result.local_tampering_ratio <= 0.02) {
            benford_pen = std::min(0.04, benford_pen);
        }
        score -= benford_pen;
        result.findings.push_back(
            "Distorção na distribuição de primeiro dígito AC (Lei de Benford = " +
            std::to_string(result.benford_divergence) + "), compatível com re-quantização."
        );
    }

    if (result.local_tampering_ratio > 0.02) {
        score -= std::min(0.40, result.local_tampering_ratio * 2.5);
    }

    result.integrity_score = std::clamp(score, 0.0, 1.0);
    result.confidence_weight = 0.90;
}