#include "SourceClassifier.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace {

constexpr double PI = 3.14159265358979323846;

struct Offset { int dy; int dx; };

constexpr std::array<Offset, 24> NEIGHBOR_OFFSETS = {{
    {-2, -2}, {-2, -1}, {-2, 0}, {-2, 1}, {-2, 2},
    {-1, -2}, {-1, -1}, {-1, 0}, {-1, 1}, {-1, 2},
    { 0, -2}, { 0, -1},          { 0, 1}, { 0, 2},
    { 1, -2}, { 1, -1}, { 1, 0}, { 1, 1}, { 1, 2},
    { 2, -2}, { 2, -1}, { 2, 0}, { 2, 1}, { 2, 2}
}};

std::vector<double> initialBilinearKernel() {
    std::vector<double> alpha(24, 0.0);
    for (size_t k = 0; k < NEIGHBOR_OFFSETS.size(); ++k) {
        int dy = std::abs(NEIGHBOR_OFFSETS[k].dy);
        int dx = std::abs(NEIGHBOR_OFFSETS[k].dx);
        if (dy <= 1 && dx <= 1) {
            alpha[k] = (dy + dx == 1) ? 0.20 : 0.05;
        }
    }
    return alpha;
}

std::string sourceToString(DeclaredSource s) {
    switch (s) {
        case DeclaredSource::CAMERA:  return "Câmera Digital";
        case DeclaredSource::SCANNER: return "Scanner Óptico";
        case DeclaredSource::PRINT:   return "Captura de Tela (Print)";
        default:                      return "Não Declarada (Modo Cego)";
    }
}

} // namespace

SourceClassificationResult SourceClassifier::analyze(const cv::Mat& bgr_image,
                                                     DeclaredSource declared,
                                                     const MetadataAuditResult* metadata,
                                                     int em_iterations) {
    CV_Assert(!bgr_image.empty() && bgr_image.channels() == 3);

    SourceClassificationResult result;

    const int crop_w = std::min(512, bgr_image.cols) & ~1;
    const int crop_h = std::min(512, bgr_image.rows) & ~1;

    // Seleciona a melhor ROI 512x512 (centro ou quadrantes) com maior fração de pixels
    // não saturados e textura útil, evitando que céu/fundo chapado no centro oculte o CFA
    cv::Mat gray_tmp;
    cv::cvtColor(bgr_image, gray_tmp, cv::COLOR_BGR2GRAY);

    std::vector<cv::Point> candidates;
    candidates.emplace_back(((bgr_image.cols - crop_w) / 2) & ~1,
                            ((bgr_image.rows - crop_h) / 2) & ~1);
    if (bgr_image.cols >= crop_w + 64 && bgr_image.rows >= crop_h + 64) {
        const int x_left  = (bgr_image.cols / 8) & ~1;
        const int x_right = std::max(0, (bgr_image.cols - crop_w - bgr_image.cols / 8)) & ~1;
        const int y_top   = (bgr_image.rows / 8) & ~1;
        const int y_bot   = std::max(0, (bgr_image.rows - crop_h - bgr_image.rows / 8)) & ~1;
        candidates.emplace_back(x_left, y_top);
        candidates.emplace_back(x_right, y_top);
        candidates.emplace_back(x_left, y_bot);
        candidates.emplace_back(x_right, y_bot);
    }

    cv::Rect best_rect(candidates[0].x, candidates[0].y, crop_w, crop_h);
    double best_roi_score = -1.0;
    for (const auto& pt : candidates) {
        cv::Rect r(pt.x, pt.y, crop_w, crop_h);
        cv::Mat g_roi = gray_tmp(r);
        cv::Mat mid_mask = (g_roi > 15) & (g_roi < 240);
        double mid_ratio = static_cast<double>(cv::countNonZero(mid_mask)) / std::max(1, crop_w * crop_h);
        cv::Scalar m_g, s_g;
        cv::meanStdDev(g_roi, m_g, s_g, mid_mask);
        // Prefere regiões com boa fração de meio-tom e contraste moderado (evita chapado puro)
        double roi_score = mid_ratio * std::min(1.0, s_g[0] / 18.0);
        if (roi_score > best_roi_score) {
            best_roi_score = roi_score;
            best_rect = r;
        }
    }

    cv::Mat roi = bgr_image(best_rect);

    // 1. Executa o algoritmo EM de Popescu & Farid nos canais B, G, R
    result.cfa = evaluateBayerPeriodicity(roi, em_iterations);

    // 2. Extrai assinaturas complementares de ruído físico
    analyzePhysicalNoiseSignatures(bgr_image, result);

    // 3. Calcula probabilidades Bayesianas integrando evidências físicas e metadados estruturais
    computeClassProbabilitiesAndScore(declared, metadata, result);

    return result;
}

cv::Mat SourceClassifier::runEmDemosaicingChannel(const cv::Mat& channel_64f,
                                                  int max_iterations,
                                                  std::vector<double>& out_kernel) {
    const int rows = channel_64f.rows;
    const int cols = channel_64f.cols;
    const int pad = 2;
    const int valid_h = rows - 2 * pad;
    const int valid_w = cols - 2 * pad;
    const int N = valid_h * valid_w;
    constexpr int K = 24;

    cv::Mat X(N, K, CV_64F);
    std::vector<double> y(N);

    int row_idx = 0;
    for (int r = pad; r < rows - pad; ++r) {
        double* x_ptr = X.ptr<double>(row_idx);
        for (int c = pad; c < cols - pad; ++c) {
            y[row_idx] = channel_64f.at<double>(r, c);
            for (int k = 0; k < K; ++k) {
                x_ptr[k] = channel_64f.at<double>(r + NEIGHBOR_OFFSETS[k].dy,
                                                  c + NEIGHBOR_OFFSETS[k].dx);
            }
            row_idx++;
            if (row_idx < N) x_ptr = X.ptr<double>(row_idx);
        }
    }

    std::vector<double> alpha = initialBilinearKernel();
    std::vector<double> weights(N, 0.5);
    std::vector<double> residuals(N, 0.0);

    double sigma_sq = 4.0;
    constexpr double p0 = 1.0 / 256.0;

    cv::Mat XtWX(K, K, CV_64F);
    cv::Mat XtWy(K, 1, CV_64F);
    cv::Mat alpha_mat(K, 1, CV_64F);

    for (int iter = 0; iter < max_iterations; ++iter) {
        const double norm_factor = 1.0 / std::sqrt(2.0 * PI * sigma_sq);
        const double inv_two_sigma_sq = 1.0 / (2.0 * sigma_sq);
        double sum_w = 0.0;

        for (int i = 0; i < N; ++i) {
            const double* x_ptr = X.ptr<double>(i);
            double pred = 0.0;
            for (int k = 0; k < K; ++k) {
                pred += alpha[k] * x_ptr[k];
            }
            double err = y[i] - pred;
            residuals[i] = err;

            double p_m1 = norm_factor * std::exp(-(err * err) * inv_two_sigma_sq);
            double w = p_m1 / (p_m1 + p0 + 1e-18);
            weights[i] = w;
            sum_w += w;
        }

        if (sum_w < 10.0) break;

        XtWX.setTo(0.0);
        XtWy.setTo(0.0);

        for (int i = 0; i < N; ++i) {
            const double w = weights[i];
            if (w < 1e-6) continue;

            const double* x_ptr = X.ptr<double>(i);
            for (int r = 0; r < K; ++r) {
                const double wxr = w * x_ptr[r];
                XtWy.at<double>(r, 0) += wxr * y[i];
                double* mat_row = XtWX.ptr<double>(r);
                for (int c = r; c < K; ++c) {
                    mat_row[c] += wxr * x_ptr[c];
                }
            }
        }

        for (int r = 0; r < K; ++r) {
            XtWX.at<double>(r, r) += 1e-5;
            for (int c = 0; c < r; ++c) {
                XtWX.at<double>(r, c) = XtWX.at<double>(c, r);
            }
        }

        cv::solve(XtWX, XtWy, alpha_mat, cv::DECOMP_CHOLESKY);

        double max_diff = 0.0;
        for (int k = 0; k < K; ++k) {
            double new_a = alpha_mat.at<double>(k, 0);
            max_diff = std::max(max_diff, std::abs(new_a - alpha[k]));
            alpha[k] = new_a;
        }

        double weighted_err_sq = 0.0;
        for (int i = 0; i < N; ++i) {
            weighted_err_sq += weights[i] * residuals[i] * residuals[i];
        }
        sigma_sq = std::max(0.25, weighted_err_sq / sum_w);

        if (max_diff < 1e-4 && iter >= 4) break;
    }

    out_kernel = alpha;

    cv::Mat prob_map(valid_h, valid_w, CV_64F);
    for (int r = 0; r < valid_h; ++r) {
        std::memcpy(prob_map.ptr<double>(r), &weights[r * valid_w], valid_w * sizeof(double));
    }
    return prob_map;
}

double SourceClassifier::measureSpectrumBayerPeaks(const cv::Mat& prob_map,
                                                   bool check_diagonal,
                                                   bool check_axial,
                                                   double* out_prominence,
                                                   cv::Mat* out_log_spectrum) {
    cv::Mat centered = prob_map - cv::mean(prob_map)[0];
    cv::Mat hann;
    cv::createHanningWindow(hann, centered.size(), CV_64F);
    cv::Mat windowed = centered.mul(hann);

    cv::Mat complex_spec;
    cv::dft(windowed, complex_spec, cv::DFT_COMPLEX_OUTPUT);

    cv::Mat planes[2];
    cv::split(complex_spec, planes);
    cv::Mat mag;
    cv::magnitude(planes[0], planes[1], mag);

    const int H = mag.rows;
    const int W = mag.cols;

    // Mede o pico 3x3 e a sua proeminência real contra o anel externo (raio 3..6)
    auto localPeakAndProminence = [&](int cy, int cx) -> std::pair<double, double> {
        double best = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int y = (cy + dy + H) % H;
                int x = (cx + dx + W) % W;
                best = std::max(best, mag.at<double>(y, x));
            }
        }

        std::vector<double> ring;
        ring.reserve(160);
        for (int dy = -6; dy <= 6; ++dy) {
            for (int dx = -6; dx <= 6; ++dx) {
                if (std::abs(dy) <= 1 && std::abs(dx) <= 1) continue;
                int y = (cy + dy + H) % H;
                int x = (cx + dx + W) % W;
                ring.push_back(mag.at<double>(y, x));
            }
        }
        double ring_p90 = 1e-9;
        if (!ring.empty()) {
            size_t idx = (ring.size() * 90) / 100;
            std::nth_element(ring.begin(), ring.begin() + idx, ring.end());
            ring_p90 = std::max(1e-9, ring[idx]);
        }
        return {best, best / ring_p90};
    };

    double target_peak = 0.0;
    double best_prominence = 0.0;

    if (check_diagonal) {
        auto [pk, prom] = localPeakAndProminence(H / 2, W / 2);
        target_peak = std::max(target_peak, pk);
        best_prominence = std::max(best_prominence, prom);
    }
    if (check_axial) {
        auto [pk1, prom1] = localPeakAndProminence(H / 2, 0);
        auto [pk2, prom2] = localPeakAndProminence(0, W / 2);
        target_peak = std::max({target_peak, pk1, pk2});
        best_prominence = std::max({best_prominence, prom1, prom2});
    }

    std::vector<double> bg_samples;
    bg_samples.reserve((H * W) / 4);
    for (int r = H / 8; r < H - H / 8; r += 2) {
        for (int c = W / 8; c < W - W / 8; c += 2) {
            if (std::abs(r - H / 2) <= 3 && std::abs(c - W / 2) <= 3) continue;
            bg_samples.push_back(mag.at<double>(r, c));
        }
    }

    double median_bg = 1e-9;
    if (!bg_samples.empty()) {
        std::nth_element(bg_samples.begin(),
                         bg_samples.begin() + bg_samples.size() / 2,
                         bg_samples.end());
        median_bg = std::max(1e-9, bg_samples[bg_samples.size() / 2]);
    }

    if (out_prominence) {
        *out_prominence = best_prominence;
    }

    if (out_log_spectrum) {
        cv::Mat log_mag;
        cv::log(mag + 1.0, log_mag);

        int cx = log_mag.cols / 2;
        int cy = log_mag.rows / 2;
        cv::Mat q0(log_mag, cv::Rect(0, 0, cx, cy));
        cv::Mat q1(log_mag, cv::Rect(cx, 0, cx, cy));
        cv::Mat q2(log_mag, cv::Rect(0, cy, cx, cy));
        cv::Mat q3(log_mag, cv::Rect(cx, cy, cx, cy));
        cv::Mat tmp;
        q0.copyTo(tmp); q3.copyTo(q0); tmp.copyTo(q3);
        q1.copyTo(tmp); q2.copyTo(q1); tmp.copyTo(q2);

        *out_log_spectrum = log_mag;
    }

    return target_peak / median_bg;
}

CfaEmMetrics SourceClassifier::evaluateBayerPeriodicity(const cv::Mat& bgr_roi, int em_iterations) {
    CfaEmMetrics metrics;

    cv::Mat bgr_64f;
    bgr_roi.convertTo(bgr_64f, CV_64F);
    std::vector<cv::Mat> ch(3);
    cv::split(bgr_64f, ch);

    std::vector<double> k_b, k_g, k_r;
    cv::Mat prob_b = runEmDemosaicingChannel(ch[0], em_iterations, k_b);
    cv::Mat prob_g = runEmDemosaicingChannel(ch[1], em_iterations, k_g);
    cv::Mat prob_r = runEmDemosaicingChannel(ch[2], em_iterations, k_r);

    metrics.probability_map_green = prob_g;

    double prom_g = 0.0, prom_r = 0.0, prom_b = 0.0;
    cv::Mat log_spec_g;
    metrics.green_diagonal_peak_snr = measureSpectrumBayerPeaks(prob_g, true, false, &prom_g, &log_spec_g);

    double peak_r = measureSpectrumBayerPeaks(prob_r, true, true, &prom_r, nullptr);
    double peak_b = measureSpectrumBayerPeaks(prob_b, true, true, &prom_b, nullptr);
    metrics.rb_axial_peak_snr = 0.5 * (peak_r + peak_b);

    metrics.combined_cfa_score = std::max(metrics.green_diagonal_peak_snr,
                                          0.6 * metrics.green_diagonal_peak_snr + 0.4 * metrics.rb_axial_peak_snr);
    metrics.peak_prominence = std::max({prom_g, prom_r, prom_b});

    metrics.cfa_grid_detected = (metrics.combined_cfa_score > 4.8 && metrics.peak_prominence > 1.35);

    cv::Mat norm_spec, spec_8u;
    cv::normalize(log_spec_g, norm_spec, 0, 255, cv::NORM_MINMAX);
    norm_spec.convertTo(spec_8u, CV_8U);
    cv::applyColorMap(spec_8u, metrics.cfa_spectrum_heatmap_bgr, cv::COLORMAP_JET);

    return metrics;
}

void SourceClassifier::analyzePhysicalNoiseSignatures(const cv::Mat& bgr_image,
                                                      SourceClassificationResult& result) {
    cv::Mat gray, gray_64f;
    cv::cvtColor(bgr_image, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray_64f, CV_64F);

    static const cv::Mat hp_kernel = (cv::Mat_<double>(3, 3) <<
        -1.0,  2.0, -1.0,
         2.0, -4.0,  2.0,
        -1.0,  2.0, -1.0) / 4.0;

    cv::Mat residual;
    cv::filter2D(gray_64f, residual, CV_64F, hp_kernel, cv::Point(-1, -1), 0.0, cv::BORDER_REFLECT_101);

    cv::Mat gx, gy, grad_mag;
    cv::Sobel(gray_64f, gx, CV_64F, 1, 0, 3);
    cv::Sobel(gray_64f, gy, CV_64F, 0, 1, 3);
    cv::magnitude(gx, gy, grad_mag);

    double sq_sum = 0.0;
    long flat_count = 0;
    for (int r = 2; r < gray_64f.rows - 2; ++r) {
        const double* p_grad = grad_mag.ptr<double>(r);
        const double* p_res  = residual.ptr<double>(r);
        const double* p_img  = gray_64f.ptr<double>(r);
        for (int c = 2; c < gray_64f.cols - 2; ++c) {
            if (p_grad[c] < 6.0 && p_img[c] > 10.0 && p_img[c] < 245.0) {
                sq_sum += p_res[c] * p_res[c];
                flat_count++;
            }
        }
    }
    result.flat_region_noise_std = (flat_count > 100) ? std::sqrt(sq_sum / flat_count) : 0.0;

    // Anisotropia 1D de varredura linear (Scanner):
    // Usa resíduo isotrópico (gray - blur 3x3) que PRESERVA faixas 1D constantes ao longo de linhas/colunas
    // (o kernel SRM [-1,2,-1; 2,-4,2; -1,2,-1] tem soma zero por linha e coluna e anularia sinal 1D puro!)
    // Avaliado exclusivamente em pixels planos e não saturados para evitar interferência de linhas de texto.
    cv::Mat blurred_3x3;
    cv::GaussianBlur(gray_64f, blurred_3x3, cv::Size(3, 3), 0.85, 0.85, cv::BORDER_REFLECT_101);
    cv::Mat scan_res = gray_64f - blurred_3x3;

    const int H = gray_64f.rows;
    const int W = gray_64f.cols;
    std::vector<double> row_sum(H, 0.0), col_sum(W, 0.0);
    std::vector<int> row_cnt(H, 0), col_cnt(W, 0);
    double scan_sum = 0.0;
    double scan_sq_sum = 0.0;
    long scan_cnt = 0;

    for (int r = 2; r < H - 2; ++r) {
        // Ignora fronteiras de blocos 8x8 para evitar falsos positivos de bloqueio JPEG em Q <= 75
        if ((r & 7) == 0 || (r & 7) == 7) continue;
        const double* p_grad = grad_mag.ptr<double>(r);
        const double* p_img  = gray_64f.ptr<double>(r);
        const double* p_sres = scan_res.ptr<double>(r);
        for (int c = 2; c < W - 2; ++c) {
            if ((c & 7) == 0 || (c & 7) == 7) continue;
            if (p_grad[c] < 12.0 && p_img[c] > 10.0 && p_img[c] < 248.0) {
                double v = p_sres[c];
                row_sum[r] += v;
                row_cnt[r]++;
                col_sum[c] += v;
                col_cnt[c]++;
                scan_sum += v;
                scan_sq_sum += v * v;
                scan_cnt++;
            }
        }
    }

    if (scan_cnt > 200) {
        double mean_all = scan_sum / static_cast<double>(scan_cnt);
        double var_all = (scan_sq_sum / static_cast<double>(scan_cnt)) - mean_all * mean_all;
        if (var_all > 0.01) { // Exige piso mínimo de ruído para evitar divisão por ruído zero em prints lisos
            double acc_r = 0.0;
            int valid_r = 0;
            for (int r = 2; r < H - 2; ++r) {
                if (row_cnt[r] >= 24) {
                    double mr = (row_sum[r] / row_cnt[r]) - mean_all;
                    acc_r += static_cast<double>(row_cnt[r]) * mr * mr;
                    valid_r++;
                }
            }
            double acc_c = 0.0;
            int valid_c = 0;
            for (int c = 2; c < W - 2; ++c) {
                if (col_cnt[c] >= 24) {
                    double mc = (col_sum[c] / col_cnt[c]) - mean_all;
                    acc_c += static_cast<double>(col_cnt[c]) * mc * mc;
                    valid_c++;
                }
            }
            double ratio_rows = (valid_r >= 12) ? ((acc_r / valid_r) / var_all) : 0.0;
            double ratio_cols = (valid_c >= 12) ? ((acc_c / valid_c) / var_all) : 0.0;
            // Anisotropia direcional verdadeira: um eixo de varredura forte contra eixo ortogonal normal
            double major_r = std::max(ratio_rows, ratio_cols);
            double minor_r = std::min(ratio_rows, ratio_cols);
            result.scanner_1d_anisotropy = major_r / std::max(1.0, minor_r);
        } else {
            result.scanner_1d_anisotropy = 0.0;
        }
    } else {
        result.scanner_1d_anisotropy = 0.0;
    }

    std::array<double, 4> bin_sq{};
    std::array<long, 4> bin_cnt{};
    for (int r = 2; r < gray_64f.rows - 2; ++r) {
        const double* p_img = gray_64f.ptr<double>(r);
        const double* p_res = residual.ptr<double>(r);
        for (int c = 2; c < gray_64f.cols - 2; ++c) {
            double v = p_img[c];
            if (v < 15.0 || v > 240.0) continue;
            int b = std::min(3, static_cast<int>((v / 256.0) * 4.0));
            bin_sq[b] += p_res[c] * p_res[c];
            bin_cnt[b]++;
        }
    }
    int inc = 0;
    double prev_var = -1.0;
    for (int b = 0; b < 4; ++b) {
        if (bin_cnt[b] > 100) {
            double var = bin_sq[b] / bin_cnt[b];
            if (prev_var >= 0.0 && var > prev_var) inc++;
            prev_var = var;
        }
    }
    result.multiplicative_noise_slope = inc / 3.0;
}

void SourceClassifier::computeClassProbabilitiesAndScore(DeclaredSource declared,
                                                         const MetadataAuditResult* metadata,
                                                         SourceClassificationResult& result) {
    double logit_camera  = 0.0;
    double logit_scanner = 0.0;
    double logit_print   = 0.0;

    bool has_screen_dpi  = false;
    bool has_scanner_dpi = false;
    bool is_jpeg_file    = false;
    if (metadata != nullptr) {
        is_jpeg_file    = metadata->is_valid_jpeg;
        has_screen_dpi  = metadata->has_screen_dpi;
        has_scanner_dpi = metadata->has_scanner_dpi;
    }

    // Um pico Bayer residual é genuíno se tiver SNR > 1.25 E proeminência real acima do fundo
    // (ou se vier de um bitstream JPEG original de câmera sem DPI de monitor ou scanner)
    const bool genuine_residual_cfa = (result.cfa.combined_cfa_score > 1.25 &&
                                       !has_screen_dpi && !has_scanner_dpi &&
                                       (result.cfa.peak_prominence > 1.16 || is_jpeg_file));

    // Evidência 1: Periodicidade CFA (assinatura exclusiva de câmeras com filtro Bayer)
    if (result.cfa.cfa_grid_detected) {
        logit_camera  += 3.2;
        logit_scanner -= 2.0;
        logit_print   -= 2.5;
        result.findings.push_back(
            "Periodicidade de demosaicing CFA detectada via EM (SNR espectral = " +
            std::to_string(result.cfa.combined_cfa_score) + "): confirma interpolação de filtro Bayer."
        );
    } else if (genuine_residual_cfa) {
        logit_camera  += 0.8;
        logit_scanner -= 0.6;
        logit_print   -= 1.2;
        result.findings.push_back(
            "Periodicidade CFA residual detectada (SNR = " +
            std::to_string(result.cfa.combined_cfa_score) +
            "): grade Bayer parcialmente atenuada por compressão JPEG."
        );
    } else {
        logit_camera -= 1.0;
        logit_print  += 0.7;
        result.findings.push_back(
            "Ausência de picos periódicos CFA nos cantos/eixos (SNR = " +
            std::to_string(result.cfa.combined_cfa_score) + ", proeminência = " +
            std::to_string(result.cfa.peak_prominence) +
            "): indica captura sem filtro Bayer direto (Print/Scanner) ou destruição por reamostragem."
        );
    }

    // Evidência 2: Densidade óptica de monitor (Print) ou de digitalizador óptico (Scanner)
    if (has_screen_dpi && !result.cfa.cfa_grid_detected) {
        logit_print   += 3.8;
        logit_camera  -= 1.8;
        logit_scanner -= 1.8;
        result.findings.push_back(
            "Densidade óptica típica de monitor/tela detectada em conjunto com ausência de grade Bayer: "
            "assinatura consistente com captura de tela (Print)."
        );
    } else if (has_scanner_dpi && !result.cfa.cfa_grid_detected) {
        logit_scanner += 2.8;
        logit_camera  -= 1.2;
        logit_print   -= 1.6;
        result.findings.push_back(
            "Densidade óptica padrão de digitalização (200-1200 DPI) em conjunto com ausência de grade Bayer: "
            "assinatura consistente com Scanner Óptico."
        );
    }

    // Evidência 3: Piso de ruído em regiões planas (Print UI vs. Print de foto vs. Sensor óptico)
    if (result.flat_region_noise_std < 0.18) {
        logit_print   += 3.4;
        logit_camera  -= 1.8;
        logit_scanner -= 1.8;
        result.findings.push_back(
            "Piso de ruído próximo a zero em áreas uniformes (std = " +
            std::to_string(result.flat_region_noise_std) + "): assinatura de renderização digital (Print/Sintético)."
        );
    } else if (!genuine_residual_cfa && !result.cfa.cfa_grid_detected && !is_jpeg_file && !has_scanner_dpi &&
               result.flat_region_noise_std > 1.05 && result.scanner_1d_anisotropy < 2.2) {
        // Print de tela de uma fotografia conserva granulação reamostrada, mas sem grade CFA
        logit_print   += 2.2;
        logit_camera  -= 0.8;
        logit_scanner -= 1.0;
        result.findings.push_back(
            "Ruído espacial reamostrado sem periodicidade Bayer (std = " +
            std::to_string(result.flat_region_noise_std) +
            "): compatível com fotografia re-exibida e capturada em tela (Print)."
        );
    } else {
        if (!has_screen_dpi) {
            logit_print   -= 2.2;
            logit_camera  += 0.8 + result.multiplicative_noise_slope;
            logit_scanner += 0.8;
        }
    }

    // Evidência 4: Anisotropia de varredura linear 1D (Scanner) vs. Isotropia 2D (Câmera)
    // Câmeras CMOS reais podem apresentar leve row-banding (1D ~ 2..6), enquanto scanners lineares
    // exibem anisotropia direcional muito superior (> 12.0).
    if (result.flat_region_noise_std >= 0.18) {
        if (!result.cfa.cfa_grid_detected && result.scanner_1d_anisotropy > 12.0) {
            logit_scanner += 3.2;
            logit_camera  -= 1.6;
            logit_print   -= 1.4;
            result.findings.push_back(
                "Ruído unidimensional anisotrópico detectado (razão 1D = " +
                std::to_string(result.scanner_1d_anisotropy) + "): compatível com sensor de varredura linear (Scanner)."
            );
        } else if (result.scanner_1d_anisotropy < 6.0 && !has_scanner_dpi) {
            logit_scanner -= 2.2;
            if (!has_screen_dpi) {
                logit_camera += 1.4;
            }
        }
    }

    double max_l = std::max({logit_camera, logit_scanner, logit_print});
    double exp_c = std::exp(logit_camera - max_l);
    double exp_s = std::exp(logit_scanner - max_l);
    double exp_p = std::exp(logit_print - max_l);
    double sum_e = exp_c + exp_s + exp_p;

    result.prob_camera  = exp_c / sum_e;
    result.prob_scanner = exp_s / sum_e;
    result.prob_print   = exp_p / sum_e;

    if (result.prob_camera >= result.prob_scanner && result.prob_camera >= result.prob_print) {
        result.inferred_source = DeclaredSource::CAMERA;
    } else if (result.prob_scanner >= result.prob_camera && result.prob_scanner >= result.prob_print) {
        result.inferred_source = DeclaredSource::SCANNER;
    } else {
        result.inferred_source = DeclaredSource::PRINT;
    }

    if (declared == DeclaredSource::UNKNOWN) {
        double top_prob = std::max({result.prob_camera, result.prob_scanner, result.prob_print});
        result.integrity_score = std::clamp(0.45 + 0.50 * top_prob, 0.0, 1.0);
        result.confidence_weight = 0.80;
        result.findings.push_back(
            "Modo Cego: Fonte mais provável inferida = " + sourceToString(result.inferred_source) +
            " (" + std::to_string(static_cast<int>(top_prob * 100.0)) + "%)."
        );
    } else {
        double claimed_prob = 0.0;
        if (declared == DeclaredSource::CAMERA)  claimed_prob = result.prob_camera;
        if (declared == DeclaredSource::SCANNER) claimed_prob = result.prob_scanner;
        if (declared == DeclaredSource::PRINT)   claimed_prob = result.prob_print;

        result.integrity_score = std::clamp(claimed_prob, 0.05, 0.98);
        result.confidence_weight = 0.95;

        if (declared != result.inferred_source && claimed_prob < 0.35) {
            result.findings.push_back(
                "CONTRADIÇÃO DE FONTE: Usuário declarou '" + sourceToString(declared) +
                "', mas os artefatos físicos apontam para '" + sourceToString(result.inferred_source) + "'."
            );
        } else {
            result.findings.push_back(
                "CONFIRMAÇÃO DE FONTE: Artefatos físicos compatíveis com a origem declarada (" +
                sourceToString(declared) + ")."
            );
        }
    }
}