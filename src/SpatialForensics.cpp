#include "SpatialForensics.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

struct ElaInternal {
    ElaAnalysisResult result;
    cv::Mat block_mask; // CV_8U (bh x bw)
};

struct YcbcrInternal {
    YcbcrNoiseResult result;
    cv::Mat window_mask;         // CV_8U (gh x gw)
    double cluster_peak_corr = 0.0;
    double cluster_contrast  = 0.0;
    double cluster_density   = 0.0;
    int max_cluster_windows  = 0;
};

cv::Mat extractSrmResidualInternal(const cv::Mat& channel_64f) {
    static const cv::Mat srm_kernel = (cv::Mat_<double>(3, 3) <<
        -1.0,  2.0, -1.0,
         2.0, -4.0,  2.0,
        -1.0,  2.0, -1.0) / 4.0;

    cv::Mat residual;
    cv::filter2D(channel_64f, residual, CV_64F, srm_kernel, cv::Point(-1, -1), 0.0, cv::BORDER_REFLECT_101);
    return residual;
}

double computeMaskedPearsonCorrelation(const cv::Mat& mat_a,
                                       const cv::Mat& mat_b,
                                       const cv::Mat& valid_mask,
                                       int& out_valid_count) {
    CV_Assert(mat_a.size() == mat_b.size() && mat_a.size() == valid_mask.size());
    CV_Assert(mat_a.type() == CV_64F && mat_b.type() == CV_64F && valid_mask.type() == CV_8U);

    double sum_a = 0.0;
    double sum_b = 0.0;
    int count = 0;

    for (int r = 0; r < mat_a.rows; ++r) {
        const double* pa = mat_a.ptr<double>(r);
        const double* pb = mat_b.ptr<double>(r);
        const uchar* pm  = valid_mask.ptr<uchar>(r);
        for (int c = 0; c < mat_a.cols; ++c) {
            if (pm[c]) {
                sum_a += pa[c];
                sum_b += pb[c];
                count++;
            }
        }
    }

    out_valid_count = count;
    if (count < 32) return 0.0;

    const double mean_a = sum_a / count;
    const double mean_b = sum_b / count;

    double cov = 0.0;
    double var_a = 0.0;
    double var_b = 0.0;

    for (int r = 0; r < mat_a.rows; ++r) {
        const double* pa = mat_a.ptr<double>(r);
        const double* pb = mat_b.ptr<double>(r);
        const uchar* pm  = valid_mask.ptr<uchar>(r);
        for (int c = 0; c < mat_a.cols; ++c) {
            if (pm[c]) {
                double da = pa[c] - mean_a;
                double db = pb[c] - mean_b;
                cov   += da * db;
                var_a += da * da;
                var_b += db * db;
            }
        }
    }

    double denom = std::sqrt(var_a * var_b);
    if (denom < 1e-12) return 0.0;
    return std::clamp(cov / denom, -1.0, 1.0);
}

ElaInternal runElaInternal(const cv::Mat& bgr_image, int jpeg_quality, bool is_screen_capture) {
    ElaInternal out;
    ElaAnalysisResult& res = out.result;

    std::vector<uchar> encoded_buf;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality};
    cv::imencode(".jpg", bgr_image, encoded_buf, params);

    cv::Mat recompressed = cv::imdecode(encoded_buf, cv::IMREAD_COLOR);

    cv::Mat orig_64f, recomp_64f, diff_64f;
    bgr_image.convertTo(orig_64f, CV_64F);
    recompressed.convertTo(recomp_64f, CV_64F);
    cv::absdiff(orig_64f, recomp_64f, diff_64f);

    cv::Mat amplified;
    diff_64f.convertTo(amplified, CV_8U, 15.0);
    res.ela_amplified_bgr = amplified;

    std::vector<cv::Mat> ch(3);
    cv::split(diff_64f, ch);
    cv::Mat error_mag = (ch[0] + ch[1] + ch[2]) / 3.0;

    cv::Scalar mean_err, std_err;
    cv::meanStdDev(error_mag, mean_err, std_err);
    res.global_mean_error = mean_err[0];
    res.global_std_error = std_err[0];

    const int block_size = 16;
    const int bh = error_mag.rows / block_size;
    const int bw = error_mag.cols / block_size;

    if (bh < 4 || bw < 4) {
        res.ela_anomaly_heatmap_bgr = amplified.clone();
        out.block_mask = cv::Mat::zeros(std::max(1, bh), std::max(1, bw), CV_8U);
        return out;
    }

    cv::Mat block_energy(bh, bw, CV_64F);
    std::vector<double> all_energies;
    all_energies.reserve(static_cast<size_t>(bh) * bw);

    for (int y = 0; y < bh; ++y) {
        for (int x = 0; x < bw; ++x) {
            cv::Rect roi(x * block_size, y * block_size, block_size, block_size);
            double m = cv::mean(error_mag(roi))[0];
            block_energy.at<double>(y, x) = m;
            all_energies.push_back(m);
        }
    }

    std::nth_element(all_energies.begin(),
                     all_energies.begin() + all_energies.size() / 2,
                     all_energies.end());
    double median_energy = all_energies[all_energies.size() / 2];

    std::vector<double> abs_devs(all_energies.size());
    for (size_t i = 0; i < all_energies.size(); ++i) {
        abs_devs[i] = std::abs(all_energies[i] - median_energy);
    }
    std::nth_element(abs_devs.begin(),
                     abs_devs.begin() + abs_devs.size() / 2,
                     abs_devs.end());
    double mad = abs_devs[abs_devs.size() / 2];
    double robust_sigma = 1.4826 * mad + 1e-6;

    const int rad = 7;
    cv::Mat local_med_64f(bh, bw, CV_64F);
    cv::Mat local_mad_64f(bh, bw, CV_64F);
    std::vector<double> win_vals;
    win_vals.reserve(static_cast<size_t>((2 * rad + 1) * (2 * rad + 1)));

    for (int y = 0; y < bh; ++y) {
        const int y0 = std::max(0, y - rad);
        const int y1 = std::min(bh - 1, y + rad);
        for (int x = 0; x < bw; ++x) {
            const int x0 = std::max(0, x - rad);
            const int x1 = std::min(bw - 1, x + rad);
            win_vals.clear();
            for (int wy = y0; wy <= y1; ++wy) {
                const double* row_p = block_energy.ptr<double>(wy);
                for (int wx = x0; wx <= x1; ++wx) {
                    win_vals.push_back(row_p[wx]);
                }
            }
            const size_t mid = win_vals.size() / 2;
            std::nth_element(win_vals.begin(), win_vals.begin() + mid, win_vals.end());
            const double med = win_vals[mid];
            local_med_64f.at<double>(y, x) = med;

            for (double& v : win_vals) {
                v = std::abs(v - med);
            }
            std::nth_element(win_vals.begin(), win_vals.begin() + mid, win_vals.end());
            local_mad_64f.at<double>(y, x) = win_vals[mid];
        }
    }

    // Em prints de tela sem perdas (PNG), bordas nítidas têm salto maior de recompressão
    const double sigma_floor = is_screen_capture ? 0.55 : 0.30;
    const double min_diff_threshold = is_screen_capture ? 1.80 : 1.05;

    cv::Mat z_map(bh, bw, CV_64F);
    cv::Mat anomaly_mask = cv::Mat::zeros(bh, bw, CV_8U);
    int anomalous_blocks = 0;
    double max_z = 0.0;

    for (int y = 0; y < bh; ++y) {
        for (int x = 0; x < bw; ++x) {
            double val = block_energy.at<double>(y, x);
            double z_global = std::abs(val - median_energy) / robust_sigma;

            double l_med = local_med_64f.at<double>(y, x);
            double l_mad = local_mad_64f.at<double>(y, x);
            double local_sigma = 1.4826 * l_mad + sigma_floor;
            double z_local = std::abs(val - l_med) / local_sigma;

            double z = std::max(0.6 * z_global + 0.4 * z_local, 0.90 * z_local);
            z_map.at<double>(y, x) = z;
            if (z > max_z) max_z = z;

            if (z_local > 4.0 && std::abs(val - l_med) > min_diff_threshold) {
                anomalous_blocks++;
                anomaly_mask.at<uchar>(y, x) = 255;
            }
        }
    }

    cv::Mat closed_mask;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(anomaly_mask, closed_mask, cv::MORPH_CLOSE, kernel);
    out.block_mask = closed_mask;

    cv::Mat labels, stats, centroids;
    int num_labels = cv::connectedComponentsWithStats(closed_mask, labels, stats, centroids, 8, CV_32S);
    int max_cluster_blocks = 0;
    for (int i = 1; i < num_labels; ++i) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area > max_cluster_blocks) {
            max_cluster_blocks = area;
        }
    }
    int min_cluster_threshold = std::max(8, (bh * bw) / 3200);

    double cluster_concentration = (anomalous_blocks > 0)
        ? (static_cast<double>(max_cluster_blocks) / static_cast<double>(anomalous_blocks))
        : 0.0;
    const double min_concentration = is_screen_capture ? 0.32 : 0.18;

    res.max_block_zscore = max_z;
    res.local_anomaly_ratio = static_cast<double>(anomalous_blocks) / (bh * bw);

    bool global_ratio_trigger = (res.local_anomaly_ratio > 0.015 &&
                                 res.local_anomaly_ratio < 0.75 &&
                                 cluster_concentration >= min_concentration &&
                                 max_z > 5.5);
    bool coherent_cluster_trigger = (max_cluster_blocks >= min_cluster_threshold &&
                                     cluster_concentration >= min_concentration &&
                                     res.local_anomaly_ratio < 0.65 &&
                                     max_z > 5.0);

    res.local_manipulation_detected = (global_ratio_trigger || coherent_cluster_trigger);

    cv::Mat clamped_z, prob_map;
    cv::min(z_map, 12.0, clamped_z);
    cv::GaussianBlur(clamped_z, prob_map, cv::Size(3, 3), 0.8);
    cv::normalize(prob_map, prob_map, 0, 255, cv::NORM_MINMAX);

    cv::Mat prob_8u, upscaled;
    prob_map.convertTo(prob_8u, CV_8U);
    cv::resize(prob_8u, upscaled, bgr_image.size(), 0, 0, cv::INTER_CUBIC);
    cv::applyColorMap(upscaled, res.ela_anomaly_heatmap_bgr, cv::COLORMAP_JET);

    return out;
}

YcbcrInternal runYcbcrInternal(const cv::Mat& bgr_image,
                               bool is_screen_capture,
                               bool is_lossless_non_camera) {
    YcbcrInternal out;
    YcbcrNoiseResult& res = out.result;

    std::vector<cv::Mat> bgr_ch(3);
    cv::split(bgr_image, bgr_ch);
    cv::Mat max_rgb, min_rgb, unsaturated_hi, unsaturated_lo, valid_rgb_mask;
    cv::max(bgr_ch[0], bgr_ch[1], max_rgb);
    cv::max(max_rgb, bgr_ch[2], max_rgb);
    cv::min(bgr_ch[0], bgr_ch[1], min_rgb);
    cv::min(min_rgb, bgr_ch[2], min_rgb);

    cv::compare(max_rgb, 252, unsaturated_hi, cv::CMP_LE);
    cv::compare(min_rgb, 5, unsaturated_lo, cv::CMP_GE);
    cv::bitwise_and(unsaturated_hi, unsaturated_lo, valid_rgb_mask);

    cv::Mat ycrcb, ycrcb_64f;
    cv::cvtColor(bgr_image, ycrcb, cv::COLOR_BGR2YCrCb);
    ycrcb.convertTo(ycrcb_64f, CV_64F);

    std::vector<cv::Mat> ch(3);
    cv::split(ycrcb_64f, ch);

    cv::Mat res_Y  = extractSrmResidualInternal(ch[0]);
    cv::Mat res_Cr = extractSrmResidualInternal(ch[1]);
    cv::Mat res_Cb = extractSrmResidualInternal(ch[2]);

    // Em Print de tela, a reamostragem GPU/subpixel acopla Y e Cb/Cr nas bordas suaves;
    // exigir gradiente mais baixo (22.0) evita falsos positivos na folhagem reescalada.
    const double grad_cutoff = is_screen_capture ? 22.0 : 35.0;

    cv::Mat gx, gy, grad_y, smooth_mask, clean_mask;
    cv::Sobel(ch[0], gx, CV_64F, 1, 0, 3);
    cv::Sobel(ch[0], gy, CV_64F, 0, 1, 3);
    cv::magnitude(gx, gy, grad_y);
    cv::compare(grad_y, grad_cutoff, smooth_mask, cv::CMP_LT);
    cv::bitwise_and(smooth_mask, valid_rgb_mask, clean_mask);

    int global_valid = 0;
    res.corr_y_cr  = computeMaskedPearsonCorrelation(res_Y, res_Cr, clean_mask, global_valid);
    res.corr_y_cb  = computeMaskedPearsonCorrelation(res_Y, res_Cb, clean_mask, global_valid);
    res.corr_cr_cb = computeMaskedPearsonCorrelation(res_Cr, res_Cb, clean_mask, global_valid);

    res.max_luma_chroma_corr = std::max(std::abs(res.corr_y_cr), std::abs(res.corr_y_cb));
    // Em captura de tela (UI com áreas chapadas + anti-aliasing ClearType), a correlação global
    // entre Y e Cb frequentemente chega a ~0.99 naturalmente, não indicando decodificador de IA.
    const double global_ai_thresh = is_lossless_non_camera ? 0.52 : 0.28;
    res.global_ai_synthesis_suspect = (!is_screen_capture && res.max_luma_chroma_corr > global_ai_thresh);

    const int min_dim = std::min(bgr_image.rows, bgr_image.cols);
    const int win = std::clamp(min_dim / 48, 16, 48);
    const int gh = bgr_image.rows / win;
    const int gw = bgr_image.cols / win;
    const int min_valid_pixels = (win * win) / 4;

    if (gh >= 2 && gw >= 2) {
        cv::Mat local_corr_map = cv::Mat::zeros(gh, gw, CV_64F);
        cv::Mat ycbcr_mask = cv::Mat::zeros(gh, gw, CV_8U);
        std::vector<double> all_map_corrs;
        all_map_corrs.reserve(static_cast<size_t>(gh) * gw);
        int synthetic_windows = 0;

        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x) {
                cv::Rect roi(x * win, y * win, win, win);
                cv::Mat roi_mask = clean_mask(roi);

                int valid_px = 0;
                double c_y_cr = std::abs(computeMaskedPearsonCorrelation(res_Y(roi), res_Cr(roi), roi_mask, valid_px));
                if (valid_px < min_valid_pixels) {
                    all_map_corrs.push_back(0.0);
                    continue;
                }

                double c_y_cb = std::abs(computeMaskedPearsonCorrelation(res_Y(roi), res_Cb(roi), roi_mask, valid_px));
                double c_max = std::max(c_y_cr, c_y_cb);
                local_corr_map.at<double>(y, x) = c_max;
                all_map_corrs.push_back(c_max);
            }
        }

        std::nth_element(all_map_corrs.begin(),
                         all_map_corrs.begin() + all_map_corrs.size() / 2,
                         all_map_corrs.end());
        double global_map_median = all_map_corrs[all_map_corrs.size() / 2];

        // Limiares calibrados: evita falsos positivos em áreas desfocadas de câmeras 12-16 MP (picos ~0.28-0.32)
        // mantendo alta sensibilidade a inserções/inpainting reais (picos >= 0.40..1.00)
        const bool relax_local = (is_screen_capture || is_lossless_non_camera);
        const double min_win_corr      = relax_local ? 0.50 : 0.24;
        const double min_bg_contrast   = relax_local ? 0.36 : 0.18;
        const double abs_high_corr     = relax_local ? 0.78 : 0.58;

        const int bg_rad = 4;
        std::vector<double> bg_vals;
        bg_vals.reserve(81);

        for (int y = 0; y < gh; ++y) {
            const int y0 = std::max(0, y - bg_rad);
            const int y1 = std::min(gh - 1, y + bg_rad);
            for (int x = 0; x < gw; ++x) {
                double local_max = local_corr_map.at<double>(y, x);
                if (local_max <= (min_win_corr - 0.02)) continue;

                const int x0 = std::max(0, x - bg_rad);
                const int x1 = std::min(gw - 1, x + bg_rad);
                bg_vals.clear();
                for (int wy = y0; wy <= y1; ++wy) {
                    const double* rp = local_corr_map.ptr<double>(wy);
                    for (int wx = x0; wx <= x1; ++wx) {
                        bg_vals.push_back(rp[wx]);
                    }
                }
                const size_t mid = bg_vals.size() / 2;
                std::nth_element(bg_vals.begin(), bg_vals.begin() + mid, bg_vals.end());
                double local_bg_corr = bg_vals[mid];

                if ((local_max > min_win_corr && (local_max - local_bg_corr) > min_bg_contrast) ||
                    local_max > abs_high_corr) {
                    synthetic_windows++;
                    ycbcr_mask.at<uchar>(y, x) = 255;
                }
            }
        }

        cv::Mat ycbcr_closed;
        cv::Mat k3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(ycbcr_mask, ycbcr_closed, cv::MORPH_CLOSE, k3);
        out.window_mask = ycbcr_closed;

        cv::Mat y_labels, y_stats, y_centroids;
        int y_num = cv::connectedComponentsWithStats(ycbcr_closed, y_labels, y_stats, y_centroids, 8, CV_32S);
        int max_ycbcr_cluster = 0;
        int best_label = -1;
        for (int i = 1; i < y_num; ++i) {
            int area = y_stats.at<int>(i, cv::CC_STAT_AREA);
            if (area > max_ycbcr_cluster) {
                max_ycbcr_cluster = area;
                best_label = i;
            }
        }
        int min_ycbcr_cluster = is_screen_capture
            ? std::max(8, (gh * gw) / 550)
            : std::max(4, (gh * gw) / 1200);

        if (best_label > 0 && max_ycbcr_cluster >= min_ycbcr_cluster) {
            double sum_corr = 0.0;
            double peak_corr = 0.0;
            int active_count = 0;

            for (int r = 0; r < gh; ++r) {
                const int* lp = y_labels.ptr<int>(r);
                const double* cp = local_corr_map.ptr<double>(r);
                const uchar* mp = ycbcr_mask.ptr<uchar>(r);
                for (int c = 0; c < gw; ++c) {
                    if (lp[c] == best_label && mp[c] > 0) {
                        double v = cp[c];
                        sum_corr += v;
                        if (v > peak_corr) peak_corr = v;
                        active_count++;
                    }
                }
            }

            int bw_box = y_stats.at<int>(best_label, cv::CC_STAT_WIDTH);
            int bh_box = y_stats.at<int>(best_label, cv::CC_STAT_HEIGHT);
            double bbox_area = static_cast<double>(std::max(1, bw_box * bh_box));

            double mean_corr = (active_count > 0) ? (sum_corr / active_count) : 0.0;
            out.max_cluster_windows = max_ycbcr_cluster;
            out.cluster_peak_corr   = peak_corr;
            out.cluster_contrast    = std::max(0.0, mean_corr - global_map_median);
            out.cluster_density     = std::clamp(static_cast<double>(max_ycbcr_cluster) / bbox_area, 0.0, 1.0);
        }

        const double min_inpaint_ratio = is_screen_capture ? 0.14 : 0.06;
        res.local_ai_inpaint_ratio = static_cast<double>(synthetic_windows) / (gh * gw);
        res.local_ai_inpainting_suspect = (!res.global_ai_synthesis_suspect &&
                                           res.local_ai_inpaint_ratio < 0.70 &&
                                           (res.local_ai_inpaint_ratio > min_inpaint_ratio ||
                                            max_ycbcr_cluster >= min_ycbcr_cluster));

        cv::Mat map_8u, upscaled;
        local_corr_map.convertTo(map_8u, CV_8U, 255.0);
        cv::resize(map_8u, upscaled, bgr_image.size(), 0, 0, cv::INTER_CUBIC);
        cv::applyColorMap(upscaled, res.chroma_corr_heatmap_bgr, cv::COLORMAP_JET);
    } else {
        out.window_mask = cv::Mat::zeros(std::max(1, gh), std::max(1, gw), CV_8U);
        res.chroma_corr_heatmap_bgr = cv::Mat::zeros(bgr_image.size(), CV_8UC3);
    }

    return out;
}

} // namespace

SpatialForensicReport SpatialForensics::analyze(const cv::Mat& bgr_image,
                                                int ela_jpeg_quality,
                                                bool is_screen_capture,
                                                bool is_lossless_non_camera) {
    CV_Assert(!bgr_image.empty() && bgr_image.channels() == 3);

    SpatialForensicReport report;
    ElaInternal ela_int = runElaInternal(bgr_image, ela_jpeg_quality, is_screen_capture);
    YcbcrInternal ycbcr_int = runYcbcrInternal(bgr_image, is_screen_capture, is_lossless_non_camera);

    report.ela = ela_int.result;
    report.ycbcr = ycbcr_int.result;

    if (report.ela.local_manipulation_detected) {
        double pct = report.ela.local_anomaly_ratio * 100.0;
        report.findings.push_back(
            "Anomalia localizada no Error Level Analysis (ELA) em " +
            std::to_string(pct).substr(0, 4) +
            "% da área (Z-Score máximo = " + std::to_string(report.ela.max_block_zscore) +
            "): indício de inserção/edição local salva em formato sem perda ou re-salva."
        );
    }

    if (report.ycbcr.global_ai_synthesis_suspect) {
        report.findings.push_back(
            "Alta correlação de ruído residual entre luminância e crominância (|r_Y,C| = " +
            std::to_string(report.ycbcr.max_luma_chroma_corr) +
            "): padrão estatístico típico de decodificadores de IA generativa (VAE/GAN)."
        );
    } else if (report.ycbcr.local_ai_inpainting_suspect) {
        double pct = report.ycbcr.local_ai_inpaint_ratio * 100.0;
        if (is_screen_capture) {
            report.findings.push_back(
                "Acoplamento cromático moderado detectado (" +
                std::to_string(pct).substr(0, 4) +
                "% da área): atenuado por compatibilidade com reamostragem de tela (Print)."
            );
        } else {
            report.findings.push_back(
                "Inconsistência cromática local em aglomerado contíguo e brilhante (" +
                std::to_string(pct).substr(0, 4) +
                "% da imagem, pico = " + std::to_string(ycbcr_int.cluster_peak_corr).substr(0, 4) +
                "): forte indício de inserção/preenchimento localizado (splicing ou AI inpainting)."
            );
        }
    }

    bool spatially_colocalized = false;
    if (report.ela.local_manipulation_detected && report.ycbcr.local_ai_inpainting_suspect &&
        !ela_int.block_mask.empty() && !ycbcr_int.window_mask.empty()) {
        cv::Mat ycbcr_resized, ela_dil, ycbcr_dil, overlap;
        cv::resize(ycbcr_int.window_mask, ycbcr_resized, ela_int.block_mask.size(), 0, 0, cv::INTER_NEAREST);
        cv::Mat k3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::dilate(ela_int.block_mask, ela_dil, k3);
        cv::dilate(ycbcr_resized, ycbcr_dil, k3);
        cv::bitwise_and(ela_dil, ycbcr_dil, overlap);
        int min_overlap_blocks = is_screen_capture ? 6 : 2;
        spatially_colocalized = (cv::countNonZero(overlap) >= min_overlap_blocks);
    }

    double score = 0.92;

    if (report.ela.local_manipulation_detected) {
        double ela_pen = std::min(0.48, 0.30 + report.ela.local_anomaly_ratio * 2.5);
        // Em prints de UI (ex.: mensageiros), bordas nítidas de texto sobre fundo chapado geram ELA > 0 naturalmente
        if (is_screen_capture) ela_pen = std::min(0.18, ela_pen * 0.35);
        score -= ela_pen;
    }

    if (report.ycbcr.global_ai_synthesis_suspect) {
        double global_pen = std::min(0.55, (report.ycbcr.max_luma_chroma_corr - 0.22) * 1.6);
        if (is_screen_capture) global_pen *= 0.45;
        score -= global_pen;
    } else if (report.ycbcr.local_ai_inpainting_suspect) {
        if (is_screen_capture) {
            // Penalidade suave em capturas de tela para acomodar filtragem subpixel/bicúbica
            double print_penalty = std::min(0.20, 0.08 + std::max(0.0, ycbcr_int.cluster_peak_corr - 0.45) * 0.35);
            score -= print_penalty;
        } else if (spatially_colocalized || ycbcr_int.cluster_peak_corr >= 0.38 ||
                   report.ycbcr.local_ai_inpaint_ratio >= 0.03) {
            double intensity_bonus = std::max(0.0, ycbcr_int.cluster_peak_corr - 0.30) * 0.90;
            double contrast_bonus  = std::max(0.0, ycbcr_int.cluster_contrast - 0.20) * 0.95;
            double density_bonus   = ycbcr_int.cluster_density * 0.16;
            double cluster_bonus   = std::min(0.18, ycbcr_int.max_cluster_windows * 0.008);

            double penalty = std::min(0.76, 0.28 + intensity_bonus + contrast_bonus + density_bonus + cluster_bonus);
            score -= penalty;
        } else {
            // Aglomerado muito pequeno e de pico baixo (< 0.38) sem confirmação de ELA:
            // comum em desfoque óptico/folhagem de câmeras 12-16 MP -> penalidade leve
            score -= 0.08;
        }
    }

    report.spatially_colocalized = spatially_colocalized;
    if (spatially_colocalized) {
        score -= is_screen_capture ? 0.18 : 0.32;
        report.findings.push_back(
            "CONVERGÊNCIA ESPACIAL (ELA + YCbCr): Anomalia de recompressão e quebra de ruído cromático "
            "co-localizadas na mesma região, confirmando inserção/adulteração parcial (splicing)."
        );
    }

    report.integrity_score = std::clamp(score, 0.0, 1.0);
    report.confidence_weight = is_screen_capture ? 0.65 : 0.85;
    return report;
}

ElaAnalysisResult SpatialForensics::computeELA(const cv::Mat& bgr_image, int jpeg_quality) {
    return runElaInternal(bgr_image, jpeg_quality, false).result;
}

cv::Mat SpatialForensics::extractSrmHighPassResidual(const cv::Mat& channel_64f) {
    return extractSrmResidualInternal(channel_64f);
}

double SpatialForensics::computePearsonCorrelation(const cv::Mat& mat_a, const cv::Mat& mat_b) {
    CV_Assert(mat_a.size() == mat_b.size() && mat_a.type() == CV_64F && mat_b.type() == CV_64F);

    cv::Scalar mean_a, std_a, mean_b, std_b;
    cv::meanStdDev(mat_a, mean_a, std_a);
    cv::meanStdDev(mat_b, mean_b, std_b);

    double denom = std_a[0] * std_b[0];
    if (denom < 1e-12) return 0.0;

    cv::Mat centered_a = mat_a - mean_a[0];
    cv::Mat centered_b = mat_b - mean_b[0];
    cv::Mat prod;
    cv::multiply(centered_a, centered_b, prod);

    double cov = cv::mean(prod)[0];
    return std::clamp(cov / denom, -1.0, 1.0);
}

YcbcrNoiseResult SpatialForensics::analyzeYcbcrNoiseCorrelation(const cv::Mat& bgr_image) {
    return runYcbcrInternal(bgr_image, false, false).result;
}