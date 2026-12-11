#include "PrnuExtractor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>

namespace {

constexpr char MAGIC_HEADER[8] = {'P', 'R', 'N', 'U', 'K', '0', '0', '1'};
constexpr uint32_t FORMAT_VERSION = 1;

// Filtros QMF Daubechies de 8 coeficientes (db4) - Lukáš, Fridrich & Goljan (2006)
constexpr std::array<double, 8> DB4_LOW_PASS = {
    -0.010597401785069032,
     0.032883011666885200,
     0.030841381835560764,
    -0.187034811719093090,
    -0.027983769416859854,
     0.630880767929858900,
     0.714846570552915700,
     0.230377813308896500
};

constexpr std::array<double, 8> makeHighPass() {
    std::array<double, 8> hp{};
    for (int m = 0; m < 8; ++m) {
        hp[m] = ((m % 2 == 0) ? 1.0 : -1.0) * DB4_LOW_PASS[7 - m];
    }
    return hp;
}

constexpr std::array<double, 8> DB4_HIGH_PASS = makeHighPass();

void dwt1D(const double* src, int N, double* low, double* high) {
    const int half = N / 2;
    for (int k = 0; k < half; ++k) {
        double sum_l = 0.0;
        double sum_h = 0.0;
        const int base = 2 * k;
        for (int m = 0; m < 8; ++m) {
            int idx = (base + m) % N;
            double val = src[idx];
            sum_l += DB4_LOW_PASS[m] * val;
            sum_h += DB4_HIGH_PASS[m] * val;
        }
        low[k] = sum_l;
        high[k] = sum_h;
    }
}

void idwt1D(const double* low, const double* high, int N, double* dst) {
    const int half = N / 2;
    std::fill(dst, dst + N, 0.0);
    for (int k = 0; k < half; ++k) {
        const double l_val = low[k];
        const double h_val = high[k];
        const int base = 2 * k;
        for (int m = 0; m < 8; ++m) {
            int idx = (base + m) % N;
            dst[idx] += DB4_LOW_PASS[m] * l_val + DB4_HIGH_PASS[m] * h_val;
        }
    }
}

struct LocalPrnuCheck {
    bool local_tampering_detected = false;
    int absent_blocks = 0;
    int evaluated_blocks = 0;
    double absent_ratio = 0.0;
};

// Avalia consistência local apenas em blocos lisos de meio-tom (onde o PRNU é fisicamente estável),
// descartando folhagens de alta textura, sombras profundas e reflexos saturados
LocalPrnuCheck checkLocalPrnuConsistency(const cv::Mat& W_aligned, const cv::Mat& K_aligned) {
    LocalPrnuCheck out;
    const int H = W_aligned.rows;
    const int W = W_aligned.cols;
    const int blk = 64;

    const int bh = H / blk;
    const int bw = W / blk;
    if (bh < 4 || bw < 4) return out;

    struct BlockInfo {
        double std_w = 0.0;
        double std_k = 0.0;
        double lpce = 0.0;
        bool valid_geom = false;
    };

    std::vector<BlockInfo> grid(static_cast<size_t>(bh) * bw);
    std::vector<double> all_std_w;
    all_std_w.reserve(grid.size());
    const double n_pix = static_cast<double>(blk) * blk;

    for (int r = 0; r < bh; ++r) {
        for (int c = 0; c < bw; ++c) {
            cv::Rect roi(c * blk, r * blk, blk, blk);
            cv::Mat wb = W_aligned(roi);
            cv::Mat kb = K_aligned(roi);

            cv::Scalar mw, sw, mk, sk;
            cv::meanStdDev(wb, mw, sw);
            cv::meanStdDev(kb, mk, sk);

            BlockInfo info;
            info.std_w = sw[0];
            info.std_k = sk[0];

            if (sw[0] >= 0.06 && sk[0] >= 1e-5) {
                cv::Mat wc = wb - mw[0];
                cv::Mat kc = kb - mk[0];
                cv::Mat prod;
                cv::multiply(wc, kc, prod);
                double cov = cv::mean(prod)[0];
                double rho = std::clamp(cov / (sw[0] * sk[0]), -1.0, 1.0);
                double sign = (rho >= 0.0) ? 1.0 : -1.0;
                info.lpce = sign * rho * rho * n_pix;
                info.valid_geom = true;
                all_std_w.push_back(sw[0]);
            }

            grid[static_cast<size_t>(r) * bw + c] = info;
        }
    }

    if (all_std_w.size() < 24) return out;

    std::nth_element(all_std_w.begin(),
                     all_std_w.begin() + all_std_w.size() / 2,
                     all_std_w.end());
    double med_std_w = all_std_w[all_std_w.size() / 2];

    // Filtra apenas regiões homogêneas/suaves (std_w <= 1.15 * mediana), pois folhagens e bordas
    // possuem interferência de cena muito superior à amplitude do PRNU
    cv::Mat smooth_mask = cv::Mat::zeros(bh, bw, CV_8U);
    cv::Mat dropout_mask = cv::Mat::zeros(bh, bw, CV_8U);
    std::vector<double> smooth_pces;

    for (int r = 0; r < bh; ++r) {
        for (int c = 0; c < bw; ++c) {
            const auto& info = grid[static_cast<size_t>(r) * bw + c];
            if (!info.valid_geom) continue;
            if (info.std_w <= 1.15 * med_std_w) {
                smooth_mask.at<uchar>(r, c) = 255;
                smooth_pces.push_back(info.lpce);
            }
        }
    }

    if (smooth_pces.size() < 20) return out;

    std::nth_element(smooth_pces.begin(),
                     smooth_pces.begin() + smooth_pces.size() / 2,
                     smooth_pces.end());
    double med_smooth_pce = smooth_pces[smooth_pces.size() / 2];

    // Exige assinatura PRNU forte nas áreas suaves de fundo
    if (med_smooth_pce < 4.5) return out;

    int total_absent = 0;
    for (int r = 0; r < bh; ++r) {
        for (int c = 0; c < bw; ++c) {
            if (smooth_mask.at<uchar>(r, c) == 0) continue;
            if (grid[static_cast<size_t>(r) * bw + c].lpce < 0.15) {
                dropout_mask.at<uchar>(r, c) = 255;
                total_absent++;
            }
        }
    }

    // Exige um aglomerado compacto (fill ratio >= 0.45) de pelo menos 4 blocos 64x64 contíguos
    cv::Mat labels, stats, centroids;
    int num_labels = cv::connectedComponentsWithStats(dropout_mask, labels, stats, centroids, 8, CV_32S);
    int max_compact_cluster = 0;
    for (int i = 1; i < num_labels; ++i) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        int bw_box = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int bh_box = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        double fill_ratio = static_cast<double>(area) / std::max(1, bw_box * bh_box);
        if (fill_ratio >= 0.45 && area > max_compact_cluster) {
            max_compact_cluster = area;
        }
    }

    out.evaluated_blocks = static_cast<int>(smooth_pces.size());
    out.absent_blocks = max_compact_cluster;
    out.absent_ratio = static_cast<double>(total_absent) / std::max(1, out.evaluated_blocks);
    out.local_tampering_detected = (max_compact_cluster >= 4 && out.absent_ratio < 0.50);
    return out;
}

} // namespace

// ============================================================================
// 1. PERSISTÊNCIA EM ARQUIVO BINÁRIO (.bin)
// ============================================================================

bool PrnuExtractor::saveFingerprint(const std::string& filepath, const FingerprintProfile& profile) {
    if (profile.k_hat.empty() || profile.k_hat.type() != CV_64F) {
        return false;
    }

    cv::Mat continuous_k = profile.k_hat.isContinuous() ? profile.k_hat : profile.k_hat.clone();

    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) return false;

    int32_t rows = continuous_k.rows;
    int32_t cols = continuous_k.cols;
    int32_t cal_count = static_cast<int32_t>(profile.calibration_count);
    double sigma0 = profile.sigma0;
    uint32_t name_len = static_cast<uint32_t>(profile.device_name.size());

    out.write(MAGIC_HEADER, sizeof(MAGIC_HEADER));
    out.write(reinterpret_cast<const char*>(&FORMAT_VERSION), sizeof(FORMAT_VERSION));
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
    out.write(reinterpret_cast<const char*>(&cal_count), sizeof(cal_count));
    out.write(reinterpret_cast<const char*>(&sigma0), sizeof(sigma0));
    out.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));

    if (name_len > 0) {
        out.write(profile.device_name.data(), name_len);
    }

    const size_t data_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(double);
    out.write(reinterpret_cast<const char*>(continuous_k.ptr<double>(0)),
              static_cast<std::streamsize>(data_bytes));

    return out.good();
}

bool PrnuExtractor::loadFingerprint(const std::string& filepath, FingerprintProfile& out_profile) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) return false;

    char magic[8]{};
    in.read(magic, sizeof(magic));
    if (!in.good() || std::memcmp(magic, MAGIC_HEADER, sizeof(MAGIC_HEADER)) != 0) {
        return false;
    }

    uint32_t version = 0;
    int32_t rows = 0;
    int32_t cols = 0;
    int32_t cal_count = 0;
    double sigma0 = 5.0;
    uint32_t name_len = 0;

    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    in.read(reinterpret_cast<char*>(&cal_count), sizeof(cal_count));
    in.read(reinterpret_cast<char*>(&sigma0), sizeof(sigma0));
    in.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));

    if (!in.good() || version != FORMAT_VERSION ||
        rows <= 0 || cols <= 0 || rows > 30000 || cols > 30000 || name_len > 4096) {
        return false;
    }

    std::string dev_name(name_len, '\0');
    if (name_len > 0) {
        in.read(&dev_name[0], name_len);
    }

    cv::Mat k_mat(rows, cols, CV_64F);
    const size_t data_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(double);
    in.read(reinterpret_cast<char*>(k_mat.ptr<double>(0)),
            static_cast<std::streamsize>(data_bytes));

    if (!in.good()) return false;

    out_profile.device_name = std::move(dev_name);
    out_profile.calibration_count = cal_count;
    out_profile.sigma0 = sigma0;
    out_profile.sensor_width = cols;
    out_profile.sensor_height = rows;
    out_profile.k_hat = std::move(k_mat);
    return true;
}

bool PrnuExtractor::saveFingerprint(const std::string& filepath, const cv::Mat& k_hat,
                                    const std::string& device_name,
                                    int calibration_count, double sigma0) {
    FingerprintProfile prof;
    prof.device_name = device_name;
    prof.calibration_count = calibration_count;
    prof.sigma0 = sigma0;
    prof.sensor_width = k_hat.cols;
    prof.sensor_height = k_hat.rows;
    prof.k_hat = k_hat;
    return saveFingerprint(filepath, prof);
}

bool PrnuExtractor::loadFingerprint(const std::string& filepath, cv::Mat& out_k_hat) {
    FingerprintProfile prof;
    if (!loadFingerprint(filepath, prof)) return false;
    out_k_hat = std::move(prof.k_hat);
    return true;
}

// ============================================================================
// 2. SUPORTE A RECORTES (CROPS) E ROTAÇÕES DE SENSOR
// ============================================================================

cv::Mat PrnuExtractor::rotateMat90Multiple(const cv::Mat& src, int angle_deg) {
    int norm_angle = ((angle_deg % 360) + 360) % 360;
    if (norm_angle == 0) return src.clone();

    cv::Mat dst;
    if (norm_angle == 90) {
        cv::rotate(src, dst, cv::ROTATE_90_CLOCKWISE);
    } else if (norm_angle == 180) {
        cv::rotate(src, dst, cv::ROTATE_180);
    } else if (norm_angle == 270) {
        cv::rotate(src, dst, cv::ROTATE_90_COUNTERCLOCKWISE);
    } else {
        return src.clone();
    }
    return dst;
}

cv::Point PrnuExtractor::findCropOffsetViaFFT(const cv::Mat& W_patch,
                                              const cv::Mat& K_full,
                                              double& out_peak_val) {
    const int h = W_patch.rows;
    const int w = W_patch.cols;
    const int H = K_full.rows;
    const int W = K_full.cols;

    CV_Assert(h <= H && w <= W);

    cv::Mat patch_centered = W_patch - cv::mean(W_patch)[0];
    cv::Mat padded_X = cv::Mat::zeros(H, W, CV_64F);
    patch_centered.copyTo(padded_X(cv::Rect(0, 0, w, h)));

    cv::Mat Y_centered = K_full - cv::mean(K_full)[0];

    cv::Mat FX, FY, FProd, corr;
    cv::dft(padded_X, FX, cv::DFT_COMPLEX_OUTPUT);
    cv::dft(Y_centered, FY, cv::DFT_COMPLEX_OUTPUT);
    cv::mulSpectrums(FY, FX, FProd, 0, true);
    cv::idft(FProd, corr, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);

    cv::Rect valid_shifts(0, 0, W - w + 1, H - h + 1);
    cv::Mat valid_corr = corr(valid_shifts);

    // Normaliza pela norma L2 local de K_full (Correlação Cruzada Normalizada - NCC)
    // via imagem integral O(H*W), impedindo que bordas de alta variância gerem falsos picos
    cv::Mat Y_sq = Y_centered.mul(Y_centered);
    cv::Mat sq_int;
    cv::integral(Y_sq, sq_int, CV_64F);

    cv::Mat ncc(valid_corr.size(), CV_64F);
    for (int y = 0; y < valid_corr.rows; ++y) {
        const double* c_row = valid_corr.ptr<double>(y);
        double* n_row = ncc.ptr<double>(y);
        const double* int_top = sq_int.ptr<double>(y);
        const double* int_bot = sq_int.ptr<double>(y + h);
        for (int x = 0; x < valid_corr.cols; ++x) {
            double local_energy = int_bot[x + w] - int_top[x + w] - int_bot[x] + int_top[x];
            double denom = std::sqrt(std::max(1e-18, local_energy));
            n_row[x] = c_row[x] / denom;
        }
    }

    double min_v = 0.0, max_v = 0.0;
    cv::Point min_loc, max_loc;
    cv::minMaxLoc(ncc, &min_v, &max_v, &min_loc, &max_loc);

    out_peak_val = max_v;
    return max_loc;
}

PceResult PrnuExtractor::matchAlignedOrCropped(const cv::Mat& W_suspect_raw,
                                               const cv::Mat& K_target) {
    const int H = K_target.rows;
    const int W = K_target.cols;

    PceResult best_result;
    best_result.pce_value = -1e9;

    const int angles[4] = {0, 180, 90, 270};
    bool any_valid_geometry = false;

    for (int angle : angles) {
        cv::Mat W_rot = rotateMat90Multiple(W_suspect_raw, angle);
        const int h = W_rot.rows;
        const int w = W_rot.cols;

        if (h > H || w > W) continue;
        any_valid_geometry = true;

        PceResult candidate;
        if (h == H && w == W) {
            candidate = computePCE(W_rot, K_target);
            candidate.was_cropped = false;
        } else {
            double fft_peak = 0.0;
            cv::Point offset = findCropOffsetViaFFT(W_rot, K_target, fft_peak);

            cv::Mat K_sub = K_target(cv::Rect(offset.x, offset.y, w, h));
            candidate = computePCE(W_rot, K_sub);
            candidate.peak_shift = offset;
            candidate.was_cropped = true;
        }

        candidate.detected_rotation_deg = angle;

        if (candidate.pce_value > best_result.pce_value) {
            best_result = candidate;
        }

        if (best_result.same_sensor_match && angle == 0) {
            break;
        }
    }

    if (!any_valid_geometry) {
        PceResult invalid_res;
        invalid_res.pce_value = 0.0;
        invalid_res.same_sensor_match = false;
        invalid_res.diagnostic =
            "Dimensões da imagem suspeita (" + std::to_string(W_suspect_raw.cols) + "x" +
            std::to_string(W_suspect_raw.rows) + ") excedem o sensor cadastrado (" +
            std::to_string(W) + "x" + std::to_string(H) +
            "): possível redimensionamento (upscale) ou sensor incompatível.";
        return invalid_res;
    }

    if (best_result.same_sensor_match) {
        // O sensor foi confirmado globalmente (PCE > 60): mantém same_sensor_match = true
        // para não disparar falso veto global de câmera, mas verifica apagamentos locais em áreas lisas
        cv::Mat W_best = rotateMat90Multiple(W_suspect_raw, best_result.detected_rotation_deg);
        cv::Mat K_best = best_result.was_cropped
                             ? K_target(cv::Rect(best_result.peak_shift.x, best_result.peak_shift.y,
                                                 W_best.cols, W_best.rows))
                             : K_target;

        LocalPrnuCheck local_chk = checkLocalPrnuConsistency(W_best, K_best);
        best_result.local_tampering_detected = local_chk.local_tampering_detected;
        best_result.local_absent_blocks = local_chk.absent_blocks;
        best_result.local_absent_ratio = local_chk.absent_ratio;
        if (local_chk.local_tampering_detected) {
            double global_pce = best_result.pce_value;
            double pct = local_chk.absent_ratio * 100.0;
            best_result.pce_value = std::max(65.0, global_pce * 0.25);
            best_result.diagnostic =
                "Sensor confirmado (PCE global = " + std::to_string(global_pce) +
                "), porém com perda localizada da assinatura PRNU em aglomerado compacto de " +
                std::to_string(local_chk.absent_blocks) + " blocos suaves (" +
                std::to_string(pct).substr(0, 4) + "%): possível inserção local (splicing).";
        } else {
            best_result.diagnostic =
                "Correspondência de sensor confirmada (PCE = " + std::to_string(best_result.pce_value) +
                (best_result.was_cropped
                     ? ", recorte localizado em x=" + std::to_string(best_result.peak_shift.x) +
                       ", y=" + std::to_string(best_result.peak_shift.y)
                     : ", quadro completo") +
                (best_result.detected_rotation_deg != 0
                     ? ", rotação=" + std::to_string(best_result.detected_rotation_deg) + "°"
                     : "") +
                ").";
        }
    } else {
        best_result.diagnostic =
            "Assinatura PRNU divergente ou degradada (PCE máximo = " +
            std::to_string(best_result.pce_value) + " < limiar 60.0).";
    }

    return best_result;
}

PceResult PrnuExtractor::compareWithFingerprint(const cv::Mat& suspect_bgr,
                                                const FingerprintProfile& profile) {
    CV_Assert(!suspect_bgr.empty() && !profile.k_hat.empty());
    cv::Mat W_suspect = extractResidual(suspect_bgr, profile.sigma0);
    return matchAlignedOrCropped(W_suspect, profile.k_hat);
}

PceResult PrnuExtractor::compareWithFingerprint(const cv::Mat& suspect_bgr,
                                                const cv::Mat& camera_fingerprint,
                                                double sigma0) {
    CV_Assert(!suspect_bgr.empty() && !camera_fingerprint.empty());
    cv::Mat W_suspect = extractResidual(suspect_bgr, sigma0);
    return matchAlignedOrCropped(W_suspect, camera_fingerprint);
}

PceResult PrnuExtractor::compareTwoImages(const cv::Mat& suspect_bgr,
                                          const cv::Mat& reference_bgr,
                                          double sigma0) {
    CV_Assert(!suspect_bgr.empty() && !reference_bgr.empty());

    cv::Mat W_suspect = extractResidual(suspect_bgr, sigma0);
    cv::Mat W_ref = extractResidual(reference_bgr, sigma0);

    cv::Mat gray_ref, I_ref;
    cv::cvtColor(reference_bgr, gray_ref, cv::COLOR_BGR2GRAY);
    gray_ref.convertTo(I_ref, CV_64F, 1.0 / 255.0);

    if (suspect_bgr.rows <= reference_bgr.rows && suspect_bgr.cols <= reference_bgr.cols) {
        return matchAlignedOrCropped(W_suspect, I_ref.mul(W_ref));
    }
    PceResult res = matchAlignedOrCropped(I_ref.mul(W_ref), W_suspect);
    res.was_cropped = false; // A imagem de referência é que era menor que a suspeita
    return res;
}

// ============================================================================
// 3. DECOMPOSIÇÃO WAVELET (DB4), FILTRO DE MIHCAK E CÁLCULO DE PCE
// ============================================================================

void PrnuExtractor::dwt2DLevel(const cv::Mat& src, cv::Mat& LL, cv::Mat& LH, cv::Mat& HL, cv::Mat& HH) {
    const int rows = src.rows;
    const int cols = src.cols;
    const int half_r = rows / 2;
    const int half_c = cols / 2;

    cv::Mat L_horiz(rows, half_c, CV_64F);
    cv::Mat H_horiz(rows, half_c, CV_64F);

    for (int r = 0; r < rows; ++r) {
        dwt1D(src.ptr<double>(r), cols, L_horiz.ptr<double>(r), H_horiz.ptr<double>(r));
    }

    LL.create(half_r, half_c, CV_64F);
    LH.create(half_r, half_c, CV_64F);
    HL.create(half_r, half_c, CV_64F);
    HH.create(half_r, half_c, CV_64F);

    std::vector<double> col_in(rows), col_l(half_r), col_h(half_r);

    for (int c = 0; c < half_c; ++c) {
        for (int r = 0; r < rows; ++r) col_in[r] = L_horiz.at<double>(r, c);
        dwt1D(col_in.data(), rows, col_l.data(), col_h.data());
        for (int r = 0; r < half_r; ++r) {
            LL.at<double>(r, c) = col_l[r];
            LH.at<double>(r, c) = col_h[r];
        }

        for (int r = 0; r < rows; ++r) col_in[r] = H_horiz.at<double>(r, c);
        dwt1D(col_in.data(), rows, col_l.data(), col_h.data());
        for (int r = 0; r < half_r; ++r) {
            HL.at<double>(r, c) = col_l[r];
            HH.at<double>(r, c) = col_h[r];
        }
    }
}

cv::Mat PrnuExtractor::idwt2DLevel(const cv::Mat& LL, const cv::Mat& LH, const cv::Mat& HL, const cv::Mat& HH) {
    const int half_r = LL.rows;
    const int half_c = LL.cols;
    const int rows = half_r * 2;
    const int cols = half_c * 2;

    cv::Mat L_horiz(rows, half_c, CV_64F);
    cv::Mat H_horiz(rows, half_c, CV_64F);

    std::vector<double> col_l(half_r), col_h(half_r), col_out(rows);

    for (int c = 0; c < half_c; ++c) {
        for (int r = 0; r < half_r; ++r) {
            col_l[r] = LL.at<double>(r, c);
            col_h[r] = LH.at<double>(r, c);
        }
        idwt1D(col_l.data(), col_h.data(), rows, col_out.data());
        for (int r = 0; r < rows; ++r) L_horiz.at<double>(r, c) = col_out[r];

        for (int r = 0; r < half_r; ++r) {
            col_l[r] = HL.at<double>(r, c);
            col_h[r] = HH.at<double>(r, c);
        }
        idwt1D(col_l.data(), col_h.data(), rows, col_out.data());
        for (int r = 0; r < rows; ++r) H_horiz.at<double>(r, c) = col_out[r];
    }

    cv::Mat dst(rows, cols, CV_64F);
    for (int r = 0; r < rows; ++r) {
        idwt1D(L_horiz.ptr<double>(r), H_horiz.ptr<double>(r), cols, dst.ptr<double>(r));
    }
    return dst;
}

cv::Mat PrnuExtractor::mihcakSubbandShrinkage(const cv::Mat& subband, double sigma0_sq) {
    cv::Mat d_sq;
    cv::multiply(subband, subband, d_sq);

    const int windows[4] = {3, 5, 7, 9};
    cv::Mat min_signal_var = cv::Mat::ones(subband.size(), CV_64F) * 1e18;

    for (int w : windows) {
        cv::Mat local_power;
        cv::boxFilter(d_sq, local_power, CV_64F, cv::Size(w, w),
                      cv::Point(-1, -1), true, cv::BORDER_REFLECT_101);

        cv::Mat est_var = local_power - sigma0_sq;
        cv::max(est_var, 0.0, est_var);
        cv::min(min_signal_var, est_var, min_signal_var);
    }

    cv::Mat gain = min_signal_var / (min_signal_var + sigma0_sq + 1e-12);
    cv::Mat denoised_subband;
    cv::multiply(subband, gain, denoised_subband);
    return denoised_subband;
}

cv::Mat PrnuExtractor::denoiseChannelMihcak(const cv::Mat& channel_64f, int levels, double sigma0) {
    // Margem refletida de 16 pixels nas 4 bordas evita artefatos de wrap-around circular da DWT db4
    const int margin = 16;
    const int block = 1 << levels;
    const int padded_h_base = channel_64f.rows + 2 * margin;
    const int padded_w_base = channel_64f.cols + 2 * margin;
    const int pad_r = (block - (padded_h_base % block)) % block;
    const int pad_c = (block - (padded_w_base % block)) % block;

    cv::Mat padded;
    cv::copyMakeBorder(channel_64f, padded, margin, margin + pad_r, margin, margin + pad_c,
                       cv::BORDER_REFLECT_101);

    const double sigma0_sq = sigma0 * sigma0;
    std::vector<cv::Mat> LH_list(levels), HL_list(levels), HH_list(levels);
    cv::Mat current_LL = padded;

    for (int l = 0; l < levels; ++l) {
        cv::Mat LL, LH, HL, HH;
        dwt2DLevel(current_LL, LL, LH, HL, HH);

        LH_list[l] = mihcakSubbandShrinkage(LH, sigma0_sq);
        HL_list[l] = mihcakSubbandShrinkage(HL, sigma0_sq);
        HH_list[l] = mihcakSubbandShrinkage(HH, sigma0_sq);
        current_LL = LL;
    }

    for (int l = levels - 1; l >= 0; --l) {
        current_LL = idwt2DLevel(current_LL, LH_list[l], HL_list[l], HH_list[l]);
    }

    return current_LL(cv::Rect(margin, margin, channel_64f.cols, channel_64f.rows)).clone();
}

void PrnuExtractor::zeroMeanColumnsAndRows(cv::Mat& mat) {
    cv::Mat col_means;
    cv::reduce(mat, col_means, 0, cv::REDUCE_AVG, CV_64F);
    for (int r = 0; r < mat.rows; ++r) {
        mat.row(r) -= col_means;
    }

    cv::Mat row_means;
    cv::reduce(mat, row_means, 1, cv::REDUCE_AVG, CV_64F);
    for (int c = 0; c < mat.cols; ++c) {
        mat.col(c) -= row_means;
    }
}

cv::Mat PrnuExtractor::extractResidual(const cv::Mat& bgr_image, double sigma0) {
    cv::Mat bgr_64f;
    bgr_image.convertTo(bgr_64f, CV_64F);

    std::vector<cv::Mat> channels(3);
    cv::split(bgr_64f, channels);

    std::vector<cv::Mat> residuals(3);
    for (int ch = 0; ch < 3; ++ch) {
        cv::Mat denoised = denoiseChannelMihcak(channels[ch], 4, sigma0);
        residuals[ch] = channels[ch] - denoised;
        zeroMeanColumnsAndRows(residuals[ch]);
    }

    cv::Mat fused = 0.114 * residuals[0] + 0.587 * residuals[1] + 0.299 * residuals[2];
    zeroMeanColumnsAndRows(fused);
    return fused;
}

cv::Mat PrnuExtractor::estimateCameraFingerprint(const std::vector<cv::Mat>& calibration_images,
                                                 double sigma0) {
    CV_Assert(!calibration_images.empty());
    cv::Size sz = calibration_images[0].size();

    cv::Mat numerator = cv::Mat::zeros(sz, CV_64F);
    cv::Mat denominator = cv::Mat::zeros(sz, CV_64F);

    for (const auto& img : calibration_images) {
        CV_Assert(img.size() == sz);
        cv::Mat W = extractResidual(img, sigma0);

        cv::Mat gray, I;
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
        gray.convertTo(I, CV_64F, 1.0 / 255.0);

        numerator += W.mul(I);
        denominator += I.mul(I);
    }

    cv::Mat K_hat = numerator / (denominator + 1e-12);
    zeroMeanColumnsAndRows(K_hat);
    return K_hat;
}

FingerprintProfile PrnuExtractor::buildCameraProfile(const std::vector<cv::Mat>& calibration_images,
                                                     const std::string& device_name,
                                                     double sigma0) {
    FingerprintProfile profile;
    profile.device_name = device_name;
    profile.calibration_count = static_cast<int>(calibration_images.size());
    profile.sigma0 = sigma0;
    profile.k_hat = estimateCameraFingerprint(calibration_images, sigma0);
    profile.sensor_width = profile.k_hat.cols;
    profile.sensor_height = profile.k_hat.rows;
    return profile;
}

FingerprintProfile PrnuExtractor::buildCameraProfileFromPaths(const std::vector<std::string>& image_paths,
                                                              const std::string& device_name,
                                                              double sigma0) {
    FingerprintProfile profile;
    profile.device_name = device_name;
    profile.sigma0 = sigma0;

    cv::Size expected_size;
    cv::Mat numerator, denominator;
    int used = 0;

    for (const auto& path : image_paths) {
        // IMREAD_IGNORE_ORIENTATION garante alinhamento físico 1:1 com a grade do sensor
        cv::Mat img = cv::imread(path, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (img.empty()) continue;

        if (used == 0) {
            expected_size = img.size();
            numerator = cv::Mat::zeros(expected_size, CV_64F);
            denominator = cv::Mat::zeros(expected_size, CV_64F);
        } else if (img.size() != expected_size) {
            continue;
        }

        cv::Mat W = extractResidual(img, sigma0);
        cv::Mat gray, I;
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
        gray.convertTo(I, CV_64F, 1.0 / 255.0);

        numerator += W.mul(I);
        denominator += I.mul(I);
        used++;
    }

    if (used > 0) {
        cv::Mat K_hat = numerator / (denominator + 1e-12);
        zeroMeanColumnsAndRows(K_hat);
        profile.k_hat = std::move(K_hat);
        profile.calibration_count = used;
        profile.sensor_width = expected_size.width;
        profile.sensor_height = expected_size.height;
    }
    return profile;
}

PceResult PrnuExtractor::computePCE(const cv::Mat& X_in, const cv::Mat& Y_in, int exclusion_radius) {
    CV_Assert(X_in.size() == Y_in.size());
    const int H = X_in.rows;
    const int W = X_in.cols;

    cv::Mat X = X_in - cv::mean(X_in)[0];
    cv::Mat Y = Y_in - cv::mean(Y_in)[0];

    cv::Mat FX, FY, FProd, corr;
    cv::dft(X, FX, cv::DFT_COMPLEX_OUTPUT);
    cv::dft(Y, FY, cv::DFT_COMPLEX_OUTPUT);
    cv::mulSpectrums(FX, FY, FProd, 0, true);
    cv::idft(FProd, corr, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);

    double minVal = 0.0, maxVal = 0.0;
    cv::Point minLoc, maxLoc;
    cv::minMaxLoc(corr, &minVal, &maxVal, &minLoc, &maxLoc);

    double noise_energy_sum = 0.0;
    long valid_count = 0;

    for (int r = 0; r < H; ++r) {
        int dr = std::abs(r - maxLoc.y);
        dr = std::min(dr, H - dr);

        const double* p_row = corr.ptr<double>(r);
        for (int c = 0; c < W; ++c) {
            int dc = std::abs(c - maxLoc.x);
            dc = std::min(dc, W - dc);

            if (dr <= exclusion_radius && dc <= exclusion_radius) continue;

            double val = p_row[c];
            noise_energy_sum += val * val;
            valid_count++;
        }
    }

    double mean_noise_energy = noise_energy_sum / std::max(1L, valid_count);
    double sign = (maxVal >= 0.0) ? 1.0 : -1.0;
    double pce = (sign * maxVal * maxVal) / (mean_noise_energy + 1e-18);

    int shift_y = (maxLoc.y <= H / 2) ? maxLoc.y : (maxLoc.y - H);
    int shift_x = (maxLoc.x <= W / 2) ? maxLoc.x : (maxLoc.x - W);

    PceResult res;
    res.pce_value = pce;
    res.peak_correlation = maxVal;
    res.peak_shift = cv::Point(shift_x, shift_y);
    res.same_sensor_match = (pce > 60.0);
    return res;
}