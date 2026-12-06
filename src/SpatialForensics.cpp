#include "SpatialForensics.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

SpatialForensicReport SpatialForensics::analyze(const cv::Mat& bgr_image, int ela_jpeg_quality) {
    CV_Assert(!bgr_image.empty() && bgr_image.channels() == 3);

    SpatialForensicReport report;
    report.ela = computeELA(bgr_image, ela_jpeg_quality);
    report.ycbcr = analyzeYcbcrNoiseCorrelation(bgr_image);

    // 1. Interpretação pericial do ELA
    if (report.ela.local_manipulation_detected) {
        report.findings.push_back(
            "Anomalia localizada no Error Level Analysis (ELA) em " +
            std::to_string(static_cast<int>(report.ela.local_anomaly_ratio * 100.0)) +
            "% da área (Z-Score máximo = " + std::to_string(report.ela.max_block_zscore) +
            "): indício de inserção/edição local salva em formato sem perda ou re-salva."
        );
    }

    // 2. Interpretação pericial da correlação cromática YCbCr
    if (report.ycbcr.global_ai_synthesis_suspect) {
        report.findings.push_back(
            "Alta correlação de ruído residual entre luminância e crominância (|r_Y,C| = " +
            std::to_string(report.ycbcr.max_luma_chroma_corr) +
            "): padrão estatístico típico de decodificadores de IA generativa (VAE/GAN)."
        );
    } else if (report.ycbcr.local_ai_inpainting_suspect) {
        report.findings.push_back(
            "Inconsistência cromática local detectada em " +
            std::to_string(static_cast<int>(report.ycbcr.local_ai_inpaint_ratio * 100.0)) +
            "% da imagem: possível preenchimento generativo (AI inpainting) localizado."
        );
    }

    // 3. Cálculo do score consolidado do módulo espacial [0.0 .. 1.0]
    double score = 0.92;

    if (report.ela.local_manipulation_detected) {
        score -= std::min(0.40, 0.20 + report.ela.local_anomaly_ratio * 1.2);
    }
    if (report.ycbcr.global_ai_synthesis_suspect) {
        score -= std::min(0.55, (report.ycbcr.max_luma_chroma_corr - 0.22) * 1.6);
    } else if (report.ycbcr.local_ai_inpainting_suspect) {
        score -= 0.35;
    }

    report.integrity_score = std::clamp(score, 0.0, 1.0);
    report.confidence_weight = 0.85;
    return report;
}

ElaAnalysisResult SpatialForensics::computeELA(const cv::Mat& bgr_image, int jpeg_quality) {
    ElaAnalysisResult res;

    // 1. Recomprime a imagem em memória usando JPEG na qualidade especificada
    std::vector<uchar> encoded_buf;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality};
    cv::imencode(".jpg", bgr_image, encoded_buf, params);

    cv::Mat recompressed = cv::imdecode(encoded_buf, cv::IMREAD_COLOR);

    // 2. Calcula a diferença absoluta pixel a pixel em precisão dupla
    cv::Mat orig_64f, recomp_64f, diff_64f;
    bgr_image.convertTo(orig_64f, CV_64F);
    recompressed.convertTo(recomp_64f, CV_64F);
    cv::absdiff(orig_64f, recomp_64f, diff_64f);

    // Visualização clássica ELA (amplificação de 15x para inspeção pericial)
    cv::Mat amplified;
    diff_64f.convertTo(amplified, CV_8U, 15.0);
    res.ela_amplified_bgr = amplified;

    // 3. Reduz os 3 canais para um mapa escalar de energia de erro por pixel
    std::vector<cv::Mat> ch(3);
    cv::split(diff_64f, ch);
    cv::Mat error_mag = (ch[0] + ch[1] + ch[2]) / 3.0;

    cv::Scalar mean_err, std_err;
    cv::meanStdDev(error_mag, mean_err, std_err);
    res.global_mean_error = mean_err[0];
    res.global_std_error = std_err[0];

    // 4. Avaliação em grade de blocos 16x16 para localizar regiões adulteradas
    const int block_size = 16;
    const int bh = error_mag.rows / block_size;
    const int bw = error_mag.cols / block_size;

    if (bh < 4 || bw < 4) {
        res.ela_anomaly_heatmap_bgr = amplified.clone();
        return res;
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

    // Estatística robusta (Mediana e MAD) para evitar que a área adulterada distorça a referência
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

    // Normaliza pela borda/textura local para não penalizar contornos naturais nítidos
    cv::Mat energy_32f, local_med_32f, local_med_64f;
    block_energy.convertTo(energy_32f, CV_32F);
    cv::medianBlur(energy_32f, local_med_32f, 5);
    local_med_32f.convertTo(local_med_64f, CV_64F);

    cv::Mat z_map(bh, bw, CV_64F);
    int anomalous_blocks = 0;
    double max_z = 0.0;

    for (int y = 0; y < bh; ++y) {
        for (int x = 0; x < bw; ++x) {
            double val = block_energy.at<double>(y, x);
            double z_global = std::abs(val - median_energy) / robust_sigma;
            double z_local = std::abs(val - local_med_64f.at<double>(y, x)) / robust_sigma;
            double z = 0.6 * z_global + 0.4 * z_local;

            z_map.at<double>(y, x) = z;
            if (z > max_z) max_z = z;
            if (z > 4.2) anomalous_blocks++;
        }
    }

    res.max_block_zscore = max_z;
    res.local_anomaly_ratio = static_cast<double>(anomalous_blocks) / (bh * bw);
    // Manipulação localizada típica ocupa entre 1.5% e 75% da imagem
    res.local_manipulation_detected = (res.local_anomaly_ratio > 0.015 &&
                                       res.local_anomaly_ratio < 0.75 &&
                                       max_z > 5.0);

    // Gera mapa de calor suavizado na resolução original
    cv::Mat prob_map;
    cv::GaussianBlur(z_map, prob_map, cv::Size(3, 3), 0.8);
    cv::normalize(prob_map, prob_map, 0, 255, cv::NORM_MINMAX);

    cv::Mat prob_8u, upscaled;
    prob_map.convertTo(prob_8u, CV_8U);
    cv::resize(prob_8u, upscaled, bgr_image.size(), 0, 0, cv::INTER_CUBIC);
    cv::applyColorMap(upscaled, res.ela_anomaly_heatmap_bgr, cv::COLORMAP_JET);

    return res;
}

cv::Mat SpatialForensics::extractSrmHighPassResidual(const cv::Mat& channel_64f) {
    // Filtro passa-alta de 2ª ordem (SRM KV-kernel 3x3) para suprimir conteúdo semântico
    // e isolar o ruído fino do sensor ou do gerador sintético
    static const cv::Mat srm_kernel = (cv::Mat_<double>(3, 3) <<
        -1.0,  2.0, -1.0,
         2.0, -4.0,  2.0,
        -1.0,  2.0, -1.0) / 4.0;

    cv::Mat residual;
    cv::filter2D(channel_64f, residual, CV_64F, srm_kernel, cv::Point(-1, -1), 0.0, cv::BORDER_REFLECT_101);
    return residual;
}

double SpatialForensics::computePearsonCorrelation(const cv::Mat& mat_a, const cv::Mat& mat_b) {
    CV_Assert(mat_a.size() == mat_b.size() && mat_a.type() == CV_64F && mat_b.type() == CV_64F);

    cv::Scalar mean_a, std_a, mean_b, std_b;
    cv::meanStdDev(mat_a, mean_a, std_a);
    cv::meanStdDev(mat_b, mean_b, std_b);

    double denom = std_a[0] * std_b[0];
    if (denom < 1e-12) return 0.0; // Região completamente plana sem ruído

    cv::Mat centered_a = mat_a - mean_a[0];
    cv::Mat centered_b = mat_b - mean_b[0];
    cv::Mat prod;
    cv::multiply(centered_a, centered_b, prod);

    double cov = cv::mean(prod)[0];
    return std::clamp(cov / denom, -1.0, 1.0);
}

YcbcrNoiseResult SpatialForensics::analyzeYcbcrNoiseCorrelation(const cv::Mat& bgr_image) {
    YcbcrNoiseResult res;

    // 1. Converte BGR para YCrCb (Canal 0 = Y, Canal 1 = Cr, Canal 2 = Cb)
    cv::Mat ycrcb, ycrcb_64f;
    cv::cvtColor(bgr_image, ycrcb, cv::COLOR_BGR2YCrCb);
    ycrcb.convertTo(ycrcb_64f, CV_64F);

    std::vector<cv::Mat> ch(3);
    cv::split(ycrcb_64f, ch);

    // 2. Extrai o ruído residual de alta frequência de cada canal separadamente
    cv::Mat res_Y  = extractSrmHighPassResidual(ch[0]);
    cv::Mat res_Cr = extractSrmHighPassResidual(ch[1]);
    cv::Mat res_Cb = extractSrmHighPassResidual(ch[2]);

    // 3. Calcula a correlação global entre canais
    res.corr_y_cr  = computePearsonCorrelation(res_Y, res_Cr);
    res.corr_y_cb  = computePearsonCorrelation(res_Y, res_Cb);
    res.corr_cr_cb = computePearsonCorrelation(res_Cr, res_Cb);

    res.max_luma_chroma_corr = std::max(std::abs(res.corr_y_cr), std::abs(res.corr_y_cb));

    // Em fotografias reais de câmera, |corr(Y, Cr)| e |corr(Y, Cb)| são baixas (< 0.18).
    // Em imagens geradas por modelos de difusão/GANs, excedem 0.28 devido ao decoder RGB conjunto.
    res.global_ai_synthesis_suspect = (res.max_luma_chroma_corr > 0.28);

    // 4. Varredura em blocos 32x32 para detectar AI Inpainting (alteração local em foto real)
    const int win = 32;
    const int gh = bgr_image.rows / win;
    const int gw = bgr_image.cols / win;

    if (gh >= 2 && gw >= 2) {
        cv::Mat local_corr_map(gh, gw, CV_64F);
        int synthetic_windows = 0;

        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x) {
                cv::Rect roi(x * win, y * win, win, win);
                double c_y_cr = std::abs(computePearsonCorrelation(res_Y(roi), res_Cr(roi)));
                double c_y_cb = std::abs(computePearsonCorrelation(res_Y(roi), res_Cb(roi)));
                double local_max = std::max(c_y_cr, c_y_cb);

                local_corr_map.at<double>(y, x) = local_max;
                if (local_max > 0.35) synthetic_windows++;
            }
        }

        res.local_ai_inpaint_ratio = static_cast<double>(synthetic_windows) / (gh * gw);
        res.local_ai_inpainting_suspect = (!res.global_ai_synthesis_suspect &&
                                           res.local_ai_inpaint_ratio > 0.03 &&
                                           res.local_ai_inpaint_ratio < 0.70);

        // Gera mapa de calor da correlação cromática local
        cv::Mat map_8u, upscaled;
        local_corr_map.convertTo(map_8u, CV_8U, 255.0);
        cv::resize(map_8u, upscaled, bgr_image.size(), 0, 0, cv::INTER_CUBIC);
        cv::applyColorMap(upscaled, res.chroma_corr_heatmap_bgr, cv::COLORMAP_JET);
    } else {
        res.chroma_corr_heatmap_bgr = cv::Mat::zeros(bgr_image.size(), CV_8UC3);
    }

    return res;
}