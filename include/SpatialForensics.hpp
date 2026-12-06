#ifndef SPATIAL_FORENSICS_HPP
#define SPATIAL_FORENSICS_HPP

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

struct ElaAnalysisResult {
    double global_mean_error = 0.0;      // Média global de erro ELA (escala 0..255)
    double global_std_error = 0.0;       // Desvio padrão global do ELA
    double local_anomaly_ratio = 0.0;    // Fração de blocos 16x16 com erro discrepante (splicing/inpainting)
    double max_block_zscore = 0.0;       // Maior Z-score local detectado
    bool local_manipulation_detected = false;

    cv::Mat ela_amplified_bgr;           // Visualização clássica ELA amplificada (15x)
    cv::Mat ela_anomaly_heatmap_bgr;     // Mapa de calor destacando blocos suspeitos
};

struct YcbcrNoiseResult {
    double corr_y_cr = 0.0;              // Correlação global de ruído entre Y e Cr
    double corr_y_cb = 0.0;              // Correlação global de ruído entre Y e Cb
    double corr_cr_cb = 0.0;             // Correlação global de ruído entre Cr e Cb
    double max_luma_chroma_corr = 0.0;   // max(|corr_y_cr|, |corr_y_cb|)

    double local_ai_inpaint_ratio = 0.0; // Fração de janelas 32x32 com correlação sintética anômala
    bool global_ai_synthesis_suspect = false;
    bool local_ai_inpainting_suspect = false;

    cv::Mat chroma_corr_heatmap_bgr;     // Mapa espacial de correlação local Y-Chroma
};

struct SpatialForensicReport {
    ElaAnalysisResult ela;
    YcbcrNoiseResult ycbcr;

    double integrity_score = 0.5;        // 0.0 (adulterada/sintética) a 1.0 (íntegra)
    double confidence_weight = 0.85;
    std::vector<std::string> findings;
};

class SpatialForensics {
public:
    static SpatialForensicReport analyze(const cv::Mat& bgr_image, int ela_jpeg_quality = 90);

    static ElaAnalysisResult computeELA(const cv::Mat& bgr_image, int jpeg_quality = 90);
    static YcbcrNoiseResult analyzeYcbcrNoiseCorrelation(const cv::Mat& bgr_image);

private:
    static cv::Mat extractSrmHighPassResidual(const cv::Mat& channel_64f);
    static double computePearsonCorrelation(const cv::Mat& mat_a, const cv::Mat& mat_b);
};

#endif // SPATIAL_FORENSICS_HPP