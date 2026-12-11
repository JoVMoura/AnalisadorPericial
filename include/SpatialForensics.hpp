#ifndef SPATIAL_FORENSICS_HPP
#define SPATIAL_FORENSICS_HPP

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

struct ElaAnalysisResult {
    double global_mean_error = 0.0;
    double global_std_error = 0.0;
    double max_block_zscore = 0.0;
    double local_anomaly_ratio = 0.0;
    bool local_manipulation_detected = false;

    cv::Mat ela_amplified_bgr;
    cv::Mat ela_anomaly_heatmap_bgr;
};

struct YcbcrNoiseResult {
    double corr_y_cr = 0.0;
    double corr_y_cb = 0.0;
    double corr_cr_cb = 0.0;
    double max_luma_chroma_corr = 0.0;
    bool global_ai_synthesis_suspect = false;

    double local_ai_inpaint_ratio = 0.0;
    bool local_ai_inpainting_suspect = false;
    cv::Mat chroma_corr_heatmap_bgr;
};

struct SpatialForensicReport {
    ElaAnalysisResult ela;
    YcbcrNoiseResult ycbcr;
    bool spatially_colocalized = false;

    double integrity_score = 0.5;
    double confidence_weight = 0.85;
    std::vector<std::string> findings;
};

class SpatialForensics {
public:
    static SpatialForensicReport analyze(const cv::Mat& bgr_image,
                                         int ela_jpeg_quality = 90,
                                         bool is_screen_capture = false,
                                         bool is_lossless_non_camera = false);

    static ElaAnalysisResult computeELA(const cv::Mat& bgr_image, int jpeg_quality = 90);
    static cv::Mat extractSrmHighPassResidual(const cv::Mat& channel_64f);
    static double computePearsonCorrelation(const cv::Mat& mat_a, const cv::Mat& mat_b);
    static YcbcrNoiseResult analyzeYcbcrNoiseCorrelation(const cv::Mat& bgr_image);
};

#endif // SPATIAL_FORENSICS_HPP