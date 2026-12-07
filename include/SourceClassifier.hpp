#ifndef SOURCE_CLASSIFIER_HPP
#define SOURCE_CLASSIFIER_HPP

#include "MetadataAuditor.hpp"
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

enum class DeclaredSource {
    UNKNOWN, // Modo Cego (Blind)
    CAMERA,
    SCANNER,
    PRINT
};

struct CfaEmMetrics {
    double green_diagonal_peak_snr = 0.0; // Pico em (0.5, 0.5) ciclos/pixel (grade quincunx G)
    double rb_axial_peak_snr = 0.0;       // Picos em (0, 0.5) e (0.5, 0) ciclos/pixel (grade R/B)
    double combined_cfa_score = 0.0;      // Força consolidada da periodicidade Bayer
    double peak_prominence = 0.0;         // Contraste local do pico Nyquist contra anel vizinho
    bool cfa_grid_detected = false;

    cv::Mat probability_map_green;        // Mapa posterior w(x,y) CV_64F no intervalo [0, 1]
    cv::Mat cfa_spectrum_heatmap_bgr;     // Espectro FFT 2D de w(x,y) destacando os picos Bayer
};

struct SourceClassificationResult {
    CfaEmMetrics cfa;

    // Métricas físicas complementares (Scanner vs. Print vs. Câmera)
    double flat_region_noise_std = 0.0;      // Ruído residual em regiões sem bordas (print UI ~ 0)
    double multiplicative_noise_slope = 0.0; // Crescimento da variância com luminância (câmera > 0)
    double scanner_1d_anisotropy = 0.0;      // Razão de correlação 1D linha/coluna (scanner > 3.2)

    // Distribuição de probabilidade entre as três classes
    double prob_camera = 0.0;
    double prob_scanner = 0.0;
    double prob_print = 0.0;
    DeclaredSource inferred_source = DeclaredSource::UNKNOWN;

    // Saída para o FusionEngine
    double integrity_score = 0.5;            // Consistência com a fonte (declarada ou inferida)
    double confidence_weight = 0.90;
    std::vector<std::string> findings;
};

class SourceClassifier {
public:
    // Analisa a origem física da imagem. Se declared == UNKNOWN, opera em modo cego.
    static SourceClassificationResult analyze(const cv::Mat& bgr_image,
                                            DeclaredSource declared = DeclaredSource::UNKNOWN,
                                            const MetadataAuditResult* metadata = nullptr,
                                            int em_iterations = 12);

    // Executa o algoritmo EM de Popescu & Farid em um único canal (CV_64F, escala 0..255)
    static cv::Mat runEmDemosaicingChannel(const cv::Mat& channel_64f,
                                           int max_iterations,
                                           std::vector<double>& out_kernel);

private:
    static CfaEmMetrics evaluateBayerPeriodicity(const cv::Mat& bgr_roi, int em_iterations);
    static double measureSpectrumBayerPeaks(const cv::Mat& prob_map,
                                            bool check_diagonal,
                                            bool check_axial,
                                            double* out_prominence = nullptr,
                                            cv::Mat* out_log_spectrum = nullptr);

    static void analyzePhysicalNoiseSignatures(const cv::Mat& bgr_image,
                                               SourceClassificationResult& result);
    static void computeClassProbabilitiesAndScore(DeclaredSource declared,
                                                  const MetadataAuditResult* metadata,
                                                  SourceClassificationResult& result);
};

#endif // SOURCE_CLASSIFIER_HPP