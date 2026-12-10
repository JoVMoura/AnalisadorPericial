#ifndef PRNU_EXTRACTOR_HPP
#define PRNU_EXTRACTOR_HPP

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

struct FingerprintProfile {
    std::string device_name;       // Identificação do dispositivo (ex.: "iPhone15_Suspeito")
    int calibration_count = 0;     // Quantidade de imagens usadas para estimar K_hat
    double sigma0 = 5.0;           // Parâmetro sigma0 usado na filtragem de Mihcak
    int sensor_width = 0;          // Largura nativa do sensor (W)
    int sensor_height = 0;         // Altura nativa do sensor (H)
    cv::Mat k_hat;                 // Matriz CV_64F (H x W) da impressão digital mestra
};

struct PceResult {
    double pce_value = 0.0;        // Valor PCE (> 60.0 confirma mesmo sensor físico)
    double peak_correlation = 0.0;
    cv::Point peak_shift{0, 0};    // Coordenada (x0, y0) do recorte ou deslocamento toroidal
    int detected_rotation_deg = 0; // Orientação detectada (0, 90, 180 ou 270 graus)
    bool was_cropped = false;      // True se a imagem suspeita for um recorte menor que K_hat
    bool same_sensor_match = false;
    bool local_tampering_detected = false;
    int local_absent_blocks = 0;
    double local_absent_ratio = 0.0;
    std::string diagnostic;
};

class PrnuExtractor {
public:
    // Extrai o ruído residual PRNU (CV_64F) de uma imagem BGR usando filtro de Mihcak
    static cv::Mat extractResidual(const cv::Mat& bgr_image, double sigma0 = 5.0);

    // Gera o perfil completo da impressão digital mestra K_hat a partir de N fotos da câmera
    static FingerprintProfile buildCameraProfile(const std::vector<cv::Mat>& calibration_images,
                                                 const std::string& device_name = "camera_alvo",
                                                 double sigma0 = 5.0);

    // Versão em streaming a partir de caminhos de arquivo (baixo uso de RAM e ignora rotação EXIF)
    static FingerprintProfile buildCameraProfileFromPaths(const std::vector<std::string>& image_paths,
                                                          const std::string& device_name = "camera_alvo",
                                                          double sigma0 = 5.0);

    // Mantido para compatibilidade direta: retorna apenas a matriz K_hat (CV_64F)
    static cv::Mat estimateCameraFingerprint(const std::vector<cv::Mat>& calibration_images,
                                             double sigma0 = 5.0);

    // Persistência em arquivo binário (.bin) da impressão digital mestra
    static bool saveFingerprint(const std::string& filepath, const FingerprintProfile& profile);
    static bool loadFingerprint(const std::string& filepath, FingerprintProfile& out_profile);

    // Sobrecargas simplificadas para salvar/carregar apenas a matriz K_hat
    static bool saveFingerprint(const std::string& filepath, const cv::Mat& k_hat,
                                const std::string& device_name = "camera_alvo",
                                int calibration_count = 1, double sigma0 = 5.0);
    static bool loadFingerprint(const std::string& filepath, cv::Mat& out_k_hat);

    // Compara uma imagem suspeita (inteira, rotacionada ou recortada) contra K_hat
    static PceResult compareWithFingerprint(const cv::Mat& suspect_bgr,
                                            const FingerprintProfile& profile);
    static PceResult compareWithFingerprint(const cv::Mat& suspect_bgr,
                                            const cv::Mat& camera_fingerprint,
                                            double sigma0 = 5.0);

    // Compara duas imagens individuais (suporta recorte da suspeita em relação à referência)
    static PceResult compareTwoImages(const cv::Mat& suspect_bgr,
                                      const cv::Mat& reference_bgr,
                                      double sigma0 = 5.0);

    // Núcleo matemático do PCE entre duas matrizes 2D (CV_64F) de mesmas dimensões
    static PceResult computePCE(const cv::Mat& X, const cv::Mat& Y, int exclusion_radius = 5);

private:
    static PceResult matchAlignedOrCropped(const cv::Mat& W_suspect_raw,
                                           const cv::Mat& K_target);

    static cv::Point findCropOffsetViaFFT(const cv::Mat& W_patch,
                                          const cv::Mat& K_full,
                                          double& out_peak_val);

    static cv::Mat rotateMat90Multiple(const cv::Mat& src, int angle_deg);
    static cv::Mat denoiseChannelMihcak(const cv::Mat& channel_64f, int levels, double sigma0);
    static void dwt2DLevel(const cv::Mat& src, cv::Mat& LL, cv::Mat& LH, cv::Mat& HL, cv::Mat& HH);
    static cv::Mat idwt2DLevel(const cv::Mat& LL, const cv::Mat& LH, const cv::Mat& HL, const cv::Mat& HH);
    static cv::Mat mihcakSubbandShrinkage(const cv::Mat& subband, double sigma0_sq);
    static void zeroMeanColumnsAndRows(cv::Mat& mat);
};

#endif // PRNU_EXTRACTOR_HPP