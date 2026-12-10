#ifndef DCT_FORENSICS_HPP
#define DCT_FORENSICS_HPP

#include <opencv2/opencv.hpp>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct QuantizedDctGrid {
    int blocks_h = 0;                                  // Número de blocos 8x8 na vertical
    int blocks_w = 0;                                  // Número de blocos 8x8 na horizontal
    std::array<uint16_t, 64> luma_qtable{};            // Tabela DQT de luminância (q2)
    std::vector<std::array<int16_t, 64>> luma_blocks;  // Coeficientes DCT quantizados (ordem natural 8x8)
};

struct DctForensicResult {
    bool success = false;
    int blocks_h = 0;
    int blocks_w = 0;

    // Métricas globais de dupla compressão
    double comb_periodicity_score = 0.0; // Razão pico/fundo no espectro do histograma AC
    int estimated_primary_period = 1;    // Período dominante p detectado (p > 1 sugere dupla compressão)
    double benford_divergence = 0.0;     // Divergência do primeiro dígito AC em relação à compressão única
    double luma_mean_quant_step = 0.0;   // Passo médio da tabela DQT de luminância (identifica Q >= 95%)
    bool double_compression_detected = false;

    // Métricas de manipulação local
    double local_tampering_ratio = 0.0;  // Fração de blocos 8x8 com anomalia estatística
    double max_block_anomaly = 0.0;      // Pico máximo de probabilidade de adulteração local
    cv::Mat block_probability_map;       // Matriz CV_64F (blocks_h x blocks_w) no intervalo [0, 1]
    cv::Mat tampering_heatmap_bgr;       // Mapa de calor visual (CV_8UC3) na resolução da imagem

    // Saída para o FusionEngine
    double integrity_score = 0.5;        // 0.0 (adulterada/re-salva) a 1.0 (compressão única íntegra)
    double confidence_weight = 1.0;
    std::vector<std::string> findings;
};

class DctForensics {
public:
    static DctForensicResult analyze(const std::string& filepath, int exif_orientation = 1);

private:
    static bool extractQuantizedDct(const std::string& filepath, QuantizedDctGrid& grid, std::vector<std::string>& findings);
    static void analyzeGlobalHistograms(const QuantizedDctGrid& grid, DctForensicResult& result,
                                        std::array<int, 7>& out_ac_periods,
                                        std::array<double, 7>& out_ac_snrs);
    static double computeBenfordDivergence(const QuantizedDctGrid& grid);
    static void localizeTamperedRegions(const QuantizedDctGrid& grid, DctForensicResult& result,
                                        const std::array<int, 7>& ac_periods,
                                        const std::array<double, 7>& ac_snrs,
                                        int exif_orientation);
    static void computeFinalScore(DctForensicResult& result);
};

#endif // DCT_FORENSICS_HPP