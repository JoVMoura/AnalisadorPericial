#include "MetadataAuditor.hpp"
#include "DctForensics.hpp"
#include "SpatialForensics.hpp"
#include "SourceClassifier.hpp"
#include "PrnuExtractor.hpp"
#include "FusionEngine.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// ============================================================================
// 1. UTILITÁRIOS DE CADEIA DE CUSTÓDIA (SHA-256) E FORMATAÇÃO
// ============================================================================

class Sha256 {
public:
    static std::string hashFile(const std::string& filepath) {
        std::ifstream file(filepath, std::ios::binary);
        if (!file.is_open()) return "INDISPONIVEL";

        Sha256 ctx;
        char buffer[8192];
        while (file.read(buffer, sizeof(buffer)) || file.gcount() > 0) {
            ctx.update(reinterpret_cast<const uint8_t*>(buffer),
                       static_cast<size_t>(file.gcount()));
        }
        return ctx.finalHex();
    }

private:
    uint32_t state[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };
    uint64_t bitlen = 0;
    uint8_t data[64]{};
    size_t datalen = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void transform() {
        static constexpr uint32_t k[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
        };

        uint32_t m[64];
        for (int i = 0, j = 0; i < 16; ++i, j += 4) {
            m[i] = (static_cast<uint32_t>(data[j]) << 24) |
                   (static_cast<uint32_t>(data[j + 1]) << 16) |
                   (static_cast<uint32_t>(data[j + 2]) << 8) |
                   (static_cast<uint32_t>(data[j + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
            uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
            m[i] = m[i - 16] + s0 + m[i - 7] + s1;
        }

        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + k[i] + m[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;

            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }

        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* in, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            data[datalen++] = in[i];
            if (datalen == 64) {
                transform();
                bitlen += 512;
                datalen = 0;
            }
        }
    }

    std::string finalHex() {
        size_t i = datalen;
        if (datalen < 56) {
            data[i++] = 0x80;
            while (i < 56) data[i++] = 0x00;
        } else {
            data[i++] = 0x80;
            while (i < 64) data[i++] = 0x00;
            transform();
            std::memset(data, 0, 56);
        }
        bitlen += datalen * 8;
        for (int j = 0; j < 8; ++j) {
            data[63 - j] = static_cast<uint8_t>(bitlen >> (j * 8));
        }
        transform();

        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint32_t s : state) {
            oss << std::setw(8) << s;
        }
        return oss.str();
    }
};

std::string currentTimestampIso() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S");
    return oss.str();
}

std::string escapeJson(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b"; break;
            case '\f': oss << "\\f"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (c < 0x20) {
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c);
                } else {
                    oss << static_cast<char>(c);
                }
        }
    }
    return oss.str();
}

std::string escapeHtml(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '&':  out += "&amp;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default:   out += c; break;
        }
    }
    return out;
}

std::string sourceToLabel(DeclaredSource src) {
    switch (src) {
        case DeclaredSource::CAMERA:  return "Camera Digital";
        case DeclaredSource::SCANNER: return "Scanner Optico";
        case DeclaredSource::PRINT:   return "Captura de Tela (Print)";
        default:                      return "Nao Declarada (Modo Cego)";
    }
}

// ============================================================================
// 2. ANÁLISE ESPECTRAL FFT 2D SOBRE RESÍDUO WAVELET (DETECÇÃO DE UPSAMPLING IA)
// ============================================================================

double computeResidualFftZScore(const cv::Mat& residual_64f, cv::Mat& out_heatmap_bgr) {
    // Se o resíduo for praticamente nulo (ex.: captura de tela totalmente chapada),
    // não há espectro de ruído para acusar periodicidade sintética
    double max_abs_res = 0.0;
    cv::minMaxLoc(cv::abs(residual_64f), nullptr, &max_abs_res);
    if (max_abs_res < 1e-6 || residual_64f.rows < 16 || residual_64f.cols < 16) {
        out_heatmap_bgr = cv::Mat::zeros(residual_64f.size(), CV_8UC3);
        return 0.0;
    }

    // Aplica janela de Hanning antes da DFT 2D para suprimir vazamento espectral das bordas
    cv::Mat centered = residual_64f - cv::mean(residual_64f)[0];
    cv::Mat hann;
    cv::createHanningWindow(hann, centered.size(), CV_64F);
    cv::Mat windowed = centered.mul(hann);

    // Garante dimensões ótimas PARES para que o FFT Shift de quadrantes seja exato
    int m = cv::getOptimalDFTSize(windowed.rows);
    if (m & 1) m = cv::getOptimalDFTSize(m + 1);
    int n = cv::getOptimalDFTSize(windowed.cols);
    if (n & 1) n = cv::getOptimalDFTSize(n + 1);

    cv::Mat padded;
    cv::copyMakeBorder(windowed, padded, 0, m - windowed.rows, 0, n - windowed.cols,
                       cv::BORDER_CONSTANT, cv::Scalar::all(0));

    cv::Mat complex_img;
    cv::dft(padded, complex_img, cv::DFT_COMPLEX_OUTPUT);

    cv::Mat planes[2];
    cv::split(complex_img, planes);
    cv::Mat mag;
    cv::magnitude(planes[0], planes[1], mag);
    mag += cv::Scalar::all(1e-12);
    cv::log(mag, mag);

    // Centraliza quadrantes (FFT Shift exato pois m e n são pares)
    int cx = mag.cols / 2;
    int cy = mag.rows / 2;
    cv::Mat q0(mag, cv::Rect(0, 0, cx, cy));
    cv::Mat q1(mag, cv::Rect(cx, 0, cx, cy));
    cv::Mat q2(mag, cv::Rect(0, cy, cx, cy));
    cv::Mat q3(mag, cv::Rect(cx, cy, cx, cy));
    cv::Mat tmp;
    q0.copyTo(tmp); q3.copyTo(q0); tmp.copyTo(q3);
    q1.copyTo(tmp); q2.copyTo(q1); tmp.copyTo(q2);

    // Máscara binária excluindo os eixos centrais (DC + bordas ortogonais naturais)
    // tanto no cálculo de média/desvio quanto na busca de máximo (evita bug de log negativo vs. 0)
    cv::Mat valid_mask = cv::Mat::ones(mag.size(), CV_8U);
    int axis_half = std::min(6, std::min(cx, cy) - 1);
    if (axis_half > 0) {
        cv::rectangle(valid_mask, cv::Rect(0, cy - axis_half, mag.cols, 2 * axis_half + 1),
                      cv::Scalar(0), cv::FILLED);
        cv::rectangle(valid_mask, cv::Rect(cx - axis_half, 0, 2 * axis_half + 1, mag.rows),
                      cv::Scalar(0), cv::FILLED);
    }

    cv::Scalar mean_v, std_v;
    cv::meanStdDev(mag, mean_v, std_v, valid_mask);

    double max_off_axis = 0.0;
    cv::minMaxLoc(mag, nullptr, &max_off_axis, nullptr, nullptr, valid_mask);

    double z_score = (std_v[0] > 1e-6) ? ((max_off_axis - mean_v[0]) / std_v[0]) : 0.0;

    cv::Mat norm_mag, mag_8u;
    cv::normalize(mag, norm_mag, 0, 255, cv::NORM_MINMAX);
    norm_mag.convertTo(mag_8u, CV_8U);
    cv::applyColorMap(mag_8u, out_heatmap_bgr, cv::COLORMAP_JET);

    return z_score;
}

// ============================================================================
// 3. EXPORTAÇÃO DE LAUDOS (JSON E HTML)
// ============================================================================

struct CaseMetadata {
    std::string image_path;
    std::string sha256;
    uintmax_t file_size_bytes = 0;
    std::string timestamp;
    std::string prnu_ref_info = "Nenhuma (Analise Cega de Sensor - Nivel 1)";
};

bool exportJsonReport(const std::string& json_path,
                      const CaseMetadata& meta_case,
                      const ForensicEvidenceBundle& bundle,
                      const FinalForensicVerdict& verdict) {
    std::ofstream out(json_path);
    if (!out.is_open()) return false;

    out << std::fixed << std::setprecision(4);
    out << "{\n";
    out << "  \"chain_of_custody\": {\n";
    out << "    \"file_path\": \"" << escapeJson(meta_case.image_path) << "\",\n";
    out << "    \"sha256\": \"" << meta_case.sha256 << "\",\n";
    out << "    \"file_size_bytes\": " << meta_case.file_size_bytes << ",\n";
    out << "    \"analysis_timestamp\": \"" << meta_case.timestamp << "\",\n";
    out << "    \"dimensions\": \"" << bundle.metadata.image_width << "x" << bundle.metadata.image_height << "\"\n";
    out << "  },\n";

    out << "  \"configuration\": {\n";
    out << "    \"mode\": \"" << (bundle.mode == AnalysisMode::DECLARED ? "DECLARED" : "BLIND") << "\",\n";
    out << "    \"declared_source\": \"" << escapeJson(sourceToLabel(bundle.declared_source)) << "\",\n";
    out << "    \"inferred_source\": \"" << escapeJson(sourceToLabel(bundle.source.inferred_source)) << "\",\n";
    out << "    \"prnu_reference\": \"" << escapeJson(meta_case.prnu_ref_info) << "\"\n";
    out << "  },\n";

    out << "  \"verdict\": {\n";
    out << "    \"reliability_percentage\": " << verdict.reliability_percentage << ",\n";
    out << "    \"category_label\": \"" << escapeJson(verdict.category_label) << "\",\n";
    out << "    \"base_weighted_score\": " << verdict.base_weighted_score << ",\n";
    out << "    \"compression_attenuation_gamma\": " << verdict.compression_attenuation_gamma << ",\n";
    out << "    \"epistemic_certainty_kappa\": " << verdict.epistemic_certainty_kappa << ",\n";
    out << "    \"veto_multiplier\": " << verdict.veto_multiplier << "\n";
    out << "  },\n";

    out << "  \"module_contributions\": [\n";
    for (size_t i = 0; i < verdict.contributions.size(); ++i) {
        const auto& c = verdict.contributions[i];
        out << "    {\n";
        out << "      \"module\": \"" << escapeJson(c.module_name) << "\",\n";
        out << "      \"raw_score\": " << c.raw_score << ",\n";
        out << "      \"base_weight\": " << c.base_weight << ",\n";
        out << "      \"effective_weight\": " << c.effective_weight << "\n";
        out << "    }" << (i + 1 < verdict.contributions.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    out << "  \"technical_metrics\": {\n";
    out << "    \"jpeg_quality_estimated\": " << bundle.metadata.estimated_jpeg_quality << ",\n";
    out << "    \"standard_ijg_dqt\": " << (bundle.metadata.is_standard_ijg_dqt ? "true" : "false") << ",\n";
    out << "    \"c2pa_manifest_present\": " << (bundle.metadata.has_c2pa_manifest ? "true" : "false") << ",\n";
    out << "    \"dct_double_compression\": " << (bundle.dct.double_compression_detected ? "true" : "false") << ",\n";
    out << "    \"dct_benford_divergence\": " << bundle.dct.benford_divergence << ",\n";
    out << "    \"dct_local_tampering_ratio\": " << bundle.dct.local_tampering_ratio << ",\n";
    out << "    \"ela_mean_error\": " << bundle.spatial.ela.global_mean_error << ",\n";
    out << "    \"ela_local_anomaly_ratio\": " << bundle.spatial.ela.local_anomaly_ratio << ",\n";
    out << "    \"ycbcr_corr_y_cr\": " << bundle.spatial.ycbcr.corr_y_cr << ",\n";
    out << "    \"ycbcr_corr_y_cb\": " << bundle.spatial.ycbcr.corr_y_cb << ",\n";
    out << "    \"cfa_combined_snr\": " << bundle.source.cfa.combined_cfa_score << ",\n";
    out << "    \"flat_noise_std\": " << bundle.source.flat_region_noise_std << ",\n";
    out << "    \"scanner_1d_anisotropy\": " << bundle.source.scanner_1d_anisotropy << ",\n";
    out << "    \"fft_residual_peak_zscore\": " << bundle.fft_peak_zscore << ",\n";
    out << "    \"source_probabilities\": {\n";
    out << "      \"camera\": " << bundle.source.prob_camera << ",\n";
    out << "      \"scanner\": " << bundle.source.prob_scanner << ",\n";
    out << "      \"print\": " << bundle.source.prob_print << "\n";
    out << "    },\n";
    out << "    \"prnu_pce\": " << (bundle.has_prnu_reference ? bundle.prnu_pce.pce_value : -1.0) << "\n";
    out << "  },\n";

    out << "  \"findings\": [\n";
    for (size_t i = 0; i < verdict.consolidated_findings.size(); ++i) {
        out << "    \"" << escapeJson(verdict.consolidated_findings[i]) << "\""
            << (i + 1 < verdict.consolidated_findings.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    return out.good();
}

bool exportHtmlReport(const std::string& html_path,
                      const CaseMetadata& meta_case,
                      const ForensicEvidenceBundle& bundle,
                      const FinalForensicVerdict& verdict,
                      bool has_dct_map) {
    std::ofstream out(html_path);
    if (!out.is_open()) return false;

    std::string badge_color = "#b91c1c"; // Vermelho (Baixa confiabilidade)
    if (verdict.category == ReliabilityVerdict::HIGH_RELIABILITY) badge_color = "#15803d";
    else if (verdict.category == ReliabilityVerdict::MODERATE_RELIABILITY) badge_color = "#b45309";
    else if (verdict.category == ReliabilityVerdict::INCONCLUSIVE_DEGRADED) badge_color = "#4b5563";

    out << std::fixed << std::setprecision(2);
    out << R"(<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<title>Laudo Pericial de Integridade de Imagem Digital</title>
<style>
  body { font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background: #f3f4f6; color: #1f2937; margin: 0; padding: 24px; }
  .container { max-width: 1120px; margin: 0 auto; background: #ffffff; border-radius: 10px; box-shadow: 0 4px 16px rgba(0,0,0,0.08); padding: 32px; }
  h1 { margin: 0 0 6px 0; font-size: 24px; color: #111827; }
  h2 { font-size: 18px; border-bottom: 2px solid #e5e7eb; padding-bottom: 6px; margin-top: 28px; color: #1f2937; }
  .subtitle { color: #6b7280; font-size: 14px; margin-bottom: 24px; }
  .verdict-box { border-left: 8px solid )" << badge_color << R"(; background: #f9fafb; padding: 20px; border-radius: 6px; display: flex; justify-content: space-between; align-items: center; }
  .score-big { font-size: 42px; font-weight: 800; color: )" << badge_color << R"(; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 12px; }
  .card { background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 6px; padding: 14px; font-size: 13.5px; }
  table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13.5px; }
  th, td { border: 1px solid #e5e7eb; padding: 10px 12px; text-align: left; }
  th { background: #f3f4f6; font-weight: 600; }
  .findings li { margin-bottom: 8px; line-height: 1.45; }
  .gallery { display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 18px; margin-top: 14px; }
  .fig { border: 1px solid #e5e7eb; border-radius: 6px; padding: 10px; background: #fafafa; text-align: center; }
  .fig img { max-width: 100%; height: auto; border-radius: 4px; }
  .fig-cap { font-size: 12.5px; color: #4b5563; margin-top: 8px; }
  code { background: #e5e7eb; padding: 2px 5px; border-radius: 4px; font-size: 12px; }
</style>
</head>
<body>
<div class="container">
  <h1>Relatorio Tecnico de Analise Forense de Imagem Digital</h1>
  <div class="subtitle">Avaliacao Probabilistica Multicamaras (ISO/IEC 27037 &amp; ENFSI) &bull; Gerado em )" << meta_case.timestamp << R"(</div>

  <div class="verdict-box">
    <div>
      <div style="font-size:12px; text-transform:uppercase; letter-spacing:0.05em; color:#6b7280;">Enquadramento Probabilistico</div>
      <div style="font-size:18px; font-weight:700; margin:4px 0;">)" << escapeHtml(verdict.category_label) << R"(</div>
      <div style="font-size:13px; color:#4b5563;">
        Modo: <strong>)" << (bundle.mode == AnalysisMode::DECLARED ? "DECLARADO" : "CEGO (BLIND)") << R"(</strong> |
        Fonte Declarada: <strong>)" << escapeHtml(sourceToLabel(bundle.declared_source)) << R"(</strong> |
        Fonte Inferida: <strong>)" << escapeHtml(sourceToLabel(bundle.source.inferred_source)) << R"(</strong>
      </div>
    </div>
    <div style="text-align:right;">
      <div style="font-size:12px; color:#6b7280;">Indice de Confiabilidade</div>
      <div class="score-big">)" << verdict.reliability_percentage << R"(%</div>
    </div>
  </div>

  <h2>1. Cadeia de Custodia e Parametros do Arquivo</h2>
  <div class="grid-2">
    <div class="card">
      <strong>Arquivo Analisado:</strong> )" << escapeHtml(meta_case.image_path) << R"(<br>
      <strong>Hash SHA-256:</strong> <code>)" << meta_case.sha256 << R"(</code><br>
      <strong>Tamanho:</strong> )" << meta_case.file_size_bytes << R"( bytes
    </div>
    <div class="card">
      <strong>Dimensoes Reais:</strong> )" << bundle.metadata.image_width << " x " << bundle.metadata.image_height << R"( px<br>
      <strong>Qualidade JPEG Estimada:</strong> )" << (bundle.metadata.estimated_jpeg_quality > 0 ? std::to_string(bundle.metadata.estimated_jpeg_quality) + "%" : "Sem perdas / N/A") << R"(<br>
      <strong>Referencia PRNU (Nivel 2):</strong> )" << escapeHtml(meta_case.prnu_ref_info) << R"(
    </div>
  </div>

  <h2>2. Matriz de Evidencias e Ponderacao Dinamica</h2>
  <p style="font-size:13px; color:#4b5563;">
    Fator de retencao por compressao <strong>&gamma;(Q) = )" << verdict.compression_attenuation_gamma << R"(</strong> |
    Certeza epistemica <strong>&kappa; = )" << verdict.epistemic_certainty_kappa << R"(</strong> |
    Multiplicador de veto critico <strong>&Phi; = )" << verdict.veto_multiplier << R"(</strong>
  </p>
  <table>
    <thead>
      <tr>
        <th>Camada Forense</th>
        <th>Integridade Parcial (S<sub>i</sub>)</th>
        <th>Peso Base (W<sub>0</sub>)</th>
        <th>Peso Efetivo (W<sub>eff</sub>)</th>
      </tr>
    </thead>
    <tbody>)";

    for (const auto& c : verdict.contributions) {
        out << "      <tr><td>" << escapeHtml(c.module_name) << "</td>"
            << "<td>" << (c.raw_score * 100.0) << "%</td>"
            << "<td>" << c.base_weight << "</td>"
            << "<td>" << c.effective_weight << "</td></tr>\n";
    }

    out << R"(    </tbody>
  </table>

  <h2>3. Diagnostico Pericial Consolidado</h2>
  <ul class="findings">)";

    for (const auto& f : verdict.consolidated_findings) {
        out << "    <li>" << escapeHtml(f) << "</li>\n";
    }

    out << R"(  </ul>

  <h2>4. Evidencias Visuais e Mapas de Calor</h2>
  <div class="gallery">
    <div class="fig">
      <img src="imagem_original.png" alt="Imagem Analisada">
      <div class="fig-cap"><strong>Evidencia Original</strong><br>Quadro submetido a pericia.</div>
    </div>)";

    if (has_dct_map) {
        out << R"(
    <div class="fig">
      <img src="dct_heatmap.png" alt="Mapa DCT">
      <div class="fig-cap"><strong>Mapa Bayesiano DCT (Blocos 8x8)</strong><br>Destaca regioes com quebra de re-quantizacao (splicing).</div>
    </div>)";
    }

    out << R"(
    <div class="fig">
      <img src="ela_amplificada.png" alt="ELA Amplificado">
      <div class="fig-cap"><strong>Error Level Analysis (ELA 15x)</strong><br>Diferenca de resposta a recompressao JPEG 90%.</div>
    </div>
    <div class="fig">
      <img src="ela_heatmap.png" alt="Heatmap ELA">
      <div class="fig-cap"><strong>Mapa de Anomalia ELA (Z-Score)</strong><br>Localiza insercoes sem perda ou edicoes locais.</div>
    </div>
    <div class="fig">
      <img src="ycbcr_heatmap.png" alt="Correlacao YCbCr">
      <div class="fig-cap"><strong>Correlacao Cromatica YCbCr</strong><br>Areas quentes indicam acoplamento neural (IA/Inpainting).</div>
    </div>
    <div class="fig">
      <img src="cfa_spectrum.png" alt="Espectro CFA">
      <div class="fig-cap"><strong>Espectro FFT do Mapa EM (CFA)</strong><br>Picos nos cantos confirmam filtro Bayer de camera.</div>
    </div>
    <div class="fig">
      <img src="fft_residual.png" alt="Espectro FFT Residual">
      <div class="fig-cap"><strong>Espectro FFT 2D do Ruido Residual</strong><br>Picos fora dos eixos indicam upsampling de redes generativas.</div>
    </div>
  </div>
</div>
</body>
</html>
)";
    return out.good();
}

// ============================================================================
// 4. PARSER DE ARGUMENTOS CLI E FLUXO DE CADASTRO (--enroll)
// ============================================================================

void printUsage(const char* prog) {
    std::cout << "Uso:\n"
              << "  1) Cadastrar sensor (PRNU Nivel 2):\n"
              << "     " << prog << " --enroll --dir <pasta_fotos> --name <id_camera> --out <arquivo.bin>\n\n"
              << "  2) Analisar imagem suspeita:\n"
              << "     " << prog << " --image <arquivo> [--mode declared|blind] [--source camera|scanner|print]\n"
              << "          [--fingerprint <sensor.bin>] [--ref-image <foto_ref.jpg>] [--out-dir <pasta_laudo>]\n";
}

DeclaredSource parseSource(const std::string& s) {
    if (s == "camera")  return DeclaredSource::CAMERA;
    if (s == "scanner") return DeclaredSource::SCANNER;
    if (s == "print")   return DeclaredSource::PRINT;
    return DeclaredSource::UNKNOWN;
}

int runEnrollMode(const std::string& dir_path,
                  const std::string& device_name,
                  const std::string& out_bin_path) {
    if (dir_path.empty() || out_bin_path.empty() || !fs::exists(dir_path)) {
        std::cerr << "Erro: Informe --dir <pasta_valida> e --out <saida.bin> para --enroll.\n";
        return 1;
    }

    std::vector<std::string> valid_paths;
    cv::Size expected_size;

    for (const auto& entry : fs::directory_iterator(dir_path)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".tif" && ext != ".bmp") {
            continue;
        }

        // Lê ignorando rotação EXIF para manter alinhamento físico com o sensor
        cv::Mat img = cv::imread(entry.path().string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (img.empty()) continue;

        if (valid_paths.empty()) {
            expected_size = img.size();
            valid_paths.push_back(entry.path().string());
            std::cout << "[+] Validada: " << entry.path().filename().string()
                      << " (" << img.cols << "x" << img.rows << ")\n";
        } else if (img.size() == expected_size) {
            valid_paths.push_back(entry.path().string());
            std::cout << "[+] Validada: " << entry.path().filename().string() << "\n";
        } else {
            std::cout << "[!] Ignorada (resolucao divergente): "
                      << entry.path().filename().string() << "\n";
        }
    }

    if (valid_paths.size() < 3) {
        std::cerr << "Erro: Sao necessarias pelo menos 3 imagens de mesma resolucao (recomendado: 20 a 50).\n";
        return 1;
    }

    std::cout << "\nEstimando impressao digital mestra K_hat em streaming com " << valid_paths.size() << " imagens...\n";
    FingerprintProfile profile = PrnuExtractor::buildCameraProfileFromPaths(
        valid_paths, device_name.empty() ? "camera_cadastrada" : device_name);

    fs::path out_p(out_bin_path);
    if (out_p.has_parent_path()) {
        fs::create_directories(out_p.parent_path());
    }

    if (!PrnuExtractor::saveFingerprint(out_bin_path, profile)) {
        std::cerr << "Erro ao gravar arquivo binario em: " << out_bin_path << "\n";
        return 1;
    }

    std::cout << "Perfil PRNU salvo com sucesso em: " << out_bin_path << "\n";
    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }

    bool enroll_mode = false;
    std::string enroll_dir;
    std::string device_name;
    std::string enroll_out;

    std::string image_path;
    std::string mode_str = "blind";
    std::string source_str;
    std::string fingerprint_path;
    std::string ref_image_path;
    std::string out_dir = "laudo_pericial";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto nextVal = [&](const std::string& flag, std::string& out_val) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "Erro: Faltando argumento apos " << flag << "\n";
                return false;
            }
            out_val = argv[++i];
            return true;
        };

        if (arg == "--help" || arg == "-h") { printUsage(argv[0]); return 0; }
        else if (arg == "--enroll")      enroll_mode = true;
        else if (arg == "--dir")         { if (!nextVal(arg, enroll_dir)) return 1; }
        else if (arg == "--name")        { if (!nextVal(arg, device_name)) return 1; }
        else if (arg == "--out")         { if (!nextVal(arg, enroll_out)) return 1; }
        else if (arg == "--image")       { if (!nextVal(arg, image_path)) return 1; }
        else if (arg == "--mode")        { if (!nextVal(arg, mode_str)) return 1; }
        else if (arg == "--source")      { if (!nextVal(arg, source_str)) return 1; }
        else if (arg == "--fingerprint") { if (!nextVal(arg, fingerprint_path)) return 1; }
        else if (arg == "--ref-image")   { if (!nextVal(arg, ref_image_path)) return 1; }
        else if (arg == "--out-dir")     { if (!nextVal(arg, out_dir)) return 1; }
        else {
            std::cerr << "Parametro desconhecido: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    if (enroll_mode) {
        return runEnrollMode(enroll_dir, device_name, enroll_out);
    }

    if (image_path.empty() || !fs::exists(image_path)) {
        std::cerr << "Erro: Informe uma imagem valida via --image <arquivo>.\n";
        return 1;
    }

    AnalysisMode mode = (mode_str == "declared") ? AnalysisMode::DECLARED : AnalysisMode::BLIND;
    DeclaredSource declared_source = parseSource(source_str);

    if (mode == AnalysisMode::DECLARED && declared_source == DeclaredSource::UNKNOWN) {
        std::cerr << "Erro: No modo '--mode declared', especifique '--source camera|scanner|print'.\n";
        return 1;
    }

    cv::Mat bgr_image = cv::imread(image_path, cv::IMREAD_COLOR);
    if (bgr_image.empty()) {
        std::cerr << "Erro: OpenCV nao conseguiu decodificar a imagem.\n";
        return 1;
    }

    // Prepara metadados de cadeia de custódia
    CaseMetadata case_meta;
    case_meta.image_path = fs::canonical(image_path).string();
    case_meta.sha256 = Sha256::hashFile(image_path);
    case_meta.file_size_bytes = fs::file_size(image_path);
    case_meta.timestamp = currentTimestampIso();

    ForensicEvidenceBundle bundle;
    bundle.mode = mode;
    bundle.declared_source = declared_source;

    std::cout << "[1/6] Auditando metadados EXIF/XMP/C2PA e tabelas DQT...\n";
    bundle.metadata = MetadataAuditor::analyze(image_path);
    // Garante consistência dimensional com a imagem orientada pelo OpenCV
    bundle.metadata.image_width = bgr_image.cols;
    bundle.metadata.image_height = bgr_image.rows;

    std::cout << "[2/6] Analisando coeficientes DCT do bitstream JPEG...\n";
    bundle.dct = DctForensics::analyze(image_path, bundle.metadata.exif_orientation);

    std::cout << "[3/6] Classificando origem fisica (Algoritmo EM CFA / Ruido 1D / Print)...\n";
    bundle.source = SourceClassifier::analyze(bgr_image, declared_source, &bundle.metadata);

    const bool is_print_context = (declared_source == DeclaredSource::PRINT || bundle.source.inferred_source == DeclaredSource::PRINT);
    const int ela_quality = (bundle.metadata.is_valid_jpeg &&
                             bundle.metadata.estimated_jpeg_quality >= 88 &&
                             bundle.metadata.estimated_jpeg_quality <= 92) ? 85 : 90;

    std::cout << "[4/6] Executando ELA (Q=" << ela_quality << ") e correlacao cromatica YCbCr...\n";
    bundle.spatial = SpatialForensics::analyze(bgr_image, ela_quality, is_print_context);

    std::cout << "[5/6] Extraindo residuo Wavelet de Mihcak e espectro FFT 2D...\n";
    cv::Mat prnu_residual = PrnuExtractor::extractResidual(bgr_image);
    cv::Mat fft_heatmap_bgr;
    bundle.fft_peak_zscore = computeResidualFftZScore(prnu_residual, fft_heatmap_bgr);

    if (!fingerprint_path.empty()) {
        std::cout << "[6/6] Comparando PRNU contra impressao digital cadastrada (.bin)...\n";
        FingerprintProfile profile;
        if (PrnuExtractor::loadFingerprint(fingerprint_path, profile)) {
            cv::Mat bgr_raw = cv::imread(image_path, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
            bundle.has_prnu_reference = true;
            bundle.prnu_pce = PrnuExtractor::compareWithFingerprint(bgr_raw.empty() ? bgr_image : bgr_raw, profile);
            case_meta.prnu_ref_info = profile.device_name + " (" +
                                      std::to_string(profile.calibration_count) + " fotos)";
            bundle.source.findings.push_back(bundle.prnu_pce.diagnostic);
        } else {
            std::cerr << "Aviso: Falha ao carregar perfil PRNU: " << fingerprint_path << "\n";
        }
    } else if (!ref_image_path.empty()) {
        std::cout << "[6/6] Comparando PRNU par-a-par com imagem de referencia...\n";
        cv::Mat bgr_raw = cv::imread(image_path, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        cv::Mat ref_img = cv::imread(ref_image_path, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (!ref_img.empty()) {
            bundle.has_prnu_reference = true;
            bundle.prnu_pce = PrnuExtractor::compareTwoImages(bgr_raw.empty() ? bgr_image : bgr_raw, ref_img);
            case_meta.prnu_ref_info = "Comparacao direta com " + ref_image_path;
            bundle.source.findings.push_back(bundle.prnu_pce.diagnostic);
        }
    } else {
        std::cout << "[6/6] Sem referencia externa de sensor -> operando com PRNU Nivel 1 (cego).\n";
    }

    // Fusão probabilística final
    FinalForensicVerdict verdict = FusionEngine::evaluate(bundle);

    // Salva artefatos visuais e laudos HTML/JSON com verificação de escrita
    fs::create_directories(out_dir);
    auto savePng = [&](const std::string& filename, const cv::Mat& img) {
        if (img.empty()) return;
        std::string full_path = out_dir + "/" + filename;
        if (!cv::imwrite(full_path, img)) {
            std::cerr << "Aviso: Falha ao gravar artefato visual: " << full_path << "\n";
        }
    };
    savePng("imagem_original.png", bgr_image);
    if (bundle.dct.success && !bundle.dct.tampering_heatmap_bgr.empty()) {
        savePng("dct_heatmap.png", bundle.dct.tampering_heatmap_bgr);
    }
    savePng("ela_amplificada.png", bundle.spatial.ela.ela_amplified_bgr);
    savePng("ela_heatmap.png", bundle.spatial.ela.ela_anomaly_heatmap_bgr);
    savePng("ycbcr_heatmap.png", bundle.spatial.ycbcr.chroma_corr_heatmap_bgr);
    savePng("cfa_spectrum.png", bundle.source.cfa.cfa_spectrum_heatmap_bgr);
    savePng("fft_residual.png", fft_heatmap_bgr);

    std::string json_out = out_dir + "/laudo_pericial.json";
    std::string html_out = out_dir + "/laudo_pericial.html";
    if (!exportJsonReport(json_out, case_meta, bundle, verdict)) {
        std::cerr << "Aviso: Falha ao gravar laudo JSON em: " << json_out << "\n";
    }
    if (!exportHtmlReport(html_out, case_meta, bundle, verdict, bundle.dct.success)) {
        std::cerr << "Aviso: Falha ao gravar laudo HTML em: " << html_out << "\n";
    }

    // Resumo no terminal
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n==================================================================\n";
    std::cout << "  INDICE DE CONFIABILIDADE: " << verdict.reliability_percentage << "%\n";
    std::cout << "  ENQUADRAMENTO: " << verdict.category_label << "\n";
    std::cout << "==================================================================\n";
    std::cout << "Laudo HTML salvo em: " << html_out << "\n";
    std::cout << "Laudo JSON salvo em: " << json_out << "\n";

    return 0;
}