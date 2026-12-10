#ifndef METADATA_AUDITOR_HPP
#define METADATA_AUDITOR_HPP

#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct DqtTableInfo {
    int table_id = -1;                 // 0 = Luminância (Y), 1 = Crominância (Cb/Cr)
    std::array<uint16_t, 64> values{}; // Ordem natural 8x8 (row-major)
    int matched_ijg_quality = -1;      // 1..100 se corresponder ao padrão libjpeg/IJG, -1 se proprietária
    double mean_quant_step = 0.0;      // Média dos passos (indica severidade da compressão)
};

struct MetadataAuditResult {
    bool is_valid_jpeg = false;
    bool is_valid_png = false;
    int image_width = 0;
    int image_height = 0;

    // Resultados DQT (libjpeg)
    std::vector<DqtTableInfo> dqt_tables;
    bool is_standard_ijg_dqt = false;
    int estimated_jpeg_quality = -1;
    bool high_compression_detected = false; // Q < 60 (degrada evidências físicas)

    // Resultados específicos de Chunks PNG e DPI estruturado
    bool has_png_chunks = false;
    int png_dpi = -1;
    int exif_dpi = -1;
    int exif_orientation = 1;       // 1..8 conforme padrão EXIF Orientation
    bool has_screen_dpi = false;    // 72, 96, 120, 144 DPI
    bool has_scanner_dpi = false;   // 200, 300, 400, 600, 1200 DPI
    std::string png_icc_profile;

    // Resultados EXIF / XMP / C2PA (Exiv2 + Scan Binário)
    bool has_exif = false;
    bool has_xmp = false;
    bool has_c2pa_manifest = false;
    bool c2pa_declares_ai = false;
    bool has_camera_tags = false;
    bool has_editing_software_tag = false;
    bool has_xmp_edit_history = false;
    bool has_ai_source_tag = false;
    bool timestamp_mismatch = false;
    bool dqt_exif_contradiction = false;

    std::string camera_make;
    std::string camera_model;
    std::string software_tag;
    std::string date_original;
    std::string date_modified;

    // Saída probabilística para o FusionEngine
    double integrity_score = 0.5;   // 0.0 (adulterada/contraditória) a 1.0 (íntegra)
    double confidence_weight = 1.0; // Peso da evidência de metadados
    std::vector<std::string> findings;
};

class MetadataAuditor {
public:
    static MetadataAuditResult analyze(const std::string& filepath);

private:
    static bool extractDqtWithLibjpeg(const std::string& filepath, MetadataAuditResult& result);
    static int matchStandardIjgTable(const std::array<uint16_t, 64>& table, bool is_luminance);
    static bool inspectPngChunks(const std::string& filepath, MetadataAuditResult& result);
    static void inspectExifAndXmp(const std::string& filepath, MetadataAuditResult& result);
    static bool scanForC2paMarker(const std::string& filepath, bool& out_declares_ai);
    static void computeScoreAndFlags(MetadataAuditResult& result);
};

#endif // METADATA_AUDITOR_HPP