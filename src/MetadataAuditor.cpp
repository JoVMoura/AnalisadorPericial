#include "MetadataAuditor.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csetjmp>
#include <cmath>
#include <cctype>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>

// <cstdio> deve ser incluído antes de <jpeglib.h>
#include <jpeglib.h>
#include <exiv2/exiv2.hpp>

namespace {

// Matrizes base padrão Annex K / IJG (libjpeg) em ordem natural 8x8
constexpr std::array<uint16_t, 64> IJG_STD_LUMINANCE = {
    16, 11, 10, 16,  24,  40,  51,  61,
    12, 12, 14, 19,  26,  58,  60,  55,
    14, 13, 16, 24,  40,  57,  69,  56,
    14, 17, 22, 29,  51,  87,  80,  62,
    18, 22, 37, 56,  68, 109, 103,  77,
    24, 35, 55, 64,  81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99
};

constexpr std::array<uint16_t, 64> IJG_STD_CHROMINANCE = {
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99
};

const std::vector<std::string> EDITOR_SIGNATURES = {
    "photoshop", "gimp", "lightroom", "affinity", "canva", "snapseed",
    "picsart", "pillow", "opencv", "lavf", "ffmpeg", "paint"
};

const std::vector<std::string> AI_SIGNATURES = {
    "midjourney", "dall-e", "stable diffusion", "firefly", "comfyui",
    "automatic1111", "invokeai", "bing image creator", "imagen", "novelai", "flux"
};

struct JpegErrorMgr {
    jpeg_error_mgr pub;
    jmp_buf setjmp_buffer;
};

void jpegErrorExit(j_common_ptr cinfo) {
    auto* err = reinterpret_cast<JpegErrorMgr*>(cinfo->err);
    longjmp(err->setjmp_buffer, 1);
}

uint32_t readBigEndian32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
           (static_cast<uint32_t>(p[3]));
}

std::string toLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool containsAny(const std::string& haystack, const std::vector<std::string>& needles) {
    std::string lower = toLower(haystack);
    for (const auto& n : needles) {
        if (lower.find(n) != std::string::npos) return true;
    }
    return false;
}

} // namespace

MetadataAuditResult MetadataAuditor::analyze(const std::string& filepath) {
    MetadataAuditResult result;

    // 1. Tenta extrair tabelas DQT e dimensões do bitstream JPEG via libjpeg
    result.is_valid_jpeg = extractDqtWithLibjpeg(filepath, result);

    // 2. Caso não seja JPEG, verifica assinatura e chunks nativos de PNG
    if (!result.is_valid_jpeg) {
        result.is_valid_png = inspectPngChunks(filepath, result);
    }

    // 3. Audita metadados EXIF e XMP via Exiv2 (suporta JPEG e chunks eXIf/iTXt de PNG)
    inspectExifAndXmp(filepath, result);

    // 4. Verifica assinatura criptográfica C2PA em JPEG (APP11 / JUMBF)
    if (result.is_valid_jpeg && !result.has_c2pa_manifest) {
        result.has_c2pa_manifest = scanForC2paMarker(filepath);
        if (result.has_c2pa_manifest) {
            result.findings.push_back("Manifesto C2PA (Content Credentials) detectado no bloco JPEG APP11.");
        }
    }

    // 5. Cruza todas as evidências estruturais e calcula o score probabilístico
    computeScoreAndFlags(result);

    return result;
}

int MetadataAuditor::matchStandardIjgTable(const std::array<uint16_t, 64>& table, bool is_luminance) {
    const auto& base = is_luminance ? IJG_STD_LUMINANCE : IJG_STD_CHROMINANCE;

    for (int q = 1; q <= 100; ++q) {
        int scale = (q < 50) ? (5000 / q) : (200 - 2 * q);
        bool exact_match = true;

        for (size_t i = 0; i < 64; ++i) {
            long val = (static_cast<long>(base[i]) * scale + 50L) / 100L;
            if (val <= 0) val = 1;
            if (val > 255) val = 255;

            if (table[i] != static_cast<uint16_t>(val)) {
                exact_match = false;
                break;
            }
        }
        if (exact_match) return q;
    }
    return -1;
}

bool MetadataAuditor::extractDqtWithLibjpeg(const std::string& filepath, MetadataAuditResult& result) {
    FILE* infile = std::fopen(filepath.c_str(), "rb");
    if (!infile) {
        result.findings.push_back("Erro: Não foi possível abrir o arquivo.");
        return false;
    }

    jpeg_decompress_struct cinfo{};
    JpegErrorMgr jerr{};

    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpegErrorExit;

    if (setjmp(jerr.setjmp_buffer)) {
        jpeg_destroy_decompress(&cinfo);
        std::fclose(infile);
        return false; // Não é um JPEG válido (poderá ser PNG ou outro formato)
    }

    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, infile);
    jpeg_read_header(&cinfo, TRUE);

    result.image_width = static_cast<int>(cinfo.image_width);
    result.image_height = static_cast<int>(cinfo.image_height);

    for (int i = 0; i < NUM_QUANT_TBLS; ++i) {
        JQUANT_TBL* qtbl = cinfo.quant_tbl_ptrs[i];
        if (!qtbl) continue;

        DqtTableInfo info;
        info.table_id = i;
        double sum = 0.0;

        for (int k = 0; k < DCTSIZE2; ++k) {
            info.values[k] = qtbl->quantval[k];
            sum += qtbl->quantval[k];
        }
        info.mean_quant_step = sum / 64.0;

        info.matched_ijg_quality = matchStandardIjgTable(info.values, i == 0);
        if (info.matched_ijg_quality != -1) {
            result.is_standard_ijg_dqt = true;
            if (i == 0) {
                result.estimated_jpeg_quality = info.matched_ijg_quality;
            }
        }

        result.dqt_tables.push_back(info);
    }

    if (result.estimated_jpeg_quality == -1 && !result.dqt_tables.empty()) {
        double mean_luma = result.dqt_tables[0].mean_quant_step;
        int approx_q = static_cast<int>(std::clamp(100.0 - (mean_luma - 1.0) * 1.45, 5.0, 99.0));
        result.estimated_jpeg_quality = approx_q;
    }

    if (result.estimated_jpeg_quality != -1 && result.estimated_jpeg_quality < 60) {
        result.high_compression_detected = true;
        result.findings.push_back(
            "Alta compressão JPEG detectada (Qualidade estimada: " +
            std::to_string(result.estimated_jpeg_quality) +
            "%). Artefatos físicos de sensor (PRNU/CFA) podem estar destruídos."
        );
    }

    jpeg_destroy_decompress(&cinfo);
    std::fclose(infile);
    return true;
}

bool MetadataAuditor::inspectPngChunks(const std::string& filepath, MetadataAuditResult& result) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) return false;

    uint8_t sig[8]{};
    file.read(reinterpret_cast<char*>(sig), 8);
    static constexpr uint8_t PNG_SIG[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    if (!file.good() || std::memcmp(sig, PNG_SIG, 8) != 0) {
        return false; // Não é um arquivo PNG válido
    }

    while (file.good()) {
        uint8_t header[8]{};
        file.read(reinterpret_cast<char*>(header), 8);
        if (file.gcount() < 8) break;

        uint32_t length = readBigEndian32(header);
        std::string chunk_type(reinterpret_cast<char*>(header + 4), 4);

        if (chunk_type == "IEND" || length > 32 * 1024 * 1024) break;

        std::vector<uint8_t> data(length);
        if (length > 0) {
            file.read(reinterpret_cast<char*>(data.data()), length);
            if (file.gcount() < static_cast<std::streamsize>(length)) break;
        }
        file.seekg(4, std::ios::cur); // Pula os 4 bytes de CRC

        // 1. Cabeçalho IHDR: extrai dimensões reais do PNG
        if (chunk_type == "IHDR" && length >= 8) {
            result.image_width = static_cast<int>(readBigEndian32(&data[0]));
            result.image_height = static_cast<int>(readBigEndian32(&data[4]));
        }

        // 2. Chunk pHYs: densidade física (DPI) -> diferencia Print de Scanner
        else if (chunk_type == "pHYs" && length == 9) {
            result.has_png_chunks = true;
            uint32_t ppu_x = readBigEndian32(&data[0]);
            uint32_t ppu_y = readBigEndian32(&data[4]);
            uint8_t unit = data[8]; // 1 = pixels por metro
            if (unit == 1 && ppu_x > 0 && ppu_x == ppu_y) {
                int dpi = static_cast<int>(std::round(ppu_x * 0.0254));
                result.png_dpi = dpi;
                if (dpi == 72 || dpi == 96 || dpi == 120 || dpi == 144) {
                    result.findings.push_back(
                        "Chunk PNG pHYs indica " + std::to_string(dpi) +
                        " DPI: densidade típica de captura de tela (Print/Monitor)."
                    );
                } else if (dpi == 300 || dpi == 600 || dpi == 1200) {
                    result.findings.push_back(
                        "Chunk PNG pHYs indica " + std::to_string(dpi) +
                        " DPI: densidade óptica padrão de Scanner."
                    );
                }
            }
        }

        // 3. Chunk iCCP: perfil de cores ICC embutido (ex.: Display P3, GIMP, Photoshop)
        else if (chunk_type == "iCCP" && length > 2) {
            result.has_png_chunks = true;
            auto null_it = std::find(data.begin(), data.end(), 0);
            if (null_it != data.end()) {
                std::string profile_name(data.begin(), null_it);
                result.png_icc_profile = profile_name;
                result.findings.push_back("Perfil ICC embutido no PNG: '" + profile_name + "'.");

                if (containsAny(profile_name, EDITOR_SIGNATURES)) {
                    result.has_editing_software_tag = true;
                    result.findings.push_back(
                        "Perfil ICC do PNG assinado por software de edição: " + profile_name
                    );
                }
            }
        }

        // 4. Chunks tEXt e iTXt: parâmetros de geração de IA (Stable Diffusion/ComfyUI) e Software
        else if ((chunk_type == "tEXt" || chunk_type == "iTXt") && length > 2) {
            result.has_png_chunks = true;
            auto null_it = std::find(data.begin(), data.end(), 0);
            if (null_it != data.end()) {
                std::string keyword(data.begin(), null_it);
                std::string value;

                if (chunk_type == "tEXt") {
                    value.assign(null_it + 1, data.end());
                } else {
                    size_t pos = static_cast<size_t>(std::distance(data.begin(), null_it)) + 1;
                    if (pos + 2 < data.size() && data[pos] == 0) {
                        size_t nulls_found = 0;
                        size_t text_start = pos + 2;
                        while (text_start < data.size() && nulls_found < 2) {
                            if (data[text_start] == 0) nulls_found++;
                            text_start++;
                        }
                        if (text_start < data.size()) {
                            value.assign(data.begin() + text_start, data.end());
                        }
                    }
                }

                std::string kw_lower = toLower(keyword);
                if (kw_lower == "parameters" || kw_lower == "prompt" ||
                    kw_lower == "workflow" || kw_lower == "sd-metadata" || kw_lower == "dream") {
                    result.has_ai_source_tag = true;
                    result.findings.push_back(
                        "ASSINATURA DE IA NO PNG: Chunk '" + keyword +
                        "' contém parâmetros de geração sintética embutidos."
                    );
                } else if (kw_lower == "software" && !value.empty()) {
                    if (result.software_tag.empty()) result.software_tag = value;
                    result.findings.push_back("Chunk PNG Software: " + value);
                    if (containsAny(value, AI_SIGNATURES)) {
                        result.has_ai_source_tag = true;
                    } else if (containsAny(value, EDITOR_SIGNATURES)) {
                        result.has_editing_software_tag = true;
                    }
                } else if (!value.empty()) {
                    if (containsAny(value, AI_SIGNATURES)) {
                        result.has_ai_source_tag = true;
                        result.findings.push_back(
                            "Assinatura de gerador de IA encontrada no chunk PNG '" + keyword + "'."
                        );
                    } else if (!result.has_editing_software_tag && containsAny(value, EDITOR_SIGNATURES)) {
                        result.has_editing_software_tag = true;
                        result.findings.push_back(
                            "Assinatura de software de edição no chunk PNG '" + keyword + "': " + value
                        );
                    }
                }
            }
        }

        // 5. Chunk caBX: manifesto criptográfico C2PA nativo em PNG
        else if (chunk_type == "caBX") {
            result.has_png_chunks = true;
            result.has_c2pa_manifest = true;
            result.findings.push_back("Manifesto C2PA (chunk caBX) detectado no arquivo PNG.");
        }
    }

    return true;
}

void MetadataAuditor::inspectExifAndXmp(const std::string& filepath, MetadataAuditResult& result) {
    try {
        auto image = Exiv2::ImageFactory::open(filepath);
        if (!image) return;
        image->readMetadata();

        Exiv2::ExifData& exif = image->exifData();
        Exiv2::XmpData& xmp = image->xmpData();

        result.has_exif = !exif.empty();
        result.has_xmp = !xmp.empty();

        if (!result.has_exif && !result.has_xmp) {
            if (!result.has_png_chunks) {
                result.findings.push_back(
                    "Ausência total de metadados EXIF/XMP/chunks (comum em imagens re-salvas via web, WhatsApp ou prints)."
                );
            }
            return;
        }

        auto getExifStr = [&](const char* key) -> std::string {
            auto pos = exif.findKey(Exiv2::ExifKey(key));
            return (pos != exif.end()) ? pos->toString() : "";
        };

        result.camera_make = getExifStr("Exif.Image.Make");
        result.camera_model = getExifStr("Exif.Image.Model");
        std::string exif_sw = getExifStr("Exif.Image.Software");
        if (!exif_sw.empty()) result.software_tag = exif_sw;
        result.date_original = getExifStr("Exif.Photo.DateTimeOriginal");
        result.date_modified = getExifStr("Exif.Image.DateTime");

        std::string exposure = getExifStr("Exif.Photo.ExposureTime");
        std::string iso = getExifStr("Exif.Photo.ISOSpeedRatings");

        if (!result.camera_make.empty() || !result.camera_model.empty() || !exposure.empty() || !iso.empty()) {
            result.has_camera_tags = true;
        }

        if (!result.software_tag.empty()) {
            if (containsAny(result.software_tag, AI_SIGNATURES)) {
                result.has_ai_source_tag = true;
                result.findings.push_back("Assinatura de gerador de IA no EXIF.Software: " + result.software_tag);
            } else if (containsAny(result.software_tag, EDITOR_SIGNATURES)) {
                result.has_editing_software_tag = true;
                result.findings.push_back("Software de edição detectado no EXIF: " + result.software_tag);
            }
        }

        if (!result.date_original.empty() && !result.date_modified.empty() &&
            result.date_original != result.date_modified) {
            result.timestamp_mismatch = true;
            result.findings.push_back(
                "Divergência temporal: Captura (" + result.date_original +
                ") difere da modificação (" + result.date_modified + ")."
            );
        }

        for (const auto& entry : xmp) {
            std::string key = entry.key();
            std::string val = entry.toString();

            if (key.find("xmpMM.History") != std::string::npos ||
                key.find("stEvt.action") != std::string::npos) {
                result.has_xmp_edit_history = true;
            }
            if (key.find("DigitalSourceType") != std::string::npos &&
                containsAny(val, {"algorithmic", "composite", "trained"})) {
                result.has_ai_source_tag = true;
                result.findings.push_back("Tag XMP/IPTC indica mídia sintética/IA (" + val + ").");
            }
            if (containsAny(val, AI_SIGNATURES)) {
                result.has_ai_source_tag = true;
                result.findings.push_back("Assinatura de IA encontrada nos metadados XMP (" + key + ").");
            }
            if (!result.has_editing_software_tag && containsAny(val, EDITOR_SIGNATURES)) {
                result.has_editing_software_tag = true;
                result.findings.push_back("Assinatura de editor encontrada no XMP (" + key + ": " + val + ").");
            }
        }

        if (result.has_xmp_edit_history) {
            result.findings.push_back("Histórico de modificações (xmpMM:History) registrado no pacote XMP.");
        }

    } catch (const Exiv2::Error& e) {
        result.findings.push_back(std::string("Aviso Exiv2 ao ler metadados: ") + e.what());
    }
}

bool MetadataAuditor::scanForC2paMarker(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file) return false;

    std::vector<char> buffer((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const std::string target = "c2pa";

    for (size_t i = 0; i + 16 < buffer.size(); ++i) {
        if (static_cast<unsigned char>(buffer[i]) == 0xFF &&
            static_cast<unsigned char>(buffer[i + 1]) == 0xEB) {
            size_t search_end = std::min(buffer.size(), i + 32);
            auto it = std::search(buffer.begin() + i, buffer.begin() + search_end,
                                  target.begin(), target.end());
            if (it != buffer.begin() + search_end) {
                return true;
            }
        }
    }
    return false;
}

void MetadataAuditor::computeScoreAndFlags(MetadataAuditResult& result) {
    // Contradição crítica JPEG: EXIF declara câmera física original, mas DQT é da libjpeg/IJG
    if (result.is_valid_jpeg && result.has_camera_tags &&
        result.is_standard_ijg_dqt && !result.has_editing_software_tag) {
        result.dqt_exif_contradiction = true;
        result.findings.push_back(
            "INCONSISTÊNCIA ESTRUTURAL: EXIF declara câmera (" + result.camera_make + " " +
            result.camera_model + "), mas a tabela DQT pertence à biblioteca padrão libjpeg/IJG (re-salva)."
        );
    }

    const bool has_provenance_metadata = result.has_exif || result.has_xmp || result.has_c2pa_manifest;
    const bool has_any_metadata = has_provenance_metadata || result.has_png_chunks;

    double score = 0.85;

    if (!has_any_metadata) {
        // Arquivo sem metadados: reduz peso da camada para delegar decisão aos sinais físicos
        score = 0.45;
        result.confidence_weight = 0.35;
    } else if (result.is_valid_png && !has_provenance_metadata) {
        // PNG contendo apenas chunks estruturais (ex.: pHYs) sem EXIF/XMP: típica exportação de editor
        score = 0.55;
        result.confidence_weight = 0.55;
        result.findings.push_back(
            "Arquivo em formato PNG sem metadados originais de câmera (EXIF/XMP ausentes): indício de re-exportação."
        );
        if (result.png_dpi == 300 || result.png_dpi == 600 || result.png_dpi == 1200) {
            score -= 0.10;
        }
    } else {
        result.confidence_weight = 0.85;
        if (result.has_camera_tags && (!result.is_valid_jpeg || !result.is_standard_ijg_dqt)) {
            score = 0.95;
        }
    }

    if (result.timestamp_mismatch)       score -= 0.15;
    if (result.has_editing_software_tag) score -= 0.35;
    if (result.has_xmp_edit_history)     score -= 0.35;
    if (result.dqt_exif_contradiction)   score -= 0.45;

    // Evidência explícita de IA (ex.: prompt Stable Diffusion no PNG ou tag XMP) eleva a certeza
    // da camada de metadados e derruba o score de autenticidade para o piso crítico
    if (result.has_ai_source_tag) {
        score = 0.05;
        result.confidence_weight = 0.95;
    }

    result.integrity_score = std::clamp(score, 0.0, 1.0);
}