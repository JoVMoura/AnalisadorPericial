#include "MetadataAuditor.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csetjmp>
#include <cmath>
#include <ctime>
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

bool isWordChar(unsigned char c) {
    return std::isalnum(c) != 0;
}

bool containsToken(const std::string& haystack, const std::string& needle_lower) {
    if (needle_lower.empty()) return false;
    size_t pos = haystack.find(needle_lower);
    while (pos != std::string::npos) {
        bool left_ok = (pos == 0) || !isWordChar(static_cast<unsigned char>(haystack[pos - 1]));
        size_t end_pos = pos + needle_lower.size();
        bool right_ok = (end_pos >= haystack.size()) || !isWordChar(static_cast<unsigned char>(haystack[end_pos]));
        if (left_ok && right_ok) return true;
        pos = haystack.find(needle_lower, pos + 1);
    }
    return false;
}

bool containsAny(const std::string& haystack, const std::vector<std::string>& needles) {
    std::string lower = toLower(haystack);
    for (const auto& n : needles) {
        if (containsToken(lower, n)) return true;
    }
    return false;
}

bool payloadIndicatesC2paAi(const std::string& raw_payload) {
    std::string lower = toLower(raw_payload);
    static const std::vector<std::string> C2PA_AI_MARKERS = {
        "trainedalgorithmicmedia",
        "compositewithtrainedalgorithmicmedia",
        "c2pa.ai_generative",
        "ai_generative_training",
        "algorithmicmedia",
        "dall-e", "firefly", "midjourney", "imagen", "bing image creator", "stable diffusion"
    };
    for (const auto& m : C2PA_AI_MARKERS) {
        if (lower.find(m) != std::string::npos) return true;
    }
    return false;
}

bool parseExifTimestampSeconds(const std::string& ts, long long& out_sec) {
    int y = 0, mo = 0, d = 0, h = 0, mi = 0, s = 0;
    if (std::sscanf(ts.c_str(), "%d:%d:%d %d:%d:%d", &y, &mo, &d, &h, &mi, &s) != 6) {
        return false;
    }
    std::tm tm_val{};
    tm_val.tm_year = y - 1900;
    tm_val.tm_mon = mo - 1;
    tm_val.tm_mday = d;
    tm_val.tm_hour = h;
    tm_val.tm_min = mi;
    tm_val.tm_sec = s;
    tm_val.tm_isdst = -1;
    std::time_t t = std::mktime(&tm_val);
    if (t == static_cast<std::time_t>(-1)) return false;
    out_sec = static_cast<long long>(t);
    return true;
}

double parseExifRational(const std::string& s) {
    size_t slash = s.find('/');
    if (slash == std::string::npos) {
        try { return std::stod(s); } catch (...) { return -1.0; }
    }
    try {
        double num = std::stod(s.substr(0, slash));
        double den = std::stod(s.substr(slash + 1));
        return (std::abs(den) > 1e-9) ? (num / den) : -1.0;
    } catch (...) {
        return -1.0;
    }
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

    // 4. Verifica assinatura C2PA em JPEG (APP11 / JUMBF) via leitura em streaming
    if (result.is_valid_jpeg && !result.has_c2pa_manifest) {
        bool c2pa_ai = false;
        result.has_c2pa_manifest = scanForC2paMarker(filepath, c2pa_ai);
        if (result.has_c2pa_manifest) {
            result.c2pa_declares_ai = c2pa_ai;
            if (c2pa_ai) {
                result.has_ai_source_tag = true;
                result.findings.push_back(
                    "MANIFESTO C2PA DECLARA MÍDIA SINTÉTICA/IA no bloco JPEG APP11 (Content Credentials)."
                );
            } else {
                result.findings.push_back(
                    "Marcador C2PA (Content Credentials) detectado no bloco JPEG APP11 (assinatura criptográfica não verificada localmente)."
                );
            }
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
                    result.has_screen_dpi = true;
                    result.findings.push_back(
                        "Chunk PNG pHYs indica " + std::to_string(dpi) +
                        " DPI: densidade típica de captura de tela (Print/Monitor)."
                    );
                } else if (dpi == 200 || dpi == 300 || dpi == 400 || dpi == 600 || dpi == 1200) {
                    result.has_scanner_dpi = true;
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

        // 4. Chunks tEXt, iTXt e zTXt: parâmetros de geração de IA (Stable Diffusion/ComfyUI) e Software
        else if ((chunk_type == "tEXt" || chunk_type == "iTXt" || chunk_type == "zTXt") && length > 2) {
            result.has_png_chunks = true;
            auto null_it = std::find(data.begin(), data.end(), 0);
            if (null_it != data.end()) {
                std::string keyword(data.begin(), null_it);
                std::string value;

                if (chunk_type == "tEXt") {
                    value.assign(null_it + 1, data.end());
                } else if (chunk_type == "iTXt") {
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
                // Para zTXt e iTXt comprimido, a keyword (descomprimida) ainda é auditada abaixo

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

        // 5. Chunk caBX: manifesto C2PA nativo em PNG
        else if (chunk_type == "caBX") {
            result.has_png_chunks = true;
            result.has_c2pa_manifest = true;
            std::string raw_cabx(data.begin(), data.end());
            if (payloadIndicatesC2paAi(raw_cabx)) {
                result.c2pa_declares_ai = true;
                result.has_ai_source_tag = true;
                result.findings.push_back(
                    "MANIFESTO C2PA (chunk caBX) NO PNG DECLARA MÍDIA SINTÉTICA/IA."
                );
            } else {
                result.findings.push_back(
                    "Marcador C2PA (chunk caBX) detectado no PNG (assinatura criptográfica não verificada localmente)."
                );
            }
        }
    }

    return true;
}

void MetadataAuditor::inspectExifAndXmp(const std::string& filepath, MetadataAuditResult& result) {
    try {
        auto image = Exiv2::ImageFactory::open(filepath);
        if (image.get() == nullptr) return;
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
        std::string orient_str = getExifStr("Exif.Image.Orientation");
        if (!orient_str.empty()) {
            try {
                int ori = std::stoi(orient_str);
                if (ori >= 1 && ori <= 8) result.exif_orientation = ori;
            } catch (...) {}
        }

        // Leitura estruturada de DPI no EXIF (fundamental para documentos digitalizados em JPEG)
        std::string xres_str = getExifStr("Exif.Image.XResolution");
        std::string yres_str = getExifStr("Exif.Image.YResolution");
        std::string unit_str = getExifStr("Exif.Image.ResolutionUnit");
        if (!xres_str.empty() && !yres_str.empty()) {
            double rx = parseExifRational(xres_str);
            double ry = parseExifRational(yres_str);
            int unit = 2; // Padrão EXIF = polegadas (DPI)
            if (!unit_str.empty()) {
                try { unit = std::stoi(unit_str); } catch (...) {}
            }
            if (rx > 0.0 && std::abs(rx - ry) < 1.0) {
                int dpi = (unit == 3)
                    ? static_cast<int>(std::round(rx * 2.54))
                    : static_cast<int>(std::round(rx));
                result.exif_dpi = dpi;
                if (!result.has_camera_tags) {
                    if (dpi == 200 || dpi == 300 || dpi == 400 || dpi == 600 || dpi == 1200) {
                        result.has_scanner_dpi = true;
                        result.findings.push_back(
                            "Resolução EXIF indica " + std::to_string(dpi) +
                            " DPI sem tags de exposição de câmera: densidade óptica típica de Scanner."
                        );
                    }
                }
            }
        }

        if (!result.camera_make.empty() || !result.camera_model.empty() || !exposure.empty() || !iso.empty()) {
            result.has_camera_tags = true;
            // Se houver tags de câmera (exposição/ISO/modelo), EXIF 300 DPI pode ser apenas padrão de impressão da câmera
            if (result.has_scanner_dpi && result.png_dpi <= 0) {
                result.has_scanner_dpi = false;
            }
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
            long long t_orig = 0, t_mod = 0;
            bool significant_diff = true;
            if (parseExifTimestampSeconds(result.date_original, t_orig) &&
                parseExifTimestampSeconds(result.date_modified, t_mod)) {
                significant_diff = (std::llabs(t_mod - t_orig) > 2);
            }
            if (significant_diff) {
                result.timestamp_mismatch = true;
                result.findings.push_back(
                    "Divergência temporal: Captura (" + result.date_original +
                    ") difere da modificação (" + result.date_modified + ")."
                );
            }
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

bool MetadataAuditor::scanForC2paMarker(const std::string& filepath, bool& out_declares_ai) {
    out_declares_ai = false;
    std::ifstream file(filepath, std::ios::binary);
    if (!file) return false;

    uint8_t soi[2]{};
    file.read(reinterpret_cast<char*>(soi), 2);
    if (file.gcount() < 2 || soi[0] != 0xFF || soi[1] != 0xD8) {
        return false;
    }

    bool found_c2pa = false;
    while (file.good()) {
        int b = file.get();
        if (b == EOF) break;
        if (b != 0xFF) continue;

        int marker = file.get();
        while (marker == 0xFF) marker = file.get();
        if (marker == EOF || marker == 0xD9 || marker == 0xDA) break; // EOI ou SOS

        // Marcadores sem payload
        if ((marker >= 0xD0 && marker <= 0xD8) || marker == 0x01) continue;

        uint8_t len_bytes[2]{};
        file.read(reinterpret_cast<char*>(len_bytes), 2);
        if (file.gcount() < 2) break;

        uint16_t seg_len = static_cast<uint16_t>((len_bytes[0] << 8) | len_bytes[1]);
        if (seg_len < 2) break;
        size_t payload_len = static_cast<size_t>(seg_len - 2);

        if (marker == 0xEB) { // APP11 (JUMBF / C2PA)
            std::string payload(payload_len, '\0');
            file.read(&payload[0], static_cast<std::streamsize>(payload_len));
            if (file.gcount() < static_cast<std::streamsize>(payload_len)) break;

            if (payload.find("c2pa") != std::string::npos || payload.find("jumb") != std::string::npos) {
                found_c2pa = true;
                if (payloadIndicatesC2paAi(payload)) {
                    out_declares_ai = true;
                }
            }
        } else {
            file.seekg(static_cast<std::streamoff>(payload_len), std::ios::cur);
        }
    }
    return found_c2pa;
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

    const bool has_provenance_metadata = result.has_exif || result.has_xmp;
    const bool has_any_metadata = has_provenance_metadata || result.has_png_chunks || result.has_c2pa_manifest;

    double score = 0.85;

    if (!has_any_metadata) {
        // Arquivo sem metadados: reduz peso da camada para delegar decisão aos sinais físicos
        score = 0.45;
        result.confidence_weight = 0.35;
    } else if (result.is_valid_png && !has_provenance_metadata) {
        // PNG contendo chunks estruturais (ex.: pHYs de Scanner ou Print) sem EXIF/XMP:
        // neutro (delegando a validação principal aos sinais físicos)
        score = (result.has_scanner_dpi || result.has_screen_dpi) ? 0.72 : 0.55;
        result.confidence_weight = (result.has_scanner_dpi || result.has_screen_dpi) ? 0.45 : 0.55;
        if (!result.has_scanner_dpi && !result.has_screen_dpi) {
            result.findings.push_back(
                "Arquivo em formato PNG sem metadados originais de câmera (EXIF/XMP ausentes): indício de re-exportação."
            );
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